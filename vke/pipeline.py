"""流水线编排器 — 串联所有 Stage。"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from loguru import logger

from vke.config import Config
from vke.models import PipelineResult
from vke import stage_audio, stage_transcribe, stage_keyframes, stage_subtitle, stage_ocr, stage_fuse, stage_llm


def process_video(video_path: Path, config: Config, base_dir: Path | None = None) -> PipelineResult:
    """处理单个视频：执行完整的五阶段流水线。

    Args:
        video_path: 视频文件路径
        config: 配置
        base_dir: 项目根目录（用于解析相对路径），默认使用 config.yaml 所在目录

    Returns:
        PipelineResult 包含所有处理结果
    """
    if base_dir is None:
        base_dir = Path.cwd()

    video_path = Path(video_path).resolve()
    if not video_path.exists():
        return PipelineResult(
            video_name=video_path.name,
            video_duration=0.0,
            errors=[f"视频文件不存在: {video_path}"],
        )

    video_name = video_path.stem
    output_dir = config.resolve_output_dir(base_dir) / video_name
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"{'='*60}")
    logger.info(f"处理视频: {video_path.name}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"{'='*60}")

    result = PipelineResult(video_name=video_name, video_duration=0.0)

    # ─── Stage 1: 音频提取 ───
    logger.info("─ Stage 1: 音频提取 ─")
    try:
        audio_path = stage_audio.extract_audio(video_path, output_dir, config)
        if audio_path:
            result.audio_path = audio_path
        else:
            result.errors.append("音频提取失败")
            logger.warning("音频提取失败，后续语音转录将跳过")
    except Exception as e:
        result.errors.append(f"音频提取异常: {e}")
        logger.error(f"音频提取异常: {e}")

    # 获取视频时长
    result.video_duration = stage_audio.get_video_duration(video_path, config)
    logger.info(f"视频时长: {result.video_duration:.1f}s")

    # ─── Stage 2: 语音转录 ───
    logger.info("─ Stage 2: 语音转录 ─")
    # 直接对原始视频文件转录（模拟 CapsWriter 客户端拖拽行为）
    # CapsWriter 客户端对 MP4 直接 ffmpeg 转码，不经过中间 WAV 步骤
    try:
        transcript = stage_transcribe.transcribe(video_path, output_dir, config)
        result.transcript = transcript
        if transcript.is_empty:
            result.warnings.append("语音转录内容为空")
    except Exception as e:
        result.errors.append(f"语音转录异常: {e}")
        logger.error(f"语音转录异常: {e}")
        result.transcript = stage_transcribe._empty_transcript(str(e))

    # ─── Stage 3: 关键帧抽取 ───
    logger.info("─ Stage 3: 关键帧抽取 ─")
    keyframe_dir = output_dir / "keyframes"
    try:
        keyframe_set = stage_keyframes.extract_keyframes(video_path, keyframe_dir, config)
        result.keyframe_set = keyframe_set
        if len(keyframe_set) == 0:
            result.warnings.append("未能抽取关键帧")
    except Exception as e:
        result.errors.append(f"关键帧抽取异常: {e}")
        logger.error(f"关键帧抽取异常: {e}")

    # ─── Stage 3.5 + Stage 4: 字幕提取 & 全帧 OCR（并行）───
    logger.info("─ Stage 3.5+4: 字幕提取 + OCR（并行）─")
    has_keyframes = result.keyframe_set and len(result.keyframe_set) > 0

    with ThreadPoolExecutor(max_workers=2) as executor:
        # 启动字幕提取
        future_sub = executor.submit(_safe_extract_subtitles, video_path, output_dir, config)
        # 启动全帧 OCR（如果有关键帧）
        future_ocr = executor.submit(_safe_run_ocr, result.keyframe_set if has_keyframes else None, output_dir, config)

        # 收集结果
        result.subtitles = future_sub.result()
        result.ocr_results = future_ocr.result()

    if result.subtitles:
        logger.info(f"字幕: {len(result.subtitles)} 条")
    else:
        logger.info("未检测到硬字幕")

    if not has_keyframes:
        result.warnings.append("无关键帧，跳过全帧 OCR")

    # ─── Stage 5: 融合生成 fusion.md ───
    logger.info("─ Stage 5: 文案融合 ─")
    transcript = result.transcript
    if transcript is None:
        transcript = stage_transcribe._empty_transcript("无转录")
    if result.ocr_results is None:
        result.ocr_results = []

    if transcript.is_empty and len(result.ocr_results) == 0 and len(result.subtitles) == 0:
        result.errors.append("语音转录、OCR 和字幕均为空，无法生成文案")
    else:
        try:
            fused = stage_fuse.fuse_and_export(
                video_name=result.video_name,
                video_duration=result.video_duration,
                transcript=transcript,
                ocr_results=result.ocr_results,
                subtitles=result.subtitles,
                keyframe_dir=keyframe_dir,
                output_dir=output_dir,
                config=config,
            )
            result.fused_segments = fused
            fusion_path = output_dir / "fusion.md"
            if fusion_path.exists():
                result.fusion_md_path = fusion_path
        except Exception as e:
            result.errors.append(f"融合异常: {e}")
            logger.error(f"融合异常: {e}")

    # ─── Stage 6: AI 整理 knowledge.md ───
    logger.info("─ Stage 6: AI 整理 ─")
    if result.fusion_md_path and result.fusion_md_path.exists():
        try:
            knowledge_path = stage_llm.generate_knowledge(
                fusion_path=result.fusion_md_path,
                video_name=result.video_name,
                video_duration=result.video_duration,
                output_dir=output_dir,
                config=config,
            )
            if knowledge_path:
                logger.info(f"knowledge.md: ✓")
            else:
                logger.info("knowledge.md: 跳过（未配置 API Key 或 LLM 失败）")
        except Exception as e:
            logger.warning(f"AI 整理异常: {e}")
    else:
        logger.info("knowledge.md: 跳过（无 fusion.md）")

    # ─── 输出摘要 ───
    logger.info(f"{'='*60}")
    logger.info(f"处理完成: {video_name}")
    logger.info(f"  音频: {'✓' if result.audio_path else '✗'}")
    logger.info(f"  转录: {'✓' if result.transcript and not result.transcript.is_empty else '✗'}")
    logger.info(f"  关键帧: {len(result.keyframe_set) if result.keyframe_set else 0} 张")
    logger.info(f"  OCR: {len(result.ocr_results)} 帧")
    logger.info(f"  融合段: {len(result.fused_segments)} 段")
    logger.info(f"  fusion.md: {'✓' if result.fusion_md_path else '✗'}")
    if result.errors:
        logger.warning(f"  错误: {len(result.errors)}")
        for e in result.errors:
            logger.warning(f"    - {e}")
    if result.warnings:
        logger.info(f"  警告: {len(result.warnings)}")
    logger.info(f"{'='*60}")

    return result


def _safe_extract_subtitles(video_path, output_dir, config):
    """字幕提取的异常安全包装。"""
    try:
        return stage_subtitle.extract_subtitles(video_path, output_dir, config)
    except Exception as e:
        logger.warning(f"字幕提取异常: {e}")
        return []


def _safe_run_ocr(keyframe_set, output_dir, config):
    """全帧 OCR 的异常安全包装。"""
    if not keyframe_set or len(keyframe_set) == 0:
        return []
    try:
        return stage_ocr.run_ocr(keyframe_set, output_dir, config)
    except Exception as e:
        logger.error(f"OCR 异常: {e}")
        return []


def process_directory(input_dir: Path, config: Config, base_dir: Path | None = None) -> list[PipelineResult]:
    """批量处理目录中的所有视频。

    Args:
        input_dir: 视频输入目录
        config: 配置
        base_dir: 项目根目录

    Returns:
        各视频的处理结果列表
    """
    video_extensions = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".flv"}
    videos = sorted([
        f for f in input_dir.iterdir()
        if f.suffix.lower() in video_extensions and f.is_file()
    ])

    if not videos:
        logger.warning(f"未找到视频文件: {input_dir}")
        return []

    logger.info(f"找到 {len(videos)} 个视频文件")
    results = []

    for i, video_path in enumerate(videos):
        logger.info(f"\n[{i+1}/{len(videos)}] 处理: {video_path.name}")
        result = process_video(video_path, config, base_dir)
        results.append(result)

    # 汇总
    success_count = sum(1 for r in results if r.success)
    logger.info(f"批量处理完成: {success_count}/{len(results)} 成功")

    return results
