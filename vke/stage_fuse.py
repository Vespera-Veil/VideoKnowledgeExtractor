"""Stage 5: 时间戳对齐融合 — 生成 fusion.md 文案。"""

from pathlib import Path
from loguru import logger

from vke.config import Config
from vke.models import Transcript, OCRResult, FusedSegment, SubtitleEntry
from vke.util.timecode import sec_to_tc


def fuse_and_export(
    video_name: str,
    video_duration: float,
    transcript: Transcript,
    ocr_results: list[OCRResult],
    keyframe_dir: Path,
    output_dir: Path,
    config: Config,
    subtitles: list[SubtitleEntry] | None = None,
) -> list[FusedSegment]:
    """融合语音转录、OCR 结果和字幕，生成 fusion.md。

    Args:
        video_name: 视频文件名
        video_duration: 视频时长（秒）
        transcript: 语音转录结果
        ocr_results: 全帧 OCR 结果
        keyframe_dir: 关键帧目录
        output_dir: 输出目录
        config: 配置
        subtitles: 硬字幕提取结果（可选），用于校准语音转录
        ocr_results: OCR 结果列表
        keyframe_dir: 关键帧目录
        output_dir: 输出目录
        config: 配置

    Returns:
        FusedSegment 列表
    """
    f_config = config.fusion
    segment_sec = f_config.time_segment_sec
    transcript_window = f_config.transcript_match_window
    ocr_window = f_config.ocr_match_window

    # 将视频划分为等长的时间段
    segments: list[FusedSegment] = []
    t = 0.0
    while t < video_duration:
        seg = FusedSegment(
            start_sec=t,
            end_sec=min(t + segment_sec, video_duration),
        )
        segments.append(seg)
        t += segment_sec

    if not segments:
        logger.warning("视频时长为 0，无融合内容")
        return []

    logger.info(f"融合 {len(segments)} 个时间段（每段 {segment_sec}s）")

    # 为每个时间段匹配语音文本
    if not transcript.is_empty:
        for seg in segments:
            seg_mid = (seg.start_sec + seg.end_sec) / 2
            matched_texts = []
            for ts_seg in transcript.segments:
                ts_mid = (ts_seg.start_sec + ts_seg.end_sec) / 2
                if abs(ts_mid - seg_mid) <= transcript_window:
                    matched_texts.append(ts_seg.text)
            if matched_texts:
                seg.transcript_text = "".join(matched_texts)

    # 为每个时间段匹配 OCR 文本
    if ocr_results:
        for seg in segments:
            seg_mid = (seg.start_sec + seg.end_sec) / 2
            matched_texts = []
            nearest_frame = None
            nearest_dist = float("inf")

            for ocr_r in ocr_results:
                dist = abs(ocr_r.timestamp_sec - seg_mid)
                if dist <= ocr_window:
                    if ocr_r.has_text:
                        matched_texts.append(ocr_r.combined_text)
                    if dist < nearest_dist:
                        nearest_dist = dist
                        nearest_frame = ocr_r.frame_path

            # OCR 文本去重（相邻段相似文本合并）
            seg.ocr_texts = _dedup_ocr_lines(matched_texts, f_config.ocr_text_similarity)
            seg.keyframe_path = nearest_frame

    # 字幕校准：用硬字幕文本填补/校准语音转录
    subtitle_gaps_filled = 0
    if subtitles:
        for seg in segments:
            seg_mid = (seg.start_sec + seg.end_sec) / 2
            # 查找覆盖此时间段的字幕
            matched_subs = []
            for sub in subtitles:
                if sub.start_sec <= seg_mid <= sub.end_sec:
                    matched_subs.append(sub.text)
            if matched_subs:
                sub_text = " ".join(matched_subs)
                # 如果语音文本为空，用字幕填充
                if not seg.transcript_text.strip():
                    seg.transcript_text = f"[字幕] {sub_text}"
                    subtitle_gaps_filled += 1
                # 如果语音文本与字幕差异大，标注两者
                elif _text_similarity(seg.transcript_text, sub_text) < 0.5:
                    seg.transcript_text = f"{seg.transcript_text}\n[字幕校准] {sub_text}"

        if subtitle_gaps_filled:
            logger.info(f"字幕填补了 {subtitle_gaps_filled} 个语音空隙")

    # 文本去重：相邻时间段 OCR 文本完全相同时合并
    segments = _merge_adjacent_similar_segments(segments, f_config.ocr_text_similarity)

    # 生成 fusion.md
    fusion_path = output_dir / "fusion.md"
    _write_fusion_md(
        fusion_path, video_name, video_duration, segments,
        keyframe_dir, config,
    )

    logger.info(f"融合文案已生成: {fusion_path}")

    return segments


def _dedup_ocr_lines(texts: list[str], threshold: float) -> list[str]:
    """对 OCR 文本行去重（相似度比较）。"""
    if len(texts) <= 1:
        return texts

    result = [texts[0]]
    for text in texts[1:]:
        # 简单策略：如果与已有文本任一相似度 > 阈值则跳过
        is_dup = False
        for existing in result:
            if _text_similarity(text, existing) >= threshold:
                is_dup = True
                break
        if not is_dup:
            result.append(text)

    return result


def _text_similarity(a: str, b: str) -> float:
    """计算两段文本的相似度（Jaccard 字符级）。"""
    if not a or not b:
        return 0.0
    set_a = set(a)
    set_b = set(b)
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def _merge_adjacent_similar_segments(
    segments: list[FusedSegment],
    threshold: float,
) -> list[FusedSegment]:
    """合并 OCR 内容高度相似的相邻时间段。"""
    if len(segments) <= 1:
        return segments

    merged = []
    current = segments[0]

    for next_seg in segments[1:]:
        # 比较当前段和下一段的 OCR 文本
        curr_ocr = "\n".join(current.ocr_texts)
        next_ocr = "\n".join(next_seg.ocr_texts)

        if _text_similarity(curr_ocr, next_ocr) >= threshold:
            # 合并：扩展当前段的时间范围
            current = FusedSegment(
                start_sec=current.start_sec,
                end_sec=next_seg.end_sec,
                transcript_text=current.transcript_text + next_seg.transcript_text,
                ocr_texts=list(set(current.ocr_texts + next_seg.ocr_texts)),
                keyframe_path=current.keyframe_path or next_seg.keyframe_path,
            )
        else:
            merged.append(current)
            current = next_seg

    merged.append(current)
    return merged


def _write_fusion_md(
    path: Path,
    video_name: str,
    duration: float,
    segments: list[FusedSegment],
    keyframe_dir: Path,
    config: Config,
):
    """生成 fusion.md 文案。"""
    lines = []
    lines.append(f"# 视频文案：{video_name}")
    lines.append(f"**时长**: {sec_to_tc(duration)} | **处理时间**: 自动生成")
    lines.append("")
    lines.append("---")
    lines.append("")

    include_frames = config.fusion.include_frame_refs

    for seg in segments:
        start_tc = sec_to_tc(seg.start_sec)
        end_tc = sec_to_tc(seg.end_sec)

        # 判断这个时间段的内容类型
        has_speech = bool(seg.transcript_text.strip())
        has_screen = bool(seg.ocr_texts)

        if not has_speech and not has_screen:
            continue  # 跳过完全空白的时间段

        # 时间段标题
        lines.append(f"## [{start_tc} - {end_tc}]")
        lines.append("")

        # 语音内容
        if has_speech:
            lines.append(f"**语音**: {seg.transcript_text.strip()}")
            lines.append("")
        else:
            lines.append("**语音**: (无语音)")

        # 屏幕文字
        if has_screen:
            lines.append("**屏幕文字**:")
            for ocr_line in seg.ocr_texts:
                for line in ocr_line.split("\n"):
                    if line.strip():
                        lines.append(f"- {line.strip()}")
            lines.append("")
        else:
            lines.append("**屏幕文字**: (无屏幕文字)")
            lines.append("")

        # 引用关键帧
        if include_frames and seg.keyframe_path:
            rel_path = seg.keyframe_path.relative_to(keyframe_dir.parent) if seg.keyframe_path.is_relative_to(keyframe_dir.parent) else seg.keyframe_path
            lines.append(f"![关键帧]({rel_path})")
            lines.append("")

        lines.append("---")
        lines.append("")

    if len(lines) <= 4:
        lines.append("*（未能提取到有效内容）*")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
