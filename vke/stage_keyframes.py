"""Stage 3: 关键帧抽取 — 场景检测 + pHash 去重。"""

import subprocess
import shutil
from pathlib import Path
from loguru import logger

from vke.config import Config
from vke.models import KeyframeSet
from vke.util.phash import deduplicate_frames


def extract_keyframes(video_path: Path, output_dir: Path, config: Config) -> KeyframeSet:
    """从视频中提取关键帧。

    策略（按 config.keyframes.method）：
    - "scene": 仅场景检测
    - "uniform": 仅均匀抽帧
    - "hybrid": 先场景检测，帧数不足时降级为均匀抽帧

    Args:
        video_path: 视频文件路径
        output_dir: 关键帧输出目录
        config: 配置

    Returns:
        KeyframeSet
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    kf_config = config.keyframes

    # 检查是否已有提取结果
    existing = sorted(output_dir.glob("frame_*.jpg"))
    if existing:
        logger.info(f"关键帧已存在 {len(existing)} 张，跳过提取")
        return _build_keyframe_set(existing, "cached")

    method = kf_config.method

    if method == "uniform":
        return _extract_uniform(video_path, output_dir, kf_config)

    elif method == "scene":
        return _extract_scene(video_path, output_dir, kf_config)

    elif method == "hybrid":
        result = _extract_scene(video_path, output_dir, kf_config)
        min_frames = kf_config.dedup.min_keyframes if kf_config.dedup.enabled else 3
        if len(result) < min_frames:
            logger.info(f"场景检测仅提取 {len(result)} 帧，降级为均匀抽帧")
            result = _extract_uniform(video_path, output_dir, kf_config)
        return result

    else:
        logger.warning(f"未知的抽帧方法: {method}，使用 hybrid")
        return extract_keyframes(video_path, output_dir, config)


def _extract_scene(video_path: Path, output_dir: Path, kf_config) -> KeyframeSet:
    """使用 PySceneDetect 进行场景检测抽帧。"""
    try:
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector
    except ImportError:
        logger.error("scenedetect 未安装，请运行: pip install scenedetect")
        return KeyframeSet(frames=[], timestamps=[], source_method="scene-import-error")

    scene_config = kf_config.scene
    logger.info(f"场景检测抽帧: {video_path.name} (阈值={scene_config.threshold})")

    try:
        video = open_video(str(video_path))
        scene_manager = SceneManager()
        scene_manager.add_detector(
            ContentDetector(
                threshold=scene_config.threshold,
                min_scene_len=int(scene_config.min_scene_length_sec * video.frame_rate),
            )
        )
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()
    except Exception as e:
        logger.error(f"场景检测失败: {e}")
        return KeyframeSet(frames=[], timestamps=[], source_method="scene-error")

    if not scene_list:
        logger.warning("未检测到场景切换")
        return KeyframeSet(frames=[], timestamps=[], source_method="scene-empty")

    logger.info(f"检测到 {len(scene_list)} 个场景")

    # 每个场景取中间帧
    frames = []
    timestamps = []
    for i, (start, end) in enumerate(scene_list):
        mid_time = (start.get_seconds() + end.get_seconds()) / 2.0
        frame_path = output_dir / f"frame_{i+1:04d}_{mid_time:.1f}s.jpg"

        if not frame_path.exists():
            _extract_frame_at_time(video_path, mid_time, frame_path)

        if frame_path.exists() and frame_path.stat().st_size > 0:
            frames.append(frame_path)
            timestamps.append(mid_time)

    logger.info(f"场景检测抽帧: {len(frames)} 帧")

    # pHash 去重
    if kf_config.dedup.enabled and len(frames) > 1:
        frames, timestamps = deduplicate_frames(
            frames, timestamps,
            hamming_threshold=kf_config.dedup.hamming_threshold,
            hash_size=kf_config.dedup.hash_size,
        )

    return KeyframeSet(frames=frames, timestamps=timestamps, source_method="scene-detect")


def _extract_uniform(video_path: Path, output_dir: Path, kf_config) -> KeyframeSet:
    """均匀抽帧。"""
    fps = kf_config.uniform.fps
    logger.info(f"均匀抽帧: {video_path.name} (间隔={1/fps:.1f}s)")

    # 先获取视频时长
    duration = _get_duration_ffprobe(video_path)
    if duration <= 0:
        logger.error("无法获取视频时长")
        return KeyframeSet(frames=[], timestamps=[], source_method="uniform-error")

    frames = []
    timestamps = []
    t = 1.0  # 从第1秒开始，跳过片头
    frame_idx = 0

    while t < duration - 0.5:
        frame_idx += 1
        frame_path = output_dir / f"frame_{frame_idx:04d}_{t:.1f}s.jpg"

        if not frame_path.exists():
            _extract_frame_at_time(video_path, t, frame_path)

        if frame_path.exists() and frame_path.stat().st_size > 0:
            frames.append(frame_path)
            timestamps.append(t)

        t += 1.0 / fps

    logger.info(f"均匀抽帧: {len(frames)} 帧")

    # pHash 去重
    if kf_config.dedup.enabled and len(frames) > 1:
        frames, timestamps = deduplicate_frames(
            frames, timestamps,
            hamming_threshold=kf_config.dedup.hamming_threshold,
            hash_size=kf_config.dedup.hash_size,
        )

    return KeyframeSet(frames=frames, timestamps=timestamps, source_method="uniform")


def _extract_frame_at_time(video_path: Path, time_sec: float, output_path: Path):
    """使用 ffmpeg 在指定时间点截取一帧。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        logger.error("找不到 ffmpeg")
        return

    # 格式化为 HH:MM:SS.ms
    h = int(time_sec // 3600)
    m = int((time_sec % 3600) // 60)
    s = time_sec % 60
    ts = f"{h:02d}:{m:02d}:{s:06.3f}"

    cmd = [
        ffmpeg,
        "-ss", ts,
        "-i", str(video_path),
        "-vframes", "1",
        "-q:v", "2",         # 高质量 JPEG
        "-y",
        str(output_path),
    ]

    try:
        subprocess.run(cmd, capture_output=True, timeout=30)
    except Exception:
        pass


def _get_duration_ffprobe(video_path: Path) -> float:
    """用 ffprobe 获取视频时长。"""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0

    cmd = [
        ffprobe,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except Exception:
        pass

    return 0.0


def _build_keyframe_set(frame_paths: list[Path], source: str) -> KeyframeSet:
    """从已有帧文件构建 KeyframeSet。"""
    import re
    timestamps = []
    for fp in frame_paths:
        m = re.search(r"_(\d+\.?\d*)s", fp.stem)
        if m:
            timestamps.append(float(m.group(1)))
        else:
            timestamps.append(0.0)

    return KeyframeSet(frames=frame_paths, timestamps=timestamps, source_method=source)
