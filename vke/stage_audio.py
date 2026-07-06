"""Stage 1: 从视频中提取音频。"""

import subprocess
import shutil
from pathlib import Path
from loguru import logger

from vke.config import Config


def extract_audio(video_path: Path, output_dir: Path, config: Config) -> Path | None:
    """使用 ffmpeg 从视频提取音频。

    Args:
        video_path: 视频文件路径
        output_dir: 输出目录
        config: 配置

    Returns:
        音频文件路径，失败返回 None
    """
    audio_path = output_dir / f"{video_path.stem}.wav"

    if audio_path.exists():
        logger.info(f"音频已存在，跳过提取: {audio_path}")
        return audio_path

    # 查找 ffmpeg
    ffmpeg = config.audio.ffmpeg_path or shutil.which("ffmpeg")
    if not ffmpeg:
        logger.error("找不到 ffmpeg！请安装 ffmpeg 或设置 audio.ffmpeg_path")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-i", str(video_path),
        "-ac", str(config.audio.channels),       # 声道数
        "-ar", str(config.audio.sample_rate),    # 采样率
        "-sample_fmt", "s16",                     # 16-bit PCM
        "-y",                                     # 覆盖已有文件
        str(audio_path),
    ]

    logger.info(f"提取音频: {video_path.name} → {audio_path.name}")
    logger.debug(f"ffmpeg 命令: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5 分钟超时
        )
        if result.returncode != 0:
            logger.error(f"ffmpeg 失败: {result.stderr[:500]}")
            return None

        if audio_path.exists() and audio_path.stat().st_size > 0:
            size_kb = audio_path.stat().st_size / 1024
            logger.info(f"音频提取完成: {audio_path.name} ({size_kb:.1f} KB)")
            return audio_path
        else:
            logger.error("音频文件为空")
            return None

    except subprocess.TimeoutExpired:
        logger.error("音频提取超时")
        return None
    except Exception as e:
        logger.error(f"音频提取异常: {e}")
        return None


def get_video_duration(video_path: Path, config: Config) -> float:
    """获取视频时长（秒）。"""
    ffmpeg = config.audio.ffmpeg_path or shutil.which("ffprobe") or shutil.which("ffmpeg")
    if not ffmpeg:
        # 尝试用 ffprobe
        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            logger.warning("找不到 ffprobe，无法获取视频时长")
            return 0.0
        ffmpeg = ffprobe

    # 用 ffprobe 获取时长
    ffprobe = shutil.which("ffprobe") or shutil.which("ffmpeg")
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
