"""Stage 3.5: 硬字幕提取。

针对视频中烧录的硬字幕（通常在底部）做密集抽帧+OCR+去重，
生成干净的字幕轨道，用于校准语音转录。
"""

import json
import subprocess
import shutil
from pathlib import Path
import numpy as np
import cv2
from loguru import logger

from vke.config import Config
from vke.models import SubtitleEntry


def extract_subtitles(video_path: Path, output_dir: Path, config: Config) -> list[SubtitleEntry]:
    """从视频中提取硬字幕。

    流程：
    1. 自动检测字幕区域位置
    2. 每隔 0.5s 截取字幕区域
    3. 相邻帧像素对比，过滤无变化的帧
    4. OCR 识别字幕文本
    5. 相邻相同文本合并时间段

    Args:
        video_path: 视频文件路径
        output_dir: 输出目录
        config: 配置

    Returns:
        字幕条目列表（按时间排序，已去重）
    """
    subtitle_dir = output_dir / "subtitles"
    json_path = output_dir / "subtitles.json"

    # 检查缓存
    if json_path.exists():
        logger.info(f"字幕缓存已存在: {json_path}")
        try:
            return _load_subtitles(json_path, subtitle_dir)
        except Exception:
            logger.warning("字幕缓存读取失败，重新提取")

    logger.info("开始提取硬字幕...")
    subtitle_dir.mkdir(parents=True, exist_ok=True)

    # 1. 检测字幕区域
    region = _detect_subtitle_region(video_path)
    logger.info(f"字幕区域: x={region[0]}, y={region[1]}, w={region[2]-region[0]}, h={region[3]-region[1]}")

    # 2. 密集抽帧（字幕区域）
    frames = _capture_subtitle_frames(video_path, subtitle_dir, region)
    if not frames:
        logger.warning("未提取到字幕帧")
        return []

    logger.info(f"字幕帧: {len(frames)} 张（含去重）")

    # 3. OCR 识别
    entries = _ocr_subtitle_frames(frames, region, config)

    # 4. 过滤噪音文本（水印、UI 碎片等）
    before = len(entries)
    entries = [e for e in entries if _is_valid_subtitle(e.text)]
    logger.info(f"字幕过滤: {before} → {len(entries)} 条 (移除 {before - len(entries)} 条噪音)")

    # 5. 去重合并
    entries = _dedup_subtitle_entries(entries)
    logger.info(f"字幕去重: {len(entries)} 条")

    # 保存
    _save_subtitles(entries, json_path)

    return entries


def _detect_subtitle_region(video_path: Path) -> tuple[int, int, int, int]:
    """自动检测字幕区域（仅画面中下端，排除角标水印）。

    策略：在几个时间点截帧做 OCR，只统计画面中心区域 (x 10%-90%)
    中 y > 70% 位置的文本框，找到密度最高的底部水平带。
    这样可以排除左右角标（水印通常在 x<10% 或 x>90%）。

    Returns:
        (x1, y1, x2, y2) 字幕区域坐标
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return _default_subtitle_region(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if total_frames < 1:
        return _default_subtitle_region(video_path)

    # 在 30%, 50%, 70% 位置采样
    sample_positions = [int(total_frames * p) for p in [0.3, 0.5, 0.7]]
    all_text_y = []
    # 用于计算 x 范围的字幕文本框
    subtitle_boxes = []

    try:
        from rapidocr_onnxruntime import RapidOCR
        ocr = _create_ocr()
    except ImportError:
        return _default_subtitle_region(video_path)

    for frame_idx in sample_positions:
        frame_path = _extract_frame_at_index(video_path, frame_idx, fps)
        if not frame_path:
            continue

        result, _ = ocr(str(frame_path))
        if result:
            for box in result:
                bbox = box[0]  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
                x_center = sum(p[0] for p in bbox) / 4
                y_center = sum(p[1] for p in bbox) / 4

                # 只关注画面中下端居中区域：排除左右角标水印
                if (width * 0.1 < x_center < width * 0.9
                        and y_center > height * 0.7):
                    all_text_y.append(y_center)
                    subtitle_boxes.append(bbox)

        try:
            frame_path.unlink()
        except Exception:
            pass

    if not all_text_y:
        return _default_subtitle_region(video_path)

    # 取底部文本的包围盒（保证最小高度 50px）
    y_min = max(int(min(all_text_y)) - 15, int(height * 0.72))
    y_max = min(int(max(all_text_y)) + 15, height - 10)
    if y_max - y_min < 50:
        y_min = int(height * 0.78)
        y_max = int(height * 0.96)

    # x 范围：取字幕文本框的水平包围，加 margin
    if subtitle_boxes:
        x_min = max(int(min(min(p[0] for p in b) for b in subtitle_boxes)) - 30, 0)
        x_max = min(int(max(max(p[0] for p in b) for b in subtitle_boxes)) + 30, width)
    else:
        x_min = int(width * 0.08)
        x_max = int(width * 0.92)

    logger.debug(f"检测到字幕区域: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}], h={y_max-y_min}")
    return (x_min, y_min, x_max, y_max)


def _default_subtitle_region(video_path: Path) -> tuple[int, int, int, int]:
    """默认字幕区域：底部 25%。"""
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    else:
        width, height = 1920, 1080

    x1 = int(width * 0.05)
    y1 = int(height * 0.75)
    x2 = int(width * 0.95)
    y2 = int(height * 0.97)
    return (x1, y1, x2, y2)


def _capture_subtitle_frames(
    video_path: Path, output_dir: Path, region: tuple[int, int, int, int],
    interval_sec: float = 0.5,
) -> list[tuple[Path, float]]:
    """每隔 interval_sec 从字幕区域截取一帧，过滤与上一帧无变化的帧。

    Returns:
        [(帧路径, 时间戳), ...] 过滤后的帧列表
    """
    # 获取视频时长
    duration = _get_duration(video_path)
    if duration <= 0:
        return []

    x1, y1, x2, y2 = region
    ffmpeg = shutil.which("ffmpeg")

    frames = []
    prev_frame_data = None
    t = 0.5  # 从 0.5s 开始，跳过片头

    while t < duration - 0.2:
        # 截取字幕区域
        out_path = output_dir / f"sub_{t:.1f}s.png"

        if not out_path.exists():
            # 用 ffmpeg 截取并裁剪
            ts = _fmt_timestamp(t)
            cmd = [
                ffmpeg,
                "-ss", ts,
                "-i", str(video_path),
                "-vframes", "1",
                "-vf", f"crop={x2-x1}:{y2-y1}:{x1}:{y1}",
                "-y", str(out_path),
            ]
            try:
                subprocess.run(cmd, capture_output=True, timeout=10)
            except Exception:
                t += interval_sec
                continue

        if not out_path.exists() or out_path.stat().st_size == 0:
            t += interval_sec
            continue

        # 与上一帧比较，无变化则跳过
        try:
            img = cv2.imread(str(out_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                t += interval_sec
                continue

            if prev_frame_data is not None:
                diff = cv2.absdiff(img, prev_frame_data)
                changed_pct = np.count_nonzero(diff > 15) / diff.size
                if changed_pct < 0.02:  # 变化 < 2% → 跳过
                    out_path.unlink()  # 删除重复帧
                    t += interval_sec
                    continue

            prev_frame_data = img
            frames.append((out_path, t))
        except Exception:
            pass

        t += interval_sec

    return frames


def _create_ocr():
    """创建 RapidOCR 实例。

    注意：RapidOCR 的 PP-OCRv4 模型为轻量 CPU 优化模型。
    GPU 加速（CUDA/DirectML）需要满足：
    1. CUDA: onnxruntime-gpu + CUDA Toolkit + cuDNN
    2. DirectML: onnxruntime-directml + RapidOCR 需修改源码支持 DML provider
    当前这两种方案在 Python 3.13 + RapidOCR 1.2.x 下均不可用。
    CPU 推理速度（~3 fps）对于本项目已足够。
    """
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def _ocr_subtitle_frames(
    frames: list[tuple[Path, float]], region: tuple[int, int, int, int], config: Config
) -> list[SubtitleEntry]:
    """对字幕帧做 OCR 识别。"""
    try:
        ocr = _create_ocr()
    except ImportError:
        logger.error("RapidOCR 未安装")
        return []

    entries = []
    for frame_path, timestamp in frames:
        try:
            result, _ = ocr(str(frame_path))
            if result:
                texts = [item[1] for item in result if item[1].strip()]
                text = "".join(texts)
                if text.strip():
                    entries.append(SubtitleEntry(
                        start_sec=timestamp,
                        end_sec=timestamp + 0.5,
                        text=text,
                        frame_path=frame_path,
                    ))
        except Exception as e:
            logger.debug(f"字幕 OCR 失败 {frame_path.name}: {e}")

    return entries


def _is_valid_subtitle(text: str) -> bool:
    """判断 OCR 文本是否为有效字幕行（过滤水印、UI 噪音）。"""
    import re

    if not text or not text.strip():
        return False
    if len(text) < 4:       # 太短
        return False
    if len(text) > 120:     # 太长（UI 噪音拼接）
        return False

    # 中文字符占比 > 50%
    chinese = sum(1 for c in text if '一' <= c <= '鿿')
    if chinese / len(text) < 0.5:
        return False

    # 不能有连续 6+ 英文/数字（水印特征："01PasswordRedBullTAGHeuer"）
    if re.search(r'[A-Za-z0-9]{6,}', text):
        return False

    return True


def _dedup_subtitle_entries(entries: list[SubtitleEntry]) -> list[SubtitleEntry]:
    """合并相邻的相同字幕文本。"""
    if len(entries) <= 1:
        return entries

    merged = []
    current = entries[0]

    for next_entry in entries[1:]:
        # 相同文本 → 扩展时间段
        if next_entry.text.strip() == current.text.strip():
            current.end_sec = next_entry.end_sec
        else:
            merged.append(current)
            current = next_entry

    merged.append(current)
    return merged


def _extract_frame_at_index(video_path: Path, frame_idx: int, fps: float) -> Path | None:
    """在指定帧索引处截取一帧。"""
    import tempfile
    tmp = Path(tempfile.mktemp(suffix=".jpg"))
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None

    ts = frame_idx / fps
    cmd = [
        ffmpeg, "-ss", _fmt_timestamp(ts), "-i", str(video_path),
        "-vframes", "1", "-y", str(tmp),
    ]
    try:
        subprocess.run(cmd, capture_output=True, timeout=10)
        return tmp if tmp.exists() else None
    except Exception:
        return None


def _get_duration(video_path: Path) -> float:
    """获取视频时长。"""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0
    cmd = [
        ffprobe, "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return float(r.stdout.strip()) if r.stdout.strip() else 0.0
    except Exception:
        return 0.0


def _fmt_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def _save_subtitles(entries: list[SubtitleEntry], json_path: Path):
    """保存字幕到 JSON。"""
    data = [{
        "start_sec": e.start_sec,
        "end_sec": e.end_sec,
        "text": e.text,
        "frame": str(e.frame_path.name) if e.frame_path else None,
    } for e in entries]
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_subtitles(json_path: Path, subtitle_dir: Path) -> list[SubtitleEntry]:
    """从 JSON 加载字幕。"""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return [SubtitleEntry(
        start_sec=item["start_sec"],
        end_sec=item["end_sec"],
        text=item["text"],
        frame_path=subtitle_dir / item["frame"] if item.get("frame") else None,
    ) for item in data]
