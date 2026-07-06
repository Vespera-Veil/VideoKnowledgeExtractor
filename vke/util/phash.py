"""感知哈希（pHash）图像去重。"""

import cv2
import imagehash
from PIL import Image
from pathlib import Path
from loguru import logger


def compute_phash(image_path: Path, hash_size: int = 16) -> imagehash.ImageHash | None:
    """计算一张图片的感知哈希。

    Args:
        image_path: 图片路径
        hash_size: 哈希精度，越大越敏感

    Returns:
        ImageHash 对象，失败返回 None
    """
    try:
        img = Image.open(image_path)
        return imagehash.phash(img, hash_size=hash_size)
    except Exception as e:
        logger.warning(f"计算 pHash 失败 {image_path.name}: {e}")
        return None


def compute_phash_cv2(image_path: Path, hash_size: int = 16) -> str | None:
    """使用 OpenCV 计算感知哈希（备用方案）。

    返回十六进制字符串，失败返回 None。
    """
    try:
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        resized = cv2.resize(img, (hash_size + 1, hash_size))
        diff = resized[:, 1:] > resized[:, :-1]
        # 转为十六进制
        flat = diff.flatten()
        hex_str = ""
        for i in range(0, len(flat), 4):
            val = flat[i] * 8 + flat[i+1] * 4 + flat[i+2] * 2 + flat[i+3] * 1 if i + 3 < len(flat) else 0
            hex_str += hex(val)[2:]
        return hex_str
    except Exception as e:
        logger.warning(f"计算 pHash (cv2) 失败 {image_path.name}: {e}")
        return None


def deduplicate_frames(
    frame_paths: list[Path],
    timestamps: list[float],
    hamming_threshold: int = 8,
    hash_size: int = 16,
) -> tuple[list[Path], list[float]]:
    """使用 pHash 去重关键帧列表。

    遍历帧列表，如果当前帧与上一个保留帧的汉明距离 < 阈值，
    则跳过（视为重复）。

    Args:
        frame_paths: 帧图片路径列表（按时间排序）
        timestamps: 对应的时间戳
        hamming_threshold: 汉明距离阈值，越小越严格
        hash_size: pHash 精度

    Returns:
        (去重后的帧路径列表, 对应时间戳列表)
    """
    if len(frame_paths) <= 1:
        return frame_paths, timestamps

    logger.info(f"开始 pHash 去重: {len(frame_paths)} 帧, 阈值={hamming_threshold}")

    hashes: list[imagehash.ImageHash] = []
    for fp in frame_paths:
        h = compute_phash(fp, hash_size=hash_size)
        hashes.append(h)

    kept_frames = [frame_paths[0]]
    kept_timestamps = [timestamps[0]]

    for i in range(1, len(frame_paths)):
        h_curr = hashes[i]
        h_last = hashes[len(kept_frames) - 1]

        if h_curr is None or h_last is None:
            # 无法计算哈希时保守保留
            kept_frames.append(frame_paths[i])
            kept_timestamps.append(timestamps[i])
            continue

        distance = h_curr - h_last
        if distance >= hamming_threshold:
            kept_frames.append(frame_paths[i])
            kept_timestamps.append(timestamps[i])

    removed = len(frame_paths) - len(kept_frames)
    logger.info(f"pHash 去重完成: {len(frame_paths)} → {len(kept_frames)} 帧 (移除 {removed} 张)")

    return kept_frames, kept_timestamps
