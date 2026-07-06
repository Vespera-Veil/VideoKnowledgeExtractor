"""时间码工具函数。"""


def sec_to_tc(seconds: float) -> str:
    """秒数转为 MM:SS 格式。"""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def sec_to_tc_ms(seconds: float) -> str:
    """秒数转为 HH:MM:SS.ms 格式。"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def parse_timestamp(line: str) -> tuple[float, float] | None:
    """从转录文本行解析时间戳。

    支持格式:
        [00:00.0-00:02.3] 文本内容
        [00:00:00.000 --> 00:00:02.300] 文本内容
        [0.0s - 2.3s] 文本内容

    Returns:
        (start_sec, end_sec) 或 None
    """
    import re

    # 格式1: [MM:SS.ms-MM:SS.ms]
    m = re.match(r"\[(\d+):(\d+)\.(\d+)-(\d+):(\d+)\.(\d+)\]", line)
    if m:
        start = int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1000
        end = int(m.group(4)) * 60 + int(m.group(5)) + int(m.group(6)) / 1000
        return start, end

    # 格式2: [HH:MM:SS.ms --> HH:MM:SS.ms] (SRT 风格)
    m = re.match(r"\[(\d+):(\d+):(\d+)\.(\d+)\s*-->\s*(\d+):(\d+):(\d+)\.(\d+)\]", line)
    if m:
        start = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000
        end = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000
        return start, end

    # 格式3: [X.Xs - X.Xs]
    m = re.match(r"\[(\d+\.?\d*)s\s*-\s*(\d+\.?\d*)s\]", line)
    if m:
        return float(m.group(1)), float(m.group(2))

    return None


def get_timestamp_from_path(frame_path) -> float | None:
    """从关键帧文件名提取时间戳。

    支持命名格式: frame_042_12.5s.png, frame_00123.png (帧号需配合fps)
    """
    import re
    name = frame_path.stem if hasattr(frame_path, 'stem') else str(frame_path)

    # frame_042_12.5s 格式
    m = re.search(r"_(\d+\.?\d*)s", name)
    if m:
        return float(m.group(1))
    return None
