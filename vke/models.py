"""数据模型定义。"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SubtitleEntry:
    """一条提取的字幕（OCR识别+去重后）。"""
    start_sec: float
    end_sec: float
    text: str
    frame_path: Path | None = None  # 代表性字幕帧

    @property
    def duration(self) -> float:
        return self.end_sec - self.start_sec


@dataclass
class TranscriptSegment:
    """语音转录的一个片段。"""
    start_sec: float
    end_sec: float
    text: str
    confidence: float = 1.0


@dataclass
class Transcript:
    """完整语音转录结果。"""
    segments: list[TranscriptSegment] = field(default_factory=list)
    full_text: str = ""
    source: str = "capswriter-offline"

    @property
    def is_empty(self) -> bool:
        return len(self.segments) == 0 or (len(self.segments) == 1 and not self.segments[0].text.strip())


@dataclass
class OCRBox:
    """单个 OCR 检测框。"""
    text: str
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float


@dataclass
class OCRResult:
    """单帧的 OCR 结果。"""
    frame_path: Path
    timestamp_sec: float
    boxes: list[OCRBox] = field(default_factory=list)

    @property
    def combined_text(self) -> str:
        """合并所有检测框的文本。"""
        return "\n".join(box.text for box in self.boxes if box.text.strip())

    @property
    def has_text(self) -> bool:
        return len(self.boxes) > 0 and any(box.text.strip() for box in self.boxes)


@dataclass
class KeyframeSet:
    """去重后的关键帧集合。"""
    frames: list[Path] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    source_method: str = ""  # "scene-detect" | "uniform" | "hybrid-fallback"

    def __len__(self) -> int:
        return len(self.frames)


@dataclass
class FusedSegment:
    """融合后的一个时间段。"""
    start_sec: float
    end_sec: float
    transcript_text: str = ""     # 这段时间的语音内容
    ocr_texts: list[str] = field(default_factory=list)  # 屏幕上检测到的文字
    keyframe_path: Path | None = None  # 最近的关键帧


@dataclass
class PipelineResult:
    """流水线处理结果。"""
    video_name: str
    video_duration: float
    audio_path: Path | None = None
    transcript: Transcript | None = None
    keyframe_set: KeyframeSet | None = None
    ocr_results: list[OCRResult] = field(default_factory=list)
    subtitles: list[SubtitleEntry] = field(default_factory=list)
    fused_segments: list[FusedSegment] = field(default_factory=list)
    fusion_md_path: Path | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return len(self.errors) == 0
