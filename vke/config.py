"""配置加载与校验。"""

from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    format: str = "wav"
    ffmpeg_path: str | None = None


@dataclass
class CapsWriterConfig:
    mode: str = "cli"
    python_path: str = "python"
    server_path: str | None = None
    client_path: str | None = None
    server_host: str = "127.0.0.1"
    server_port: int = 6006
    server_startup_timeout: int = 90
    timeout: int = 600
    extra_hotwords: list[str] = field(default_factory=list)


@dataclass
class TranscriptionConfig:
    engine: str = "capswriter"
    capswriter: CapsWriterConfig = field(default_factory=CapsWriterConfig)


@dataclass
class SceneConfig:
    threshold: float = 27.0
    min_scene_length_sec: float = 1.5


@dataclass
class UniformConfig:
    fps: float = 0.5


@dataclass
class DedupConfig:
    enabled: bool = True
    hash_size: int = 16
    hamming_threshold: int = 8
    min_keyframes: int = 3


@dataclass
class KeyframesConfig:
    method: str = "hybrid"
    scene: SceneConfig = field(default_factory=SceneConfig)
    uniform: UniformConfig = field(default_factory=UniformConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)


@dataclass
class PaddleOCRConfig:
    lang: str = "ch"
    use_gpu: bool = True
    det_db_thresh: float = 0.3
    rec_batch_num: int = 6
    min_confidence: float = 0.5


@dataclass
class OCRConfig:
    engine: str = "paddle"
    paddle: PaddleOCRConfig = field(default_factory=PaddleOCRConfig)
    skip_empty_frames: bool = True


@dataclass
class FusionConfig:
    time_segment_sec: float = 5.0
    transcript_match_window: float = 3.0
    ocr_match_window: float = 5.0
    ocr_text_similarity: float = 0.85
    include_frame_refs: bool = True


@dataclass
class LLMConfig:
    provider: str = "deepseek"
    api_key: str = ""
    api_base: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    max_tokens: int = 4096
    max_input_chars: int | None = 8000
    temperature: float = 0.1
    timeout: int = 120


@dataclass
class GeneralConfig:
    log_level: str = "INFO"
    clean_temp: bool = True
    ffmpeg_present: bool = True


@dataclass
class PathsConfig:
    input_dir: str = "input"
    output_dir: str = "output"


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    keyframes: KeyframesConfig = field(default_factory=KeyframesConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    general: GeneralConfig = field(default_factory=GeneralConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """从 YAML 文件加载配置。"""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        return cls(
            paths=PathsConfig(**raw.get("paths", {})),
            audio=AudioConfig(**raw.get("audio", {})),
            transcription=TranscriptionConfig(
                engine=raw.get("transcription", {}).get("engine", "capswriter"),
                capswriter=CapsWriterConfig(
                    **raw.get("transcription", {}).get("capswriter", {})
                ),
            ),
            keyframes=KeyframesConfig(
                method=raw.get("keyframes", {}).get("method", "hybrid"),
                scene=SceneConfig(**raw.get("keyframes", {}).get("scene", {})),
                uniform=UniformConfig(**raw.get("keyframes", {}).get("uniform", {})),
                dedup=DedupConfig(**raw.get("keyframes", {}).get("dedup", {})),
            ),
            ocr=OCRConfig(
                engine=raw.get("ocr", {}).get("engine", "paddle"),
                paddle=PaddleOCRConfig(**raw.get("ocr", {}).get("paddle", {})),
                skip_empty_frames=raw.get("ocr", {}).get("skip_empty_frames", True),
            ),
            fusion=FusionConfig(**raw.get("fusion", {})),
            llm=LLMConfig(**raw.get("llm", {})),
            general=GeneralConfig(**raw.get("general", {})),
        )

    def resolve_input_dir(self, base_dir: Path) -> Path:
        p = Path(self.paths.input_dir)
        return p if p.is_absolute() else base_dir / p

    def resolve_output_dir(self, base_dir: Path) -> Path:
        p = Path(self.paths.output_dir)
        return p if p.is_absolute() else base_dir / p
