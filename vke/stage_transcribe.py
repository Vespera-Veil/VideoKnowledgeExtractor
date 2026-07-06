"""Stage 2: CapsWriter-Offline 语音转录（WebSocket 直连，模拟客户端行为）。

完全模拟 CapsWriter 客户端拖拽文件的处理方式：
1. 对原始媒体文件直接 ffmpeg 转 f32le（不经过 WAV 中间格式）
2. 使用 CapsWriter 默认分段参数 (file_seg_duration=60, file_seg_overlap=4)
3. WebSocket 连接后发送音频，接收识别结果
"""

import asyncio
import base64
import json
import re
import time
import uuid
from pathlib import Path
from loguru import logger
import websockets

from vke.config import Config
from vke.models import Transcript, TranscriptSegment


def transcribe(media_path: Path, output_dir: Path, config: Config) -> Transcript:
    """模拟 CapsWriter 客户端：对原始媒体文件直接转录。

    Args:
        media_path: 原始媒体文件路径 (mp4/mov/wav 等，ffmpeg 支持的格式)
        output_dir: 输出目录
        config: 配置

    Returns:
        Transcript 对象
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cap_config = config.transcription.capswriter

    server_host = getattr(cap_config, 'server_host', '127.0.0.1')
    server_port = getattr(cap_config, 'server_port', 6016)
    server_url = f"ws://{server_host}:{server_port}"

    try:
        result = asyncio.run(_transcribe_via_websocket(media_path, server_url, cap_config))
    except Exception as e:
        logger.error(f"转录异常: {e}")
        return _empty_transcript(str(e))

    if result is None:
        return _empty_transcript("转录失败")

    text = result.get("text", "")
    timestamps = result.get("timestamps", [])
    tokens = result.get("tokens", [])

    if not text:
        logger.warning("转录结果为空")
        return _empty_transcript("转录结果为空")

    # 保存输出文件到 output_dir
    _save_results(output_dir / media_path.stem, result)

    # 过滤噪声 token 并构建 Transcript
    segments = _build_segments_from_tokens(timestamps, tokens)
    full_text = "".join(t.replace("@", "") for t in tokens)

    logger.info(f"转录完成: {len(segments)} 段, {len(full_text)} 字")

    return Transcript(segments=segments, full_text=full_text, source="capswriter-offline")


async def _transcribe_via_websocket(media_path: Path, server_url: str, cap_config) -> dict | None:
    """通过 WebSocket 发送原始媒体文件（模拟 CapsWriter 客户端）。

    与 CapsWriter 客户端完全一致的流程：
    - ffmpeg 直接对原始文件转 f32le
    - seg_duration=60, seg_overlap=4（CapsWriter 默认值）
    - context 为空字符串
    """
    if not media_path.exists():
        logger.error(f"文件不存在: {media_path}")
        return None

    logger.info(f"连接 CapsWriter Server: {server_url}")

    timeout = getattr(cap_config, 'timeout', 600)

    # CapsWriter 客户端的默认参数
    seg_duration = 60
    seg_overlap = 4

    try:
        async with websockets.connect(
            server_url,
            subprotocols=["binary"],
            max_size=None,
            close_timeout=10,
        ) as ws:
            logger.info("WebSocket 已连接，发送音频...")

            task_id = str(uuid.uuid1())

            # 与 CapsWriter 客户端完全一致的 ffmpeg 命令
            import subprocess
            ffmpeg_cmd = [
                "ffmpeg", "-i", str(media_path),
                "-f", "f32le", "-ac", "1", "-ar", "16000", "-",
            ]

            process = await asyncio.create_subprocess_exec(
                *ffmpeg_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )

            # CapsWriter 客户端使用 1 分钟分块: 16000 * 4 * 60
            chunk_size = 16000 * 4 * 60
            bytes_sent = 0
            start_time = time.time()

            while True:
                data = await process.stdout.read(chunk_size)
                if not data:
                    break

                bytes_sent += len(data)

                message = {
                    "task_id": task_id,
                    "seg_duration": seg_duration,
                    "seg_overlap": seg_overlap,
                    "is_final": False,
                    "time_start": start_time,
                    "time_frame": time.time(),
                    "source": "file",
                    "data": base64.b64encode(data).decode("utf-8"),
                    "context": "",
                }
                await ws.send(json.dumps(message, ensure_ascii=False))

            # 发送结束标志
            final_message = {
                "task_id": task_id,
                "seg_duration": seg_duration,
                "seg_overlap": seg_overlap,
                "is_final": True,
                "time_start": start_time,
                "time_frame": time.time(),
                "source": "file",
                "data": "",
                "context": "",
            }
            await ws.send(json.dumps(final_message, ensure_ascii=False))
            await process.wait()

            audio_duration = bytes_sent / 4 / 16000
            logger.info(f"音频已发送: {audio_duration:.1f}s，等待识别结果...")

            # 接收结果
            while True:
                raw = await ws.recv()
                msg = json.loads(raw)

                if msg.get("is_final"):
                    elapsed = time.time() - start_time
                    text = msg.get("text", "")
                    logger.info(f"识别完成: {len(text)} 字, 耗时 {elapsed:.1f}s")
                    return msg

    except websockets.exceptions.ConnectionClosed as e:
        logger.error(f"WebSocket 连接断开: {e}")
        return None
    except asyncio.TimeoutError:
        logger.error(f"转录超时 ({timeout}s)")
        return None
    except Exception as e:
        logger.error(f"转录异常: {e}")
        return None


def _save_results(base_path: Path, result: dict):
    """保存转录结果文件。"""
    text = result.get("text", "")
    text_accu = result.get("text_accu", text)
    timestamps = result.get("timestamps", [])
    tokens = result.get("tokens", [])

    # merge.txt
    merge_path = Path(str(base_path) + ".merge.txt")
    merge_path.write_text(text_accu, encoding="utf-8")

    # txt
    txt_path = Path(str(base_path) + ".txt")
    txt_path.write_text(text, encoding="utf-8")

    # json
    json_path = Path(str(base_path) + ".json")
    json_path.write_text(
        json.dumps({"timestamps": timestamps, "tokens": tokens}, ensure_ascii=False),
        encoding="utf-8",
    )

    # srt
    _generate_srt(timestamps, tokens, text, Path(str(base_path) + ".srt"))

    logger.debug(f"转录文件已保存: {base_path}")


def _generate_srt(timestamps: list, tokens: list, text: str, srt_path: Path):
    """生成 SRT 字幕文件，按标点分句。"""
    words = []
    for ts, token in zip(timestamps, tokens):
        clean = token.replace("@", "")
        words.append({"word": clean, "start": ts, "end": ts + 0.2})

    for i in range(len(words) - 1):
        words[i]["end"] = min(words[i]["end"], words[i + 1]["start"])

    SENTENCE_PUNCT = re.compile(r'([^。？！.?!]+[。？！.?!])')
    raw_text = "".join(w["word"] for w in words)
    sentences = SENTENCE_PUNCT.findall(raw_text)

    matched_len = sum(len(s) for s in sentences)
    if matched_len < len(raw_text):
        remaining = raw_text[matched_len:].strip()
        if remaining:
            sentences.append(remaining)

    srt_entries = []
    word_idx = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        sent_words = []
        remaining = sentence
        fail_count = 0
        while word_idx < len(words) and remaining and fail_count < 10:
            w = words[word_idx]["word"]
            if remaining.startswith(w):
                sent_words.append(words[word_idx])
                remaining = remaining[len(w):]
                word_idx += 1
                fail_count = 0
            elif remaining[0] in "，, ":
                remaining = remaining[1:]
            else:
                word_idx += 1
                fail_count += 1
        if sent_words:
            srt_entries.append((sent_words[0]["start"], sent_words[-1]["end"], sentence))

    with open(srt_path, "w", encoding="utf-8") as f:
        for i, (start, end, srt_line) in enumerate(srt_entries, 1):
            h = int(start // 3600)
            m = int((start % 3600) // 60)
            s = int(start % 60)
            ms = int((start - int(start)) * 1000)
            st = f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
            h = int(end // 3600)
            m = int((end % 3600) // 60)
            s = int(end % 60)
            ms = int((end - int(end)) * 1000)
            et = f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
            f.write(f"{i}\n{st} --> {et}\n{srt_line}\n\n")


def _build_segments_from_tokens(
    timestamps: list[float],
    tokens: list[str],
) -> list[TranscriptSegment]:
    """从词级时间戳构建句子级段落，过滤噪声。"""
    SENTENCE_ENDS = {"。", "？", "！", ".", "?", "!"}

    def is_noise(t: str) -> bool:
        t = t.replace("@", "")
        if not t.strip():
            return True
        # 纯标点序列
        if all(c in "!！,，.。" for c in t):
            return True
        return False

    segments = []
    current_tokens = []
    current_start = None

    for ts, token in zip(timestamps, tokens):
        if is_noise(token):
            continue

        clean = token.replace("@", "")

        if current_start is None:
            current_start = ts

        current_tokens.append(clean)

        if clean in SENTENCE_ENDS:
            text = "".join(current_tokens)
            if text.strip():
                segments.append(TranscriptSegment(
                    start_sec=current_start,
                    end_sec=ts + 0.3,
                    text=text,
                ))
            current_tokens = []
            current_start = None

    if current_tokens and current_start is not None:
        text = "".join(current_tokens)
        if text.strip():
            segments.append(TranscriptSegment(
                start_sec=current_start,
                end_sec=timestamps[-1] + 0.3,
                text=text,
            ))

    return segments


def _empty_transcript(reason: str = "") -> Transcript:
    if reason:
        logger.warning(f"转录为空: {reason}")
    return Transcript(segments=[], full_text="", source="capswriter-offline")
