"""Direct CapsWriter transcription via WebSocket.

Bypasses the CapsWriter client executable and communicates
directly with the running CapsWriter server using the same
WebSocket protocol as the official client.

Protocol (from CapsWriter source):
- Audio format: f32le, 1 channel, 16000 Hz
- WebSocket: ws://127.0.0.1:6016, subprotocol: ["binary"]
- Messages: JSON with base64-encoded f32le audio chunks
"""

import asyncio
import base64
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import websockets


async def transcribe_file(audio_path: str, server_url: str = "ws://127.0.0.1:6016"):
    """Transcribe an audio file using CapsWriter server."""

    audio_path = Path(audio_path)
    if not audio_path.exists():
        print(f"ERROR: Audio file not found: {audio_path}")
        return None

    print(f"Connecting to CapsWriter server: {server_url}")

    try:
        async with websockets.connect(
            server_url,
            subprotocols=["binary"],
            max_size=None,
        ) as ws:
            print("Connected. Sending audio...")

            task_id = str(uuid.uuid1())

            # Build ffmpeg command to convert audio to f32le raw PCM
            ffmpeg_cmd = [
                "ffmpeg", "-i", str(audio_path),
                "-f", "f32le", "-ac", "1", "-ar", "16000", "-"
            ]

            process = await asyncio.create_subprocess_exec(
                *ffmpeg_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )

            chunk_size = 16000 * 4 * 60  # 1 minute of f32le audio
            bytes_sent = 0
            start_time = time.time()

            while True:
                data = await process.stdout.read(chunk_size)
                if not data:
                    break

                bytes_sent += len(data)
                progress = bytes_sent / 4 / 16000
                print(f"  Sending: {progress:.1f}s", end="\r")

                message = {
                    "task_id": task_id,
                    "seg_duration": 30,
                    "seg_overlap": 3,
                    "is_final": False,
                    "time_start": start_time,
                    "time_frame": time.time(),
                    "source": "file",
                    "data": base64.b64encode(data).decode("utf-8"),
                    "context": [],
                }
                await ws.send(json.dumps(message))

            # Send final message
            print(f"  Sending: {bytes_sent / 4 / 16000:.1f}s (finalizing...)")

            final_message = {
                "task_id": task_id,
                "seg_duration": 30,
                "seg_overlap": 3,
                "is_final": True,
                "time_start": start_time,
                "time_frame": time.time(),
                "source": "file",
                "data": "",
                "context": [],
            }
            await ws.send(json.dumps(final_message))
            await process.wait()

            # Receive results
            print("Receiving transcription...")
            last_progress = 0

            while True:
                raw = await ws.recv()
                msg = json.loads(raw)

                if "duration" in msg:
                    print(f"  Progress: {msg['duration']:.1f}s", end="\r")

                if msg.get("is_final"):
                    elapsed = time.time() - start_time
                    print(f"\nTranscription complete in {elapsed:.1f}s")
                    return msg

    except websockets.exceptions.ConnectionClosed as e:
        print(f"ERROR: Connection closed: {e}")
        return None
    except Exception as e:
        print(f"ERROR: {e}")
        return None


def main():
    if len(sys.argv) < 2:
        print("Usage: python direct_transcribe.py <audio_file> [server_url]")
        sys.exit(1)

    audio_path = sys.argv[1]
    server_url = sys.argv[2] if len(sys.argv) > 2 else "ws://127.0.0.1:6016"

    result = asyncio.run(transcribe_file(audio_path, server_url))

    if result:
        text = result.get("text", "")
        timestamps = result.get("timestamps", [])
        tokens = result.get("tokens", [])

        output_base = Path(audio_path).with_suffix("")

        # Save merge.txt (continuous text)
        text_accu = result.get("text_accu", text)
        merge_path = Path(str(output_base) + ".merge.txt")
        with open(merge_path, "w", encoding="utf-8") as f:
            f.write(text_accu)
        print(f"Saved: {merge_path}")

        # Save txt (split text)
        txt_path = Path(str(output_base) + ".txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Saved: {txt_path}")

        # Save JSON (timestamps + tokens)
        json_path = Path(str(output_base) + ".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"timestamps": timestamps, "tokens": tokens}, f, ensure_ascii=False)
        print(f"Saved: {json_path}")

        # Generate SRT
        _generate_srt(timestamps, tokens, text, Path(str(output_base) + ".srt"))

        print(f"\nTranscription ({len(text)} chars):")
        print(text[:200] + "..." if len(text) > 200 else text)
    else:
        print("Transcription failed")
        sys.exit(1)


def _generate_srt(timestamps, tokens, text, srt_path):
    """Generate SRT subtitle file from word-level timestamps and text."""
    # Use CapsWriter's approach: split text by punctuation, match to timestamps
    import re

    # Build word-level info
    words = []
    for ts, token in zip(timestamps, tokens):
        clean = token.replace("@", "")
        words.append({"word": clean, "start": ts, "end": ts + 0.2})

    # Fix end times
    for i in range(len(words) - 1):
        words[i]["end"] = min(words[i]["end"], words[i + 1]["start"])

    # Split text into lines (matching CapsWriter's smart_split output)
    lines = text.splitlines()

    # Assign words to lines
    srt_entries = []
    word_idx = 0

    for line in lines:
        if not line.strip():
            continue

        line_words = []
        remaining = line

        # Simple word matching
        while word_idx < len(words) and remaining:
            w = words[word_idx]["word"]
            if remaining.startswith(w):
                line_words.append(words[word_idx])
                remaining = remaining[len(w):]
                word_idx += 1
            elif remaining[0] in "，。？！,.?!":
                remaining = remaining[1:]
            elif remaining[0] == " ":
                remaining = remaining[1:]
            else:
                word_idx += 1
                if word_idx >= len(words):
                    break

        if line_words:
            start = line_words[0]["start"]
            end = line_words[-1]["end"]
            srt_entries.append((start, end, line))

    # Write SRT
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, (start, end, line) in enumerate(srt_entries, 1):
            f.write(f"{i}\n")
            f.write(f"{_format_srt_time(start)} --> {_format_srt_time(end)}\n")
            f.write(f"{line}\n\n")

    print(f"Saved: {srt_path}")


def _format_srt_time(seconds: float) -> str:
    """Format seconds to SRT timestamp: HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


if __name__ == "__main__":
    main()
