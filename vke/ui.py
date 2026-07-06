"""Gradio Web UI for Video Knowledge Extractor."""

import threading
from pathlib import Path

import gradio as gr

from vke.config import Config
from vke.pipeline import process_video

BASE_DIR = Path(__file__).resolve().parent.parent


def process_with_progress(video_file, config_path, progress=gr.Progress()):
    """运行流水线，返回 summary, fusion.md, srt, knowledge.md。"""
    if video_file is None:
        return "请先选择一个视频文件", "", "", ""

    video_path = Path(video_file)
    progress(0.0, desc="加载...")

    config = Config.from_yaml(BASE_DIR / "config.yaml")
    if config_path and Path(config_path).exists():
        config = Config.from_yaml(config_path)

    # 复制到 input
    import shutil
    input_dir = config.resolve_input_dir(BASE_DIR)
    input_dir.mkdir(parents=True, exist_ok=True)
    dest = input_dir / video_path.name
    if video_path != dest:
        shutil.copy2(video_path, dest)

    # 后台运行
    result_container = {}
    error_container = {}

    def run():
        try:
            result_container["result"] = process_video(dest, config, BASE_DIR)
        except Exception as e:
            error_container["error"] = str(e)

    thread = threading.Thread(target=run)
    thread.start()

    stages = [
        (0.10, "提取音频..."),
        (0.18, "语音转录..."),
        (0.28, "关键帧 + 字幕 + OCR (并行)..."),
        (0.85, "文案融合..."),
        (0.94, "AI 整理 knowledge.md..."),
    ]
    cur = 0
    lp = 0.05
    while thread.is_alive():
        if cur < len(stages):
            t, d = stages[cur]
            lp = min(lp + max((t - lp) / 20, 0.01), t)
            progress(lp, desc=d)
            if lp >= t:
                cur += 1
        thread.join(0.5)
    progress(1.0, desc="完成!")

    if "error" in error_container:
        return f"❌ 处理失败: {error_container['error']}", "", "", ""

    result = result_container.get("result")
    if result is None:
        return "❌ 处理失败: 未知错误", "", "", ""

    out = BASE_DIR / "output" / result.video_name

    # 摘要
    has_t = result.transcript and not result.transcript.is_empty
    kf = len(result.keyframe_set) if result.keyframe_set else 0
    errs = len(result.errors)
    warns = len(result.warnings)

    # 字幕数量
    sub_n = 0
    sub_json = out / "subtitles.json"
    if sub_json.exists():
        import json
        sub_n = len(json.loads(sub_json.read_text(encoding="utf-8")))

    summary = f"""## ✅ 处理完成
| 项目 | 结果 |
|------|------|
| 时长 | {result.video_duration:.0f}s |
| 语音转录 | {'✅ ' + str(len(result.transcript.full_text)) + ' 字' if has_t else '❌ 空'} |
| 关键帧 | {kf} 张 |
| 字幕 | {sub_n} 条 |
| 错误/警告 | {errs}/{warns} |
"""

    # fusion.md
    fusion_md = ""
    if result.fusion_md_path and result.fusion_md_path.exists():
        fusion_md = result.fusion_md_path.read_text(encoding="utf-8")[:8000]

    # SRT
    srt_text = ""
    for f in out.glob("*.srt"):
        srt_text = f.read_text(encoding="utf-8")[:5000]
        break

    # knowledge.md
    kn_md = ""
    kn_path = out / "knowledge.md"
    if kn_path.exists():
        kn_md = kn_path.read_text(encoding="utf-8")
    else:
        kn_md = "*knowledge.md 未生成（需配置 LLM API Key）*"

    return summary, fusion_md, srt_text, kn_md


def create_ui():
    """创建 Gradio 界面。"""
    with gr.Blocks(title="Video Knowledge Extractor") as app:
        gr.HTML("<h1 style='text-align:center'>🎬 Video Knowledge Extractor</h1>"
                "<p style='text-align:center;color:#888'>视频 → 语音+OCR+字幕 → AI 知识卡片</p>")

        with gr.Row():
            with gr.Column(scale=1):
                video_input = gr.File(label="选择视频", file_types=[".mp4", ".mov", ".mkv", ".avi"])
                process_btn = gr.Button("🚀 开始提取", variant="primary", size="lg")
                summary_output = gr.Markdown("等待处理...")

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.TabItem("🤖 knowledge.md"):
                        kn_output = gr.Markdown("*处理完成后在此显示...*")
                    with gr.TabItem("📄 fusion.md"):
                        fusion_output = gr.Markdown("*处理完成后在此显示...*")
                    with gr.TabItem("📝 字幕 (SRT)"):
                        srt_output = gr.Textbox(lines=18, max_lines=30)

        process_btn.click(
            fn=process_with_progress,
            inputs=[video_input, gr.State("config.yaml")],
            outputs=[summary_output, fusion_output, srt_output, kn_output],
        )

    return app


def main():
    app = create_ui()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True)


if __name__ == "__main__":
    main()
