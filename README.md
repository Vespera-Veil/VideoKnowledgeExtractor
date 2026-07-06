# 🎬 Video Knowledge Extractor

从视频中自动提取结构化知识——语音转录 + 屏幕 OCR + 字幕提取 + AI 整理，一条命令产出知识卡片。

## 原理

```
video.mp4
    │
    ├─→ [Stage 1] ffmpeg 提取音频 (16kHz mono WAV)
    │
    ├─→ [Stage 2] CapsWriter-Offline 语音转录 (WebSocket)
    │     输出：带时间戳的完整旁白文本
    │
    ├─→ [Stage 3] PySceneDetect 场景检测 → pHash 去重 → 关键帧
    │     输出：15-30 张不重复的关键截图
    │
    ├─→ [Stage 3.5] 硬字幕提取（如果有字幕）
    │     自动检测字幕区域 → 密集抽帧(0.5s) → 像素变化过滤
    │     → OCR 字幕区域 → 文本去重 → 干净字幕轨
    │
    ├─→ [Stage 4] RapidOCR 全帧 OCR (与字幕提取并行)
    │     输出：每帧识别出的所有文字（GitHub 链接、代码、UI 等）
    │
    ├─→ [Stage 5] 时间轴融合
    │     每 5 秒一个时间段，对齐语音 + OCR + 字幕
    │     → fusion.md（完整的时序融合文案）
    │
    └─→ [Stage 6] AI 整理 (DeepSeek / OpenAI 兼容 API)
          fusion.md + 提示词 → knowledge.md（结构化知识卡片）
```

### 核心思路

1. **语音转录**：通过 CapsWriter-Offline 将旁白转为文字
2. **画面 OCR**：对关键帧做文字识别，提取屏幕上出现的项目名、GitHub 地址、代码片段等
3. **字幕提取**：如果视频有硬编码字幕，自动检测字幕区域，密集抽帧 + OCR 生成干净字幕轨道；字幕文本同时用于校准/填补语音转录
4. **时序融合**：将同一时刻的"说了什么"和"画面上有什么"整合为一份完整文案
5. **AI 整理**：将融合文案交给大模型，按模板提取项目名、技术栈、简介等结构化字段

## 效果示例

输入一个 42 秒的小红书 AI 项目视频，输出：

```markdown
# Arnis

| 字段 | 内容 |
|------|------|
| **项目名称** | Arnis |
| **GitHub** | https://github.com/louis-e/arnis |
| **技术栈** | Rust, Minecraft, OpenStreetMap |
| **Stars** | 16.2k |
| **一句话描述** | 输入城市名在 Minecraft 中生成真实世界可探索地图 |

## 项目简介
Arnis 是一个用 Rust 编写的开源工具，利用 OpenStreetMap 的...
```

## 依赖

### 必须安装

| 工具 | 用途 | 安装 |
|------|------|------|
| **Python 3.10+** | 运行环境 | `python.org` |
| **FFmpeg** | 音频提取、视频截帧 | `winget install ffmpeg` 或 `brew install ffmpeg` |
| **CapsWriter-Offline** | 语音转录（中文识别） | [GitHub](https://github.com/HaujetZhao/CapsWriter-Offline) |

### CapsWriter-Offline 配置

1. 下载 [CapsWriter-Offline](https://github.com/HaujetZhao/CapsWriter-Offline)
2. 启动 Server：双击 `start_server.exe`（模型加载约 5 秒）
3. 本项目通过 WebSocket 直连 Server，自动完成转录

### Python 依赖

```bash
pip install -r requirements.txt
```

```
opencv-python     # 图像处理
scenedetect       # 场景检测
imagehash         # 感知哈希去重
Pillow            # 图片加载
rapidocr-onnxruntime  # OCR 文字识别
pyyaml            # 配置解析
loguru            # 日志
jinja2            # 提示词模板
requests          # LLM API 调用
gradio            # Web UI（可选）
```

## 快速开始

### 1. 配置

编辑 `config.yaml`：

```yaml
transcription:
  capswriter:
    server_path: "D:/Program/CapsWriter-Offline/core_server.py"
    client_path: "D:/Program/CapsWriter-Offline/core_client.py"

llm:
  api_key: "sk-your-deepseek-key"  # 可选，用于 AI 整理
```

### 2. 命令行

```bash
# 处理单个视频
python -m vke.main --video input/demo.mp4

# 批量处理
python -m vke.main --input input/
```

### 3. Web UI

```bash
python -m vke.ui
# 浏览器打开 http://127.0.0.1:7860
```

## 项目结构

```
VideoKnowledgeExtractor/
├── vke/
│   ├── main.py              # CLI 入口
│   ├── pipeline.py           # 流水线编排
│   ├── ui.py                 # Gradio Web UI
│   ├── stage_audio.py        # Stage 1: ffmpeg 音频提取
│   ├── stage_transcribe.py   # Stage 2: CapsWriter WebSocket 转录
│   ├── stage_keyframes.py    # Stage 3: 关键帧抽取 + pHash 去重
│   ├── stage_subtitle.py     # Stage 3.5: 硬字幕提取
│   ├── stage_ocr.py          # Stage 4: RapidOCR 全帧识别
│   ├── stage_fuse.py         # Stage 5: 时间轴融合 → fusion.md
│   ├── stage_llm.py          # Stage 6: AI 整理 → knowledge.md
│   ├── config.py             # 配置加载
│   ├── models.py             # 数据模型
│   └── util/                 # 工具函数
├── templates/
│   └── knowledge.j2          # LLM 提示词模板
├── config.yaml               # 配置文件
├── requirements.txt
├── input/                    # 视频放这里
├── output/                   # 处理结果
└── INDEX.md                  # 知识库索引
```

## License

MIT
