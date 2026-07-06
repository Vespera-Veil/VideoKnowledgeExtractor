"""Stage 6: AI 整理 — 调 LLM API 从 fusion.md 生成 knowledge.md。"""

import json
from pathlib import Path
from jinja2 import Environment, FileSystemLoader
from loguru import logger
import requests

from vke.config import Config


# Jinja2 模板环境
_tpl_env = None


def _get_template(name: str):
    global _tpl_env
    if _tpl_env is None:
        tpl_dir = Path(__file__).resolve().parent.parent / "templates"
        _tpl_env = Environment(loader=FileSystemLoader(str(tpl_dir)))
    return _tpl_env.get_template(name)


def generate_knowledge(
    fusion_path: Path,
    video_name: str,
    video_duration: float,
    output_dir: Path,
    config: Config,
) -> Path | None:
    """从 fusion.md 生成 knowledge.md。

    Args:
        fusion_path: fusion.md 文件路径
        video_name: 视频名
        video_duration: 视频时长（秒）
        output_dir: 输出目录
        config: 配置

    Returns:
        knowledge.md 路径，失败返回 None
    """
    llm_config = config.llm

    if not llm_config.api_key:
        logger.warning("未配置 LLM API Key，跳过 AI 整理")
        return None

    if not fusion_path.exists():
        logger.error(f"fusion.md 不存在: {fusion_path}")
        return None

    fusion_content = fusion_path.read_text(encoding="utf-8")

    # 限制长度，避免超 token
    max_chars = llm_config.max_input_chars or 8000
    if len(fusion_content) > max_chars:
        fusion_content = fusion_content[:max_chars] + "\n\n... (内容过长，已截断)"

    # 渲染提示词
    dur_str = f"{int(video_duration // 60)}分{int(video_duration % 60)}秒"
    template = _get_template("knowledge.j2")
    prompt = template.render(
        video_name=video_name,
        duration=dur_str,
        fusion_content=fusion_content,
    )

    logger.info(f"调用 LLM 整理 knowledge.md... ({llm_config.provider}: {llm_config.model})")

    try:
        response = _call_llm(prompt, llm_config)
    except Exception as e:
        logger.error(f"LLM 调用失败: {e}")
        return None

    if not response:
        return None

    # 保存 knowledge.md
    knowledge_path = output_dir / "knowledge.md"
    knowledge_path.write_text(response, encoding="utf-8")
    logger.info(f"knowledge.md 已生成: {knowledge_path}")

    return knowledge_path


def _call_llm(prompt: str, llm_config) -> str | None:
    """调用 LLM API。"""
    provider = llm_config.provider

    if provider == "deepseek":
        return _call_deepseek(prompt, llm_config)
    elif provider == "openai_compatible":
        return _call_openai_compatible(prompt, llm_config)
    else:
        logger.error(f"不支持的 LLM provider: {provider}")
        return None


def _call_deepseek(prompt: str, llm_config) -> str | None:
    """调用 DeepSeek API（OpenAI 兼容格式）。"""
    headers = {
        "Authorization": f"Bearer {llm_config.api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": llm_config.model,
        "messages": [
            {"role": "user", "content": prompt},
        ],
        "temperature": llm_config.temperature,
        "max_tokens": llm_config.max_tokens,
        "stream": False,
    }

    try:
        resp = requests.post(
            llm_config.api_base + "/chat/completions",
            headers=headers,
            json=payload,
            timeout=llm_config.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        logger.info(f"LLM 返回: {len(content)} 字, {data['usage']['total_tokens']} tokens")
        return content
    except requests.exceptions.Timeout:
        logger.error(f"LLM 请求超时 ({llm_config.timeout}s)")
        return None
    except Exception as e:
        logger.error(f"DeepSeek API 错误: {e}")
        return None


def _call_openai_compatible(prompt: str, llm_config) -> str | None:
    """调用 OpenAI 兼容 API（通用）。"""
    return _call_deepseek(prompt, llm_config)  # 相同格式
