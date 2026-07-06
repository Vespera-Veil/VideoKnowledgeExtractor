"""CLI 入口 — Video Knowledge Extractor。

用法:
    # 处理单个视频
    python -m vke.main --video input/demo.mp4

    # 指定配置文件
    python -m vke.main --video input/demo.mp4 --config config.yaml

    # 批量处理目录
    python -m vke.main --input input/
"""

import argparse
import sys
from pathlib import Path

from loguru import logger

from vke.config import Config
from vke.pipeline import process_video, process_directory


def setup_logging(level: str = "INFO"):
    """配置日志。"""
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level=level,
        colorize=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Video Knowledge Extractor - 从视频中提取结构化 AI 项目知识",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m vke.main --video input/demo.mp4
  python -m vke.main --input input/
  python -m vke.main --video demo.mp4 --config my_config.yaml
        """,
    )

    # 输入
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--video", type=str, help="单个视频文件路径")
    input_group.add_argument("--input", type=str, help="视频目录（批量处理）")

    # 配置
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径 (默认: config.yaml)")
    parser.add_argument("--output", type=str, default=None, help="输出目录 (覆盖配置文件中的设置)")
    parser.add_argument("--log-level", type=str, default=None, help="日志级别 (覆盖配置文件中的设置)")

    args = parser.parse_args()

    # 加载配置
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"错误: 配置文件不存在: {config_path}")
        print("请确保 config.yaml 在当前目录，或用 --config 指定路径")
        sys.exit(1)

    try:
        config = Config.from_yaml(config_path)
    except Exception as e:
        print(f"错误: 配置文件解析失败: {e}")
        sys.exit(1)

    # 命令行覆盖
    if args.output:
        config.paths.output_dir = args.output
    log_level = args.log_level or config.general.log_level
    setup_logging(log_level)

    base_dir = config_path.parent.resolve()

    # 处理视频
    if args.video:
        video_path = Path(args.video)
        if not video_path.is_absolute():
            video_path = Path.cwd() / video_path

        result = process_video(video_path, config, base_dir)

        if result.fusion_md_path:
            print(f"\n[OK] fusion.md 已生成: {result.fusion_md_path}")
            print(f"   请用 Claude Code 读取该文件，提取结构化知识。")
        else:
            print(f"\n[FAIL] 处理失败，请查看日志。")
            sys.exit(1)

    elif args.input:
        input_dir = Path(args.input)
        if not input_dir.is_absolute():
            input_dir = Path.cwd() / input_dir

        results = process_directory(input_dir, config, base_dir)
        success = sum(1 for r in results if r.success)
        print(f"\n批量处理完成: {success}/{len(results)} 成功")

        for r in results:
            status = "✓" if r.success else "✗"
            fusion = r.fusion_md_path or "无"
            print(f"  {status} {r.video_name} → {fusion}")

        if success == 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
