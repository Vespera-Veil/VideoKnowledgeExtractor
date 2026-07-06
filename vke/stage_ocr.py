"""Stage 4: OCR 文字识别（RapidOCR - ONNX Runtime，无需 paddlepaddle）。"""

import json
from pathlib import Path
from loguru import logger

from vke.config import Config
from vke.models import OCRResult, OCRBox, KeyframeSet

# 全局 OCR 实例
_ocr_instance = None


def _get_ocr():
    """获取或初始化 RapidOCR 实例（单例）。"""
    global _ocr_instance
    if _ocr_instance is not None:
        return _ocr_instance

    try:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_instance = RapidOCR()
        logger.info("RapidOCR (ONNX Runtime) 模型加载完成")
    except ImportError:
        logger.error("RapidOCR 未安装，请运行: pip install rapidocr-onnxruntime")
        raise
    except Exception as e:
        logger.error(f"RapidOCR 初始化失败: {e}")
        raise

    return _ocr_instance


def run_ocr(keyframe_set: KeyframeSet, output_dir: Path, config: Config) -> list[OCRResult]:
    """对关键帧集合逐一进行 OCR 识别。

    Args:
        keyframe_set: 去重后的关键帧集合
        output_dir: 输出目录
        config: 配置

    Returns:
        OCRResult 列表
    """
    json_path = output_dir / "ocr_results.json"

    # 检查缓存
    if json_path.exists():
        logger.info(f"OCR 结果缓存已存在: {json_path}")
        try:
            return _load_ocr_results(json_path, output_dir)
        except Exception:
            logger.warning("缓存读取失败，重新执行 OCR")

    if len(keyframe_set) == 0:
        logger.warning("没有关键帧需要 OCR")
        return []

    paddle_config = config.ocr.paddle
    min_conf = getattr(paddle_config, 'min_confidence', 0.5)

    logger.info(f"开始 OCR 识别: {len(keyframe_set)} 张关键帧")

    try:
        ocr = _get_ocr()
    except Exception:
        return []

    results = []
    total_frames = len(keyframe_set.frames)

    for i, (frame_path, ts) in enumerate(zip(keyframe_set.frames, keyframe_set.timestamps)):
        try:
            raw, elapse = ocr(str(frame_path))

            boxes = []
            if raw:
                for item in raw:
                    bbox_points = item[0]   # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
                    text = item[1]           # 识别文本
                    conf_str = item[2]       # 置信度（可能是字符串或浮点数）

                    conf = float(conf_str) if isinstance(conf_str, str) else conf_str

                    if conf < min_conf:
                        continue

                    x1 = int(min(p[0] for p in bbox_points))
                    y1 = int(min(p[1] for p in bbox_points))
                    x2 = int(max(p[0] for p in bbox_points))
                    y2 = int(max(p[1] for p in bbox_points))

                    boxes.append(OCRBox(text=text, bbox=(x1, y1, x2, y2), confidence=conf))

            result = OCRResult(frame_path=frame_path, timestamp_sec=ts, boxes=boxes)
            results.append(result)

            if boxes:
                texts = ", ".join(b.text[:30] for b in boxes[:3])
                logger.debug(f"  {frame_path.name}: {len(boxes)} 区域 [{texts}...]")

        except Exception as e:
            logger.warning(f"OCR 失败 {frame_path.name}: {e}")
            results.append(OCRResult(frame_path=frame_path, timestamp_sec=ts, boxes=[]))

        if (i + 1) % 10 == 0:
            logger.info(f"OCR 进度: {i+1}/{total_frames}")

    text_frames = sum(1 for r in results if r.has_text)
    total_boxes = sum(len(r.boxes) for r in results)
    logger.info(f"OCR 完成: {text_frames}/{total_frames} 帧含文字, 共 {total_boxes} 个文本区域")

    # 保存结果
    _save_ocr_results(results, json_path)

    return results


def _save_ocr_results(results: list[OCRResult], json_path: Path):
    """保存 OCR 结果为 JSON。"""
    data = []
    for r in results:
        data.append({
            "frame": str(r.frame_path.name),
            "timestamp_sec": r.timestamp_sec,
            "has_text": r.has_text,
            "combined_text": r.combined_text,
            "boxes": [
                {
                    "text": b.text,
                    "bbox": list(b.bbox),
                    "confidence": b.confidence,
                }
                for b in r.boxes
            ],
        })

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.debug(f"OCR 结果已保存: {json_path}")


def _load_ocr_results(json_path: Path, output_dir: Path) -> list[OCRResult]:
    """从 JSON 加载 OCR 结果。"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    keyframe_dir = output_dir / "keyframes"
    results = []
    for item in data:
        frame_path = keyframe_dir / item["frame"]
        boxes = [
            OCRBox(
                text=b["text"],
                bbox=tuple(b["bbox"]),
                confidence=b["confidence"],
            )
            for b in item.get("boxes", [])
        ]
        results.append(OCRResult(
            frame_path=frame_path,
            timestamp_sec=item["timestamp_sec"],
            boxes=boxes,
        ))

    return results
