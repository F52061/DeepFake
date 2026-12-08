"""Local deepfake detector backed by the trained ViT model.

本模块把上传阶段保存的 224x224 人脸图送入本地鉴伪模型：
人脸图路径 → PIL 图片 → 归一化张量 → CUDA 推理 → softmax 概率 →
按用户阈值给出“真实 / 疑似伪造”结论。

模型在进程内单例、延迟加载（与 MTCNN 的处理方式一致），
避免每次检测都重复读取数百 MB 权重。
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from .face_preprocessor import InvalidImageError

logger = logging.getLogger(__name__)

_ENGINE: Any = None
_ENGINE_ERROR: str | None = None
_ENGINE_LOCK = threading.Lock()
# PyTorch 前向推理不是线程安全的，多线程 Flask 下串行执行。
_INFERENCE_LOCK = threading.Lock()


class DetectorUnavailableError(Exception):
    """Raised when the model or its runtime cannot be initialised.

    模型依赖缺失、权重损坏或 CUDA 初始化失败时抛出；
    接口层据此返回 503，而不是笼统的 500。
    """


def _load_engine() -> Any:
    """
    延迟加载 PyTorch 与模型权重：导入本模块不会触发 torch 初始化，
    首次检测时才真正占用显存。
    """
    global _ENGINE, _ENGINE_ERROR

    if _ENGINE is not None:
        return _ENGINE
    if _ENGINE_ERROR is not None:
        raise DetectorUnavailableError(_ENGINE_ERROR)

    with _ENGINE_LOCK:
        if _ENGINE is not None:
            return _ENGINE
        if _ENGINE_ERROR is not None:
            raise DetectorUnavailableError(_ENGINE_ERROR)

        try:
            from .model import DeepfakeEngine

            _ENGINE = DeepfakeEngine()
        except Exception as exc:
            logger.exception("Failed to initialise deepfake model")
            _ENGINE_ERROR = f"模型未就绪：{exc}"
            raise DetectorUnavailableError(_ENGINE_ERROR) from exc

    return _ENGINE


def _load_face_image(file_path: Path) -> Image.Image:
    """
    读取上传阶段保存的人脸图，并统一转换为 RGB 三通道。
    """
    try:
        with Image.open(file_path) as source:
            image = source.convert("RGB")
            image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("人脸图像损坏或格式不支持，请重新上传") from exc
    return image


def predict(file_path: str | Path, threshold: float = 0.5) -> dict[str, Any]:
    """Run the real model and return the spoofing probability and verdict.

    输入为上传阶段 MTCNN 裁剪并保存的 224x224 人脸图，
    归一化后搬到推理设备（默认 CUDA）上计算。

    Args:
        file_path: 上传阶段保存的人脸图路径。
        threshold: 置信度阈值，取值范围 0.1 - 0.99。

    Returns:
        包含 probability（伪造概率）、threshold、is_fake、label、
        result_label 等字段的字典。

    Raises:
        FileNotFoundError: 图片不存在。
        InvalidImageError: 图片损坏或格式不受支持。
        ValueError: 阈值不在合法范围内。
        DetectorUnavailableError: 模型未安装、权重缺失或推理环境不可用。
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError("待检测图片不存在")

    try:
        threshold_value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("阈值必须是数字") from exc

    if not 0.1 <= threshold_value <= 0.99:
        raise ValueError("阈值需在 0.1 至 0.99 之间")

    image = _load_face_image(path)
    engine = _load_engine()

    with _INFERENCE_LOCK:
        fake_probability, real_probability = engine.predict_proba(image)

    isFake = fake_probability >= threshold_value
    logger.debug(
        "model inference: fake=%.4f real=%.4f threshold=%.2f",
        fake_probability,
        real_probability,
        threshold_value,
    )

    return {
        "probability": fake_probability,
        "threshold": threshold_value,
        "is_fake": isFake,
        "label": "疑似伪造" if isFake else "真实",
        "result_label": "疑似伪造" if isFake else "真实",
    }
