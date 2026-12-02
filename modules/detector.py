"""Mock deepfake detector used by the prototype.

本模块模拟外部鉴伪模型的黑盒接口：输入图片路径与阈值，
输出伪造概率、是否伪造及展示标签。真实项目中可在此替换为模型推理代码。
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any


def predict(file_path: str | Path, threshold: float = 0.5) -> dict[str, Any]:
    """Return a simulated spoofing probability and verdict.

    使用均匀随机数模拟模型输出的伪造概率，并依据阈值给出判定结果。

    Args:
        file_path: 已通过人脸校验的图片路径。
        threshold: 置信度阈值，取值范围 0.1 - 0.99。

    Returns:
        包含 probability、threshold、is_fake、label 等字段的字典。

    Raises:
        FileNotFoundError: 图片不存在。
        ValueError: 阈值不在合法范围内。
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

    # 模拟模型原始输出；保留四位小数便于前端稳定展示。
    probability = round(random.uniform(0.0, 1.0), 4)
    is_fake = probability >= threshold_value

    return {
        "probability": probability,
        "threshold": threshold_value,
        "is_fake": is_fake,
        "label": "疑似伪造" if is_fake else "真实",
        "result_label": "伪造" if is_fake else "真实",
    }
