"""Local deepfake detection engine (ViT-B/16 + adaptive attention).

本模块封装真实的本地鉴伪模型：复用训练工程中的网络定义
（vit_adaptive_mattn_aps.py），加载 train_Ama_aps.py 产出的权重，
把上传阶段保存的人脸图转换为模型输入张量并执行前向推理。

注意两点与训练脚本保持一致：
1. 预处理：RGB → 直接缩放到 224x224（不保持宽高比）→ 按 mean=std=0.5 归一化；
2. 标签约定：训练集 txt 中 0 = 伪造，1 = 真实，因此 softmax 第 0 维是伪造概率。
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)

INPUT_SIZE = 224
# data_2023/*.txt 的标签约定：manipulated_sequences -> 0，original_sequences -> 1。
FAKE_INDEX = 0
REAL_INDEX = 1

# 训练工程根目录（包含 vit_adaptive_mattn_aps.py 与 results/）。
# 默认取 DeepFake/modules/model.py 的上两级目录，可用环境变量覆盖。
_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(
    os.environ.get("FAS_MODEL_HOME", str(_DEFAULT_PROJECT_ROOT))
).resolve()
DEFAULT_WEIGHTS = PROJECT_ROOT / "results" / "Ama1_aps1_3" / "net_050.pth"

# 只导入网络结构模块；不导入 train_Ama_aps.py，避免其模块级 argparse 副作用。
# 追加到 sys.path 末尾，避免训练工程中的 dataset.py / test.py 等遮蔽标准库或已装包。
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from vit_adaptive_mattn_aps import VisionTransformer  # noqa: E402


class MainModel(torch.nn.Module):
    """Inference wrapper, identical to the one used in train_Ama_aps.py.

    与训练脚本一致的外层封装：内部模型保存为 ``model``，
    因此权重文件的键名形如 ``model.blocks.0.attn.qkv.weight``。

    这里直接构造 ``VisionTransformer``（参数与 vit_base_patch16_224 工厂完全一致），
    而不调用训练文件中的工厂函数：timm 0.9 的 ``resolve_pretrained_cfg`` 返回
    ``PretrainedCfg`` 对象，训练文件的 ``pretrained_cfg['url']`` 写法在 0.9.2 下会报错。
    推理只加载本地权重，不需要工厂里的预训练下载逻辑。
    """

    def __init__(self):
        super().__init__()
        self.model = VisionTransformer(
            img_size=INPUT_SIZE,
            patch_size=16,
            in_chans=3,
            num_classes=2,
            embed_dim=768,
            depth=12,
            num_heads=12,
        )

    def forward(self, x, return_attn=False, aps=None, only_feat=False):
        if only_feat:
            _, _, x = self.model.forward(x, return_attn=True, aps=aps)
            return x
        return self.model.forward(x, return_attn, aps)


def resolve_device(preferred: str | torch.device | None = None) -> torch.device:
    """Pick the inference device: explicit argument > FAS_DEVICE > cuda:0 > cpu.

    优先使用 CUDA；环境变量 ``FAS_DEVICE``（如 ``cuda:1``、``cpu``）可覆盖。
    """
    requested = preferred if preferred is not None else os.environ.get("FAS_DEVICE", "")
    requested = str(requested).strip()
    if requested:
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"已指定 {requested}，但当前环境无法使用 CUDA")
        return device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def resolve_weights_path(weights_path: str | Path | None = None) -> Path:
    """Resolve the checkpoint path from argument > FAS_MODEL_WEIGHTS > default.

    权重优先级：显式参数 > 环境变量 ``FAS_MODEL_WEIGHTS`` > 默认训练产物。
    相对路径按训练工程根目录（``FAS_MODEL_HOME``）解析。
    """
    if weights_path is not None:
        path = Path(weights_path)
    else:
        configured = os.environ.get("FAS_MODEL_WEIGHTS", "").strip()
        path = Path(configured) if configured else DEFAULT_WEIGHTS
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert a PIL image into the normalized (1, 3, 224, 224) input tensor.

    与 dataset.py 的测试管线对齐：RGB → 缩放到 224x224 → 像素映射到 [-1, 1]。
    人脸图在上传阶段已裁剪为 224x224，这里统一缩放以保证输入尺寸一致。
    """
    resized = image.convert("RGB").resize(
        (INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR
    )
    array = np.asarray(resized, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor


class DeepfakeEngine:
    """Load the checkpoint once and run batched-free inference on one image."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        device: str | torch.device | None = None,
    ):
        self.weights_path = resolve_weights_path(weights_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"模型权重文件不存在：{self.weights_path}")

        self.device = resolve_device(device)
        self.model = MainModel()

        # 先加载到 CPU，再整体搬到目标设备，避免 CUDA 与磁盘 IO 交错。
        state_dict = torch.load(self.weights_path, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        self.model.load_state_dict(state_dict)

        self.model.to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        logger.info(
            "Deepfake model loaded: %s on %s", self.weights_path, self.device
        )

    def predict_proba(self, image: Image.Image) -> tuple[float, float]:
        """Run one forward pass and return ``(fake_probability, real_probability)``.

        模型输出 logits，经 softmax 转为两类概率；第 0 类为伪造，第 1 类为真实。
        """
        tensor = image_to_tensor(image).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = F.softmax(logits.float(), dim=1)[0]
        return (
            float(probabilities[FAKE_INDEX].item()),
            float(probabilities[REAL_INDEX].item()),
        )
