"""Face validation and image preprocessing services.

本模块封装 MTCNN 人脸检测、图像方向校正、尺寸读取与缩略图生成。
路由层只关心“是否通过人脸阀门”，不需要了解模型加载细节。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# 限制解压后的像素规模，避免超大图片造成内存耗尽。
Image.MAX_IMAGE_PIXELS = 40_000_000

MAX_THUMBNAIL_SIDE = 500
MAX_DETECTION_SIDE = 1200
THUMBNAIL_QUALITY = 90
ALLOWED_FORMATS = {"JPEG", "PNG"}
# 模型输入的人脸图尺寸，与训练数据（FF++ 224x224 人脸图）保持一致。
FACE_CROP_SIZE = 224
# 人脸框外扩比例，保留额头、下巴等完整人脸轮廓。
FACE_CROP_MARGIN = 0.2
FACE_CROP_QUALITY = 95

_DETECTOR: Any = None
_DETECTOR_ERROR: Optional[str] = None
_DETECTOR_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()


class FacePreprocessingError(Exception):
    """
    图像处理与人脸校验相关异常的基类。
    """


class InvalidImageError(FacePreprocessingError):
    """
    上传文件不是受支持的 JPG/PNG 图像时抛出。
    """


class NoFaceDetectedError(FacePreprocessingError):
    """
    MTCNN 未检测到有效人脸区域时抛出。
    """


class FaceDetectorUnavailableError(FacePreprocessingError):
    """
    MTCNN 依赖缺失或初始化失败时抛出，接口层可据此返回 503。
    """


class FaceDetectionError(FacePreprocessingError):
    """
    人脸检测执行过程中出现未知错误时抛出。
    """


def _load_detector() -> Any:
    """
    延迟加载 MTCNN，避免 Web 服务启动时立即占用大量 TensorFlow 资源。
    """
    global _DETECTOR, _DETECTOR_ERROR

    if _DETECTOR is not None:
        return _DETECTOR
    if _DETECTOR_ERROR is not None:
        raise FaceDetectorUnavailableError(_DETECTOR_ERROR)

    with _DETECTOR_LOCK:
        if _DETECTOR is not None:
            return _DETECTOR
        if _DETECTOR_ERROR is not None:
            raise FaceDetectorUnavailableError(_DETECTOR_ERROR)

        try:
            from mtcnn import MTCNN
        except Exception as exc:
            _DETECTOR_ERROR = (
                "人脸检测组件未就绪，请安装 requirements.txt 中的 mtcnn "
                "与 TensorFlow 后重启服务"
            )
            raise FaceDetectorUnavailableError(_DETECTOR_ERROR) from exc

        try:
            _DETECTOR = MTCNN()
        except Exception as exc:
            _DETECTOR_ERROR = f"人脸检测模型初始化失败：{exc}"
            raise FaceDetectorUnavailableError(_DETECTOR_ERROR) from exc

    return _DETECTOR


def _open_rgb_image(file_path: Path) -> tuple[Image.Image, str]:
    """
    打开图片、按 EXIF 方向校正，并统一转换为 RGB。
    """
    if not file_path.is_file():
        raise InvalidImageError("图片文件不存在")

    try:
        with Image.open(file_path) as source:
            source.load()
            image_format = (source.format or "").upper()
            if image_format not in ALLOWED_FORMATS:
                raise InvalidImageError("仅支持 JPG、JPEG、PNG 格式")
            corrected = ImageOps.exif_transpose(source)
            image = corrected.convert("RGB")
    except InvalidImageError:
        raise
    except UnidentifiedImageError as exc:
        raise InvalidImageError("无法识别的图片文件，请上传有效的 JPG 或 PNG") from exc
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("图片已损坏或尺寸过大，请更换图片") from exc

    if image.width < 1 or image.height < 1:
        raise InvalidImageError("图片尺寸无效")
    return image, image_format


def get_image_info(file_path: str | Path) -> dict[str, Any]:
    """
    读取原图尺寸与格式；此函数不会触发 MTCNN 推理。
    """
    image, image_format = _open_rgb_image(Path(file_path))
    return {
        "original_width": image.width,
        "original_height": image.height,
        "format": image_format,
    }


def check_and_process_image(
    file_path: str | Path,
    thumb_path: str | Path | None = None,
    face_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    使用 MTCNN 进行人脸校验；通过后保存 224x224 人脸图和最长边 500px 缩略图，
    并返回原图尺寸、格式、人脸数量等信息。

    Raises:
        InvalidImageError: 文件损坏、格式不支持或尺寸异常。
        NoFaceDetectedError: MTCNN 未检测到有效人脸。
        FaceDetectorUnavailableError: MTCNN 或 TensorFlow 未正确安装。
        FaceDetectionError: 模型执行失败。
    """
    source_path = Path(file_path)
    image, image_format = _open_rgb_image(source_path)

    detector = _load_detector()
    detection_image = image
    if max(image.size) > MAX_DETECTION_SIDE:
        # 仅缩小用于检测的副本，原图尺寸信息仍保持不变。
        detection_image = image.copy()
        detection_image.thumbnail(
            (MAX_DETECTION_SIDE, MAX_DETECTION_SIDE),
            Image.Resampling.LANCZOS,
        )

    pixels = np.asarray(detection_image, dtype=np.uint8)
    try:
        with _INFERENCE_LOCK:
            faces = detector.detect_faces(pixels)
    except FaceDetectorUnavailableError:
        raise
    except Exception as exc:  # pragma: no cover - depends on model runtime
        raise FaceDetectionError(f"人脸检测执行失败：{exc}") from exc

    valid_faces = [
        face for face in (faces or []) if isinstance(face, dict) and face.get("box")
    ]
    if not valid_faces:
        raise NoFaceDetectedError("未检测到有效人脸区域，请重新上传")

    # 选取面积最大的人脸；检测副本可能被缩小过，需要把坐标换算回原图。
    face_box = max(
        valid_faces, key=lambda face: face["box"][2] * face["box"][3]
    )["box"]
    scale_x = image.width / detection_image.width
    scale_y = image.height / detection_image.height
    face_box = [
        face_box[0] * scale_x,
        face_box[1] * scale_y,
        face_box[2] * scale_x,
        face_box[3] * scale_y,
    ]

    thumbnail_path = (
        Path(thumb_path)
        if thumb_path is not None
        else source_path.with_name(f"{source_path.stem}_thumb.jpg")
    )
    processed_width, processed_height = _save_thumbnail(image, thumbnail_path)

    crop_path = (
        Path(face_path)
        if face_path is not None
        else source_path.with_name(f"{source_path.stem}_face.jpg")
    )
    _save_face_crop(image, face_box, crop_path)

    confidences = [
        float(face.get("confidence", 0.0))
        for face in valid_faces
        if isinstance(face.get("confidence"), (int, float))
    ]
    return {
        "original_width": image.width,
        "original_height": image.height,
        "format": image_format,
        "thumb_path": str(thumbnail_path),
        "face_path": str(crop_path),
        "processed_width": processed_width,
        "processed_height": processed_height,
        "face_count": len(valid_faces),
        "face_confidence": round(max(confidences), 4) if confidences else None,
    }


def _crop_face(image: Image.Image, face_box: list[float]) -> Image.Image:
    """
    以人脸框中心裁出正方形区域，外扩边距后缩放到 224x224。
    """
    x, y, width, height = face_box
    side = max(width, height) * (1 + 2 * FACE_CROP_MARGIN)
    center_x = x + width / 2
    center_y = y + height / 2

    left = max(0, int(center_x - side / 2))
    top = max(0, int(center_y - side / 2))
    right = min(image.width, int(center_x + side / 2))
    bottom = min(image.height, int(center_y + side / 2))
    if right <= left or bottom <= top:
        raise FaceDetectionError("人脸区域无效，请重新上传")

    face = image.crop((left, top, right, bottom))
    return face.resize((FACE_CROP_SIZE, FACE_CROP_SIZE), Image.Resampling.BILINEAR)


def _save_face_crop(image: Image.Image, face_box: list[float], face_path: Path) -> None:
    """
    保存模型输入用的人脸图（224x224 JPEG）。
    """
    face_path = Path(face_path)
    face_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _crop_face(image, face_box).save(
            face_path,
            format="JPEG",
            quality=FACE_CROP_QUALITY,
            optimize=True,
        )
    except OSError as exc:
        raise FacePreprocessingError("人脸图像保存失败，请稍后重试") from exc


def _save_thumbnail(image: Image.Image, thumb_path: Path) -> tuple[int, int]:
    """Resize and save a JPEG thumbnail, returning its final size.

    按最长边限制缩放并保存 JPEG 缩略图，返回最终宽高。
    """
    thumb_path = Path(thumb_path)
    thumb_path.parent.mkdir(parents=True, exist_ok=True)

    processed = image.copy()
    if max(processed.size) > MAX_THUMBNAIL_SIDE:
        processed.thumbnail(
            (MAX_THUMBNAIL_SIDE, MAX_THUMBNAIL_SIDE),
            Image.Resampling.LANCZOS,
        )

    try:
        processed.save(
            thumb_path,
            format="JPEG",
            quality=THUMBNAIL_QUALITY,
            optimize=True,
            progressive=True,
        )
    except OSError as exc:
        raise FacePreprocessingError("缩略图生成失败，请稍后重试") from exc

    return processed.width, processed.height
