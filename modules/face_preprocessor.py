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

_DETECTOR: Any = None
_DETECTOR_ERROR: Optional[str] = None
_DETECTOR_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()


class FacePreprocessingError(Exception):
    """Base exception for image and face validation failures.

    图像处理与人脸校验相关异常的基类。
    """


class InvalidImageError(FacePreprocessingError):
    """Raised when an uploaded file is not a supported image.

    上传文件不是受支持的 JPG/PNG 图像时抛出。
    """


class NoFaceDetectedError(FacePreprocessingError):
    """Raised when MTCNN cannot find any valid face.

    MTCNN 未检测到有效人脸区域时抛出。
    """


class FaceDetectorUnavailableError(FacePreprocessingError):
    """Raised when the MTCNN runtime is missing or cannot start.

    MTCNN 依赖缺失或初始化失败时抛出，接口层可据此返回 503。
    """


class FaceDetectionError(FacePreprocessingError):
    """Raised when the detector runs but fails unexpectedly.

    人脸检测执行过程中出现未知错误时抛出。
    """


def _load_detector() -> Any:
    """Lazily create a process-wide MTCNN detector.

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
        except Exception as exc:  # pragma: no cover - depends on runtime
            _DETECTOR_ERROR = (
                "人脸检测组件未就绪，请安装 requirements.txt 中的 mtcnn "
                "与 TensorFlow 后重启服务"
            )
            raise FaceDetectorUnavailableError(_DETECTOR_ERROR) from exc

        try:
            _DETECTOR = MTCNN()
        except Exception as exc:  # pragma: no cover - depends on runtime
            _DETECTOR_ERROR = f"人脸检测模型初始化失败：{exc}"
            raise FaceDetectorUnavailableError(_DETECTOR_ERROR) from exc

    return _DETECTOR


def _open_rgb_image(file_path: Path) -> tuple[Image.Image, str]:
    """Open an image, correct EXIF orientation and normalize it to RGB.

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
            image = _flatten_to_rgb(corrected)
    except InvalidImageError:
        raise
    except UnidentifiedImageError as exc:
        raise InvalidImageError("无法识别的图片文件，请上传有效的 JPG 或 PNG") from exc
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("图片已损坏或尺寸过大，请更换图片") from exc

    if image.width < 1 or image.height < 1:
        raise InvalidImageError("图片尺寸无效")
    return image, image_format


def _flatten_to_rgb(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white and convert to RGB.

    将透明背景合成为白色，避免 PNG 转 JPEG 后出现黑底。
    """
    if "A" in image.getbands():
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def get_image_info(file_path: str | Path) -> dict[str, Any]:
    """Read original dimensions and format without running face detection.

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
) -> dict[str, Any]:
    """Validate a face with MTCNN and generate a bounded thumbnail.

    使用 MTCNN 进行人脸校验；通过后生成最长边不超过 500px 的缩略图，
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

    thumbnail_path = (
        Path(thumb_path)
        if thumb_path is not None
        else source_path.with_name(f"{source_path.stem}_thumb.jpg")
    )
    processed_width, processed_height = _save_thumbnail(image, thumbnail_path)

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
        "processed_width": processed_width,
        "processed_height": processed_height,
        "face_count": len(valid_faces),
        "face_confidence": round(max(confidences), 4) if confidences else None,
    }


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
