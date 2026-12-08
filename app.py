"""Flask entry point for the face anti-spoofing visualization system.

应用入口：页面路由、登录认证、上传校验、鉴伪检测、历史查询与 PDF 导出。
业务逻辑尽量下沉到 modules 目录，保持路由层轻薄、职责单一。
"""

from __future__ import annotations

import math
import os
import re
import secrets
import uuid
from datetime import timedelta
from functools import wraps
from pathlib import Path
from typing import Any, Callable

from flask import (
    Blueprint,
    Flask,
    current_app,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from modules import db_manager
from modules.detector import DetectorUnavailableError, predict
from modules.face_preprocessor import (
    FaceDetectionError,
    FaceDetectorUnavailableError,
    FacePreprocessingError,
    InvalidImageError,
    NoFaceDetectedError,
    check_and_process_image,
    get_image_info,
)
from modules.pdf_generator import generate_report

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DEFAULT_UPLOAD_DIR = STATIC_DIR / "uploads"
DEFAULT_DATABASE_PATH = BASE_DIR / "database" / "system.db"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGE_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

page_bp = Blueprint("pages", __name__)
api_bp = Blueprint("api", __name__, url_prefix="/api")


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Application factory with sensible local-development defaults.

    创建 Flask 应用；测试时可通过 test_config 覆盖数据库、上传目录等配置。
    """
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.config.from_mapping(
        SECRET_KEY=os.environ.get(
            "FAS_SECRET_KEY",
            "fas-dev-secret-change-before-production-2026",
        ),
        DATABASE_PATH=os.environ.get("FAS_DB_PATH", str(DEFAULT_DATABASE_PATH)),
        UPLOAD_FOLDER=os.environ.get("FAS_UPLOAD_DIR", str(DEFAULT_UPLOAD_DIR)),
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
        PERMANENT_SESSION_LIFETIME=timedelta(days=7),
        SESSION_COOKIE_NAME="fas_session",
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("FAS_COOKIE_SECURE") == "1",
    )
    if test_config:
        app.config.update(test_config)

    app.json.ensure_ascii = False
    app.json.sort_keys = False

    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["DATABASE_PATH"]).parent.mkdir(parents=True, exist_ok=True)
    db_manager.set_database_path(app.config["DATABASE_PATH"])
    db_manager.init_db()

    # 演示账号：首次启动自动创建，已存在时不会覆盖密码。
    db_manager.ensure_default_user(
        "admin",
        generate_password_hash("123"),
    )

    app.register_blueprint(page_bp)
    app.register_blueprint(api_bp)

    @app.after_request
    def _set_security_headers(response):
        """Add conservative security and cache headers.

        添加基础安全响应头，并禁止缓存登录后的 HTML 页面与 API 数据。
        """
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        if request.path.startswith("/api/") or response.mimetype == "text/html":
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(413)
    def _too_large(_error):
        """Return a JSON error for oversized uploads.

        上传文件超过限制时返回统一 JSON 错误。
        """
        return _error_response("上传文件过大，最大支持 10 MB", 413)

    @app.errorhandler(404)
    def _not_found(error):
        """Return JSON for unknown API routes.

        未知 API 路由统一返回 JSON；页面路由保持默认 404。
        """
        if request.path.startswith("/api/"):
            return _error_response("接口不存在", 404)
        return error

    @app.errorhandler(405)
    def _method_not_allowed(error):
        """Return JSON when an API is called with the wrong method.

        API 请求方法不允许时返回统一 JSON 错误。
        """
        if request.path.startswith("/api/"):
            return _error_response("请求方法不允许", 405)
        return error

    @app.errorhandler(500)
    def _internal_error(error):
        """Return JSON for unexpected API failures.

        未捕获的 API 异常统一返回 JSON，避免前端解析 HTML 错误页。
        """
        if request.path.startswith("/api/"):
            return _error_response("服务器内部错误，请稍后重试", 500)
        return error

    return app


# ---------------------------------------------------------------------------
# Authentication helpers / 认证辅助函数
# ---------------------------------------------------------------------------


def _is_authenticated() -> bool:
    """Check whether the current session has a valid user id.

    判断当前会话是否包含有效用户标识。
    """
    try:
        return int(session.get("user_id", 0)) > 0
    except (TypeError, ValueError):
        return False


def _current_user_id() -> int:
    """Read the authenticated user id from the session.

    从会话中读取当前用户编号。
    """
    return int(session.get("user_id", 0))


def api_login_required(view: Callable[..., Any]) -> Callable[..., Any]:
    """Protect JSON APIs and return 401 instead of redirecting.

    API 登录校验：未登录时返回 401 JSON，便于前端统一处理。
    """

    @wraps(view)
    def wrapped(*args, **kwargs):
        if not _is_authenticated():
            return _error_response("登录状态已失效，请重新登录", 401)
        return view(*args, **kwargs)

    return wrapped


def page_login_required(view: Callable[..., Any]) -> Callable[..., Any]:
    """Protect HTML pages by redirecting anonymous users to login.

    页面登录校验：未登录时跳转到登录页。
    """

    @wraps(view)
    def wrapped(*args, **kwargs):
        if not _is_authenticated():
            return redirect(url_for("pages.login_page"))
        return view(*args, **kwargs)

    return wrapped


def _success_response(data: Any, msg: str = "success"):
    """Build the unified success JSON envelope.

    构造统一的成功响应结构。
    """
    return jsonify({"code": 200, "msg": msg, "data": data})


def _error_response(msg: str, code: int = 400, data: Any = None):
    """Build the unified error JSON envelope with matching HTTP status.

    构造统一的错误响应结构，并同步 HTTP 状态码。
    """
    payload: dict[str, Any] = {"code": code, "msg": msg}
    if data is not None:
        payload["data"] = data
    return jsonify(payload), code


def _json_payload() -> dict[str, Any]:
    """Read a JSON or form payload as a dictionary.

    同时兼容 JSON 与表单请求体。
    """
    if request.is_json:
        payload = request.get_json(silent=True)
        return payload if isinstance(payload, dict) else {}
    return request.form.to_dict()


# ---------------------------------------------------------------------------
# Page routes / 页面路由
# ---------------------------------------------------------------------------


@page_bp.get("/")
def root():
    """Send visitors to the workbench or login page.

    根路径根据登录状态跳转。
    """
    if _is_authenticated():
        return redirect(url_for("pages.index_page"))
    return redirect(url_for("pages.login_page"))


@page_bp.get("/login")
def login_page():
    """Render the login screen.

    渲染登录页；已登录用户直接进入工作台。
    """
    if _is_authenticated():
        return redirect(url_for("pages.index_page"))
    return render_template("login.html")


@page_bp.get("/index")
@page_login_required
def index_page():
    """Render the upload and detection workbench.

    渲染上传与鉴伪工作台。
    """
    return render_template("index.html")


@page_bp.get("/history")
@page_login_required
def history_page():
    """Render the detection history page.

    渲染历史检测记录页。
    """
    return render_template("history.html")


# ---------------------------------------------------------------------------
# Authentication API / 认证接口
# ---------------------------------------------------------------------------


@api_bp.post("/login")
def login():
    """Authenticate a user and create a server-side session.

    校验用户名密码并建立 Flask session；同时返回契约中的 token 字段。
    """
    payload = _json_payload()
    username = str(payload.get("username", "")).strip()
    password = str(payload.get("password", ""))

    if not username or not password:
        return _error_response("请输入用户名和密码", 400)
    if len(username) > 64 or len(password) > 128:
        return _error_response("用户名或密码格式不正确", 400)

    user = db_manager.get_user_by_username(username)
    if not user or not check_password_hash(user["password_hash"], password):
        return _error_response("用户名或密码错误", 401)

    session.clear()
    session.permanent = True
    session["user_id"] = int(user["id"])
    session["username"] = user["username"]
    session["token"] = f"session_{secrets.token_urlsafe(24)}"

    return _success_response(
        {"token": session["token"], "username": user["username"]},
        "登录成功",
    )


@api_bp.post("/logout")
def logout():
    """Clear the current session.

    退出登录并清空会话。
    """
    session.clear()
    return _success_response(None, "已退出登录")


# ---------------------------------------------------------------------------
# Upload and face gate / 上传与人脸阀门
# ---------------------------------------------------------------------------


@api_bp.post("/upload")
@api_login_required
def upload_image():
    """Accept an image, run the MTCNN face gate and save the face crop.

    保存原图、执行 MTCNN 人脸校验，并生成 224x224 人脸图与最长边 500px 缩略图。
    """
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return _error_response("请选择要上传的图片", 400)

    suffix = Path(upload.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return _error_response("仅支持 JPG、JPEG、PNG 格式的图片", 400)

    img_id = uuid.uuid4().hex
    upload_dir = _upload_dir()
    source_path = upload_dir / f"{img_id}_source"
    original_path = upload_dir / f"{img_id}_original"
    thumb_path = upload_dir / f"thumb_{img_id}.jpg"
    face_path = upload_dir / f"{img_id}_face.jpg"
    cleanup_paths = [source_path, original_path, thumb_path, face_path]
    saved = False

    try:
        upload.save(source_path)
        if source_path.stat().st_size == 0:
            raise InvalidImageError("上传文件为空，请重新选择")

        # 先读取真实格式，再以正确后缀保存原图，避免“扩展名伪装”。
        info = get_image_info(source_path)
        actual_suffix = ".jpg" if info["format"] == "JPEG" else ".png"
        original_path = upload_dir / f"{img_id}_original{actual_suffix}"
        cleanup_paths.append(original_path)
        source_path.replace(original_path)

        processed = check_and_process_image(original_path, thumb_path, face_path)
        saved = True
    except NoFaceDetectedError as exc:
        return _error_response(str(exc), 400)
    except FaceDetectorUnavailableError as exc:
        current_app.logger.error("MTCNN unavailable: %s", exc)
        return _error_response(str(exc), 503)
    except InvalidImageError as exc:
        return _error_response(str(exc), 400)
    except FaceDetectionError as exc:
        current_app.logger.exception("Face detection failed")
        return _error_response(str(exc), 500)
    except FacePreprocessingError as exc:
        current_app.logger.exception("Image preprocessing failed")
        return _error_response(str(exc), 400)
    except OSError:
        current_app.logger.exception("Failed to store uploaded image")
        return _error_response("图片保存失败，请稍后重试", 500)
    finally:
        if not saved:
            _cleanup_files(cleanup_paths)

    return _success_response(
        {
            "img_id": img_id,
            "thumb_url": _static_url_for(thumb_path),
            "original_width": processed["original_width"],
            "original_height": processed["original_height"],
            "format": processed["format"],
            "thumb_width": processed["processed_width"],
            "thumb_height": processed["processed_height"],
            "face_count": processed["face_count"],
        },
        "图片上传成功，人脸校验通过",
    )


# ---------------------------------------------------------------------------
# Detection API / 鉴伪检测接口
# ---------------------------------------------------------------------------


@api_bp.post("/detect")
@api_login_required
def detect_image():
    """Run the local model and persist a detection record.

    调用本地鉴伪模型，按阈值生成结论，并写入 SQLite。
    """
    payload = _json_payload()
    img_id = str(payload.get("img_id", "")).strip()
    if not IMAGE_ID_PATTERN.fullmatch(img_id):
        return _error_response("图片标识无效，请重新上传", 400)

    try:
        threshold = float(payload.get("threshold", 0.5))
    except (TypeError, ValueError):
        return _error_response("置信度阈值必须是数字", 400)
    if not 0.1 <= threshold <= 0.99:
        return _error_response("置信度阈值需在 0.1 至 0.99 之间", 400)

    original_path = _find_original_image(img_id)
    thumb_path = _upload_dir() / f"thumb_{img_id}.jpg"
    face_path = _upload_dir() / f"{img_id}_face.jpg"
    if original_path is None:
        return _error_response("图片不存在或已失效，请重新上传", 404)
    if not thumb_path.is_file():
        return _error_response("图片预览已失效，请重新上传", 404)
    if not face_path.is_file():
        return _error_response("人脸图像已失效，请重新上传", 404)

    try:
        info = get_image_info(original_path)
        result = predict(face_path, threshold)
    except InvalidImageError as exc:
        return _error_response(str(exc), 400)
    except FileNotFoundError:
        return _error_response("图片不存在或已失效，请重新上传", 404)
    except ValueError as exc:
        return _error_response(str(exc), 400)
    except DetectorUnavailableError as exc:
        current_app.logger.error("Deepfake model unavailable: %s", exc)
        return _error_response(str(exc), 503)

    record = db_manager.add_detection_record(
        user_id=_current_user_id(),
        image_path=_storage_path(original_path),
        thumb_path=_storage_path(thumb_path),
        width=info["original_width"],
        height=info["original_height"],
        image_format=info["format"],
        probability=result["probability"],
        threshold=result["threshold"],
        result_label=result["result_label"],
    )

    return _success_response(
        {
            "record_id": str(record["record_id"]),
            "label": result["label"],
            "is_fake": result["is_fake"],
            "probability": result["probability"],
            "threshold_used": result["threshold"],
            "detect_time": record["created_at"],
            "img_info": {
                "img_id": img_id,
                "thumb_url": _static_url_for(thumb_path),
                "original_width": info["original_width"],
                "original_height": info["original_height"],
                "format": info["format"],
            },
        },
        "检测完成",
    )


# ---------------------------------------------------------------------------
# History and report APIs / 历史与报告接口
# ---------------------------------------------------------------------------


@api_bp.get("/history")
@api_login_required
def history_records():
    """Return the current user's records in reverse chronological order.

    分页查询当前用户的历史记录，按检测时间倒序返回。
    """
    page = _bounded_int(request.args.get("page"), default=1, minimum=1)
    size = _bounded_int(request.args.get("size"), default=10, minimum=1, maximum=50)

    total, rows = db_manager.list_detection_records(
        user_id=_current_user_id(),
        page=page,
        size=size,
    )

    records = []
    for row in rows:
        thumb_path = _resolve_storage_path(row["thumb_path"])
        records.append(
            {
                "record_id": str(row["id"]),
                "thumb_url": _static_url_for(thumb_path),
                "label": "疑似伪造" if row["result_label"] == "伪造" else "真实",
                "result_label": row["result_label"],
                "is_fake": row["result_label"] == "伪造",
                "probability": round(float(row["probability"]), 4),
                "threshold": round(float(row["threshold"]), 2),
                "width": int(row["width"]),
                "height": int(row["height"]),
                "format": row["format"],
                "time": row["created_at"],
                "export_url": url_for("api.export_report", record_id=row["id"]),
            }
        )

    return _success_response(
        {
            "total": total,
            "page": page,
            "size": size,
            "pages": math.ceil(total / size) if total else 0,
            "records": records,
        },
        "查询成功",
    )


@api_bp.get("/export/<int:record_id>")
@api_login_required
def export_report(record_id: int):
    """Generate and download the PDF report for one owned record.

    校验记录归属后生成 A4 PDF，并以附件形式下载。
    """
    record = db_manager.get_detection_record(record_id, _current_user_id())
    if record is None:
        return _error_response("检测记录不存在", 404)

    thumb_path = _resolve_storage_path(record["thumb_path"])
    image_path = _resolve_storage_path(record["image_path"])
    record["report_image"] = str(thumb_path if thumb_path.is_file() else image_path)
    record["is_fake"] = record["result_label"] == "伪造"

    try:
        report_stream = generate_report(record)
    except Exception:
        current_app.logger.exception("PDF generation failed")
        return _error_response("报告生成失败，请稍后重试", 500)

    return send_file(
        report_stream,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"detection_report_{record_id}.pdf",
        max_age=0,
    )


# ---------------------------------------------------------------------------
# Filesystem helpers / 文件路径辅助函数
# ---------------------------------------------------------------------------


def _upload_dir() -> Path:
    """Return the configured upload directory as an absolute path.

    返回上传目录的绝对路径。
    """
    return Path(current_app.config["UPLOAD_FOLDER"]).resolve()


def _find_original_image(img_id: str) -> Path | None:
    """Locate the original file that belongs to an image id.

    根据图片标识查找原始图片文件。
    """
    matches = [
        path for path in _upload_dir().glob(f"{img_id}_original.*") if path.is_file()
    ]
    return matches[0] if len(matches) == 1 else None


def _storage_path(path: Path) -> str:
    """Store project-relative paths when possible.

    尽可能保存为相对项目根目录的路径，便于迁移。
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return str(resolved)


def _resolve_storage_path(value: str) -> Path:
    """Resolve a database path to an absolute filesystem path.

    将数据库中的相对路径解析为绝对路径。
    """
    path = Path(value)
    if path.is_absolute():
        return path
    return (BASE_DIR / path).resolve()


def _static_url_for(path: Path) -> str:
    """Build a /static URL for a file inside the static directory.

    为 static 目录内的文件生成可访问 URL。
    """
    try:
        relative = Path(path).resolve().relative_to(STATIC_DIR.resolve())
    except ValueError:
        return ""
    return url_for("static", filename=relative.as_posix())


def _cleanup_files(paths: list[Path]) -> None:
    """Best-effort cleanup for aborted uploads.

    尽力删除上传失败时产生的临时文件。
    """
    for path in paths:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            current_app.logger.warning("Could not remove temp file: %s", path)


def _bounded_int(
    raw_value: Any,
    default: int,
    minimum: int,
    maximum: int | None = None,
) -> int:
    """Parse a bounded integer query parameter.

    解析带上下限的整数查询参数。
    """
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return default
    value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


app = create_app()


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG") == "1"
    app.run(host=host, port=port, debug=debug)
