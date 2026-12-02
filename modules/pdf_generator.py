"""PDF report generation with ReportLab.

使用 ReportLab 生成 A4 尺寸的人脸真伪鉴别报告。报告包含标题、待检测
缩略图、检测信息、概率条以及醒目的红色最终结论。
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, BinaryIO

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas

PAGE_WIDTH, PAGE_HEIGHT = A4

NAVY = HexColor("#0B1F33")
INK = HexColor("#0F172A")
MUTED = HexColor("#64748B")
LIGHT = HexColor("#F4F7FB")
BORDER = HexColor("#DCE4EE")
TEAL = HexColor("#0F766E")
CYAN = HexColor("#22D3EE")
RED = HexColor("#C81E1E")
WHITE = colors.white

_FONT_NAME = "Helvetica"
_FONT_REGISTERED = False


def _ensure_font() -> str:
    """Register a built-in CJK font once and return its name.

    注册 ReportLab 内置的中文 CID 字体，保证在未安装系统字体时也能显示中文。
    """
    global _FONT_NAME, _FONT_REGISTERED

    if _FONT_REGISTERED:
        return _FONT_NAME

    try:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        _FONT_NAME = "STSong-Light"
    except Exception:
        # 极端环境下仍允许生成 PDF，但中文可能无法正确显示。
        _FONT_NAME = "Helvetica"
    _FONT_REGISTERED = True
    return _FONT_NAME


def generate_report(
    record: dict[str, Any],
    output: str | Path | BinaryIO | None = None,
) -> io.BytesIO | Path:
    """Generate an A4 PDF report for one detection record.

    根据单条检测记录生成 A4 PDF。未传入 output 时返回内存字节流，
    便于 Flask 直接下载；传入路径时写入磁盘并返回该路径。
    """
    data = dict(record)
    font = _ensure_font()

    if output is None:
        target: str | Path | BinaryIO = io.BytesIO()
        is_buffer = True
    elif isinstance(output, (str, Path)):
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        is_buffer = False
    else:
        target = output
        is_buffer = False

    canvas_target = str(target) if isinstance(target, Path) else target
    pdf = canvas.Canvas(canvas_target, pagesize=A4, pageCompression=1)
    pdf.setTitle("人脸真伪鉴别报告")
    pdf.setAuthor("Face Anti-Spoofing Visualization System")
    pdf.setSubject("人脸图像真伪鉴别可视化检测报告")

    _draw_background(pdf)
    _draw_header(pdf, data, font)
    _draw_detail_cards(pdf, data, font)
    _draw_verdict(pdf, data, font)
    _draw_footer(pdf, data, font)

    pdf.showPage()
    pdf.save()

    if is_buffer:
        stream = target
        assert isinstance(stream, io.BytesIO)
        stream.seek(0)
        return stream
    return Path(target)


def _draw_background(pdf: canvas.Canvas) -> None:
    """Paint the page background and subtle decorative grid.

    绘制页面底色与轻量装饰网格。
    """
    pdf.setFillColor(LIGHT)
    pdf.rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT, stroke=0, fill=1)

    pdf.setStrokeColor(HexColor("#E8EEF6"))
    pdf.setLineWidth(0.35)
    step = 12 * mm
    x = 0.0
    while x < PAGE_WIDTH:
        pdf.line(x, 0, x, PAGE_HEIGHT)
        x += step
    y = 0.0
    while y < PAGE_HEIGHT:
        pdf.line(0, y, PAGE_WIDTH, y)
        y += step


def _draw_header(
    pdf: canvas.Canvas,
    data: dict[str, Any],
    font: str,
) -> None:
    """Draw the dark report masthead.

    绘制深色报告页眉、标题与报告编号。
    """
    header_height = 42 * mm
    header_y = PAGE_HEIGHT - header_height
    pdf.setFillColor(NAVY)
    pdf.rect(0, header_y, PAGE_WIDTH, header_height, stroke=0, fill=1)

    # 右上角装饰圆环。
    pdf.setStrokeColor(HexColor("#1E3A52"))
    pdf.setLineWidth(0.8)
    pdf.circle(PAGE_WIDTH - 15 * mm, PAGE_HEIGHT - 2 * mm, 27 * mm, stroke=1, fill=0)
    pdf.setStrokeColor(HexColor("#274A66"))
    pdf.circle(PAGE_WIDTH - 15 * mm, PAGE_HEIGHT - 2 * mm, 35 * mm, stroke=1, fill=0)

    pdf.setFillColor(CYAN)
    pdf.rect(18 * mm, PAGE_HEIGHT - 9 * mm, 18 * mm, 1.2 * mm, stroke=0, fill=1)

    pdf.setFillColor(HexColor("#9FB3C8"))
    pdf.setFont(font, 8)
    pdf.drawString(
        18 * mm, PAGE_HEIGHT - 15 * mm, "FACE ANTI-SPOOFING  /  VISUAL DETECTION REPORT"
    )

    pdf.setFillColor(WHITE)
    pdf.setFont(font, 24)
    pdf.drawString(18 * mm, PAGE_HEIGHT - 28 * mm, "人脸真伪鉴别报告")

    report_no = f"FAS-{int(data.get('id', 0) or 0):06d}"
    pdf.setFillColor(HexColor("#9FB3C8"))
    pdf.setFont(font, 7.5)
    pdf.drawRightString(PAGE_WIDTH - 18 * mm, PAGE_HEIGHT - 17 * mm, "REPORT NO.")
    pdf.setFillColor(WHITE)
    pdf.setFont(font, 10)
    pdf.drawRightString(PAGE_WIDTH - 18 * mm, PAGE_HEIGHT - 22 * mm, report_no)

    created_at = str(data.get("created_at", ""))
    pdf.setFillColor(HexColor("#9FB3C8"))
    pdf.setFont(font, 7.5)
    pdf.drawRightString(PAGE_WIDTH - 18 * mm, PAGE_HEIGHT - 30 * mm, created_at)


def _draw_detail_cards(
    pdf: canvas.Canvas,
    data: dict[str, Any],
    font: str,
) -> None:
    """Draw the image preview card and detection metadata card.

    绘制待检测图像卡片与检测信息卡片。
    """
    pdf.setFillColor(MUTED)
    pdf.setFont(font, 7.5)
    pdf.drawString(18 * mm, 242 * mm, "DETECTION DETAILS  /  检测详情")

    card_y = 140 * mm
    card_h = 96 * mm

    # 左侧图像卡片。
    _rounded_card(pdf, 18 * mm, card_y, 78 * mm, card_h)
    pdf.setFillColor(INK)
    pdf.setFont(font, 11)
    pdf.drawString(22 * mm, 226 * mm, "待检测图像")

    pdf.setFillColor(HexColor("#E8EEF6"))
    pdf.rect(22 * mm, 151 * mm, 70 * mm, 65 * mm, stroke=0, fill=1)

    image_path = (
        data.get("report_image") or data.get("thumb_path") or data.get("image_path")
    )
    _draw_image(
        pdf,
        image_path,
        x=23 * mm,
        y=152 * mm,
        width=68 * mm,
        height=63 * mm,
        font=font,
    )

    pdf.setFillColor(MUTED)
    pdf.setFont(font, 7.5)
    fmt = str(data.get("format", "-"))
    width = int(data.get("width", 0) or 0)
    height = int(data.get("height", 0) or 0)
    pdf.drawString(22 * mm, 145 * mm, f"{fmt}  ·  {width} × {height} px")

    # 右侧信息卡片。
    _rounded_card(pdf, 106 * mm, card_y, 86 * mm, card_h)
    pdf.setFillColor(INK)
    pdf.setFont(font, 11)
    pdf.drawString(110 * mm, 226 * mm, "检测信息")

    threshold = _safe_float(data.get("threshold"), 0.5)
    rows = [
        ("检测编号", report_id(data)),
        ("操作用户", str(data.get("username", "-"))),
        ("检测时间", str(data.get("created_at", "-"))),
        ("图像格式", fmt),
        ("图像尺寸", f"{width} × {height} px"),
        ("判定阈值", f"{threshold:.2f}"),
    ]

    y = 213 * mm
    for label, value in rows:
        pdf.setFillColor(MUTED)
        pdf.setFont(font, 8)
        pdf.drawString(110 * mm, y, label)
        pdf.setFillColor(INK)
        pdf.setFont(font, 9)
        _draw_fitted_text(pdf, 128 * mm, y, 60 * mm, value, font, 9)
        y -= 13 * mm


def _draw_verdict(
    pdf: canvas.Canvas,
    data: dict[str, Any],
    font: str,
) -> None:
    """Draw the highlighted final verdict, probability and threshold.

    绘制醒目的最终结论、概率条与阈值标记。
    """
    box_x, box_y = 18 * mm, 54 * mm
    box_w, box_h = 174 * mm, 74 * mm
    probability = _safe_float(data.get("probability"))
    threshold = _safe_float(data.get("threshold"), 0.5)
    is_fake = bool(data.get("is_fake"))
    verdict = "疑似伪造" if is_fake else "真实"

    _rounded_card(pdf, box_x, box_y, box_w, box_h, fill=WHITE)
    pdf.setFillColor(RED)
    pdf.rect(box_x, box_y, 3.2 * mm, box_h, stroke=0, fill=1)

    pdf.setFillColor(MUTED)
    pdf.setFont(font, 7.5)
    pdf.drawString(24 * mm, 116 * mm, "FINAL VERDICT  /  最终结论")

    # 按需求使用红色大字呈现最终结论。
    pdf.setFillColor(RED)
    pdf.setFont(font, 34)
    pdf.drawString(24 * mm, 94 * mm, verdict)

    pdf.setFillColor(MUTED)
    pdf.setFont(font, 8.5)
    pdf.drawString(
        24 * mm,
        84 * mm,
        "判定规则：伪造概率大于或等于阈值时，判定为疑似伪造。",
    )

    # 概率进度条。
    bar_x, bar_y, bar_w, bar_h = 24 * mm, 70 * mm, 124 * mm, 3.4 * mm
    pdf.setFillColor(HexColor("#E8EEF6"))
    pdf.roundRect(bar_x, bar_y, bar_w, bar_h, bar_h / 2, stroke=0, fill=1)
    pdf.setFillColor(RED if is_fake else TEAL)
    pdf.roundRect(
        bar_x,
        bar_y,
        bar_w * max(0.0, min(1.0, probability)),
        bar_h,
        bar_h / 2,
        stroke=0,
        fill=1,
    )

    marker_x = bar_x + bar_w * max(0.1, min(0.99, threshold))
    pdf.setStrokeColor(NAVY)
    pdf.setLineWidth(0.9)
    pdf.line(marker_x, bar_y - 2 * mm, marker_x, bar_y + bar_h + 2 * mm)
    pdf.setFillColor(NAVY)
    pdf.setFont(font, 6.8)
    marker_label = f"阈值 {threshold:.2f}"
    marker_width = pdfmetrics.stringWidth(marker_label, font, 6.8)
    pdf.drawString(
        min(marker_x - marker_width / 2, bar_x + bar_w - marker_width),
        bar_y - 5.2 * mm,
        marker_label,
    )

    pdf.setFillColor(MUTED)
    pdf.setFont(font, 6.8)
    pdf.drawString(bar_x, bar_y - 9 * mm, "0.00")
    pdf.drawRightString(bar_x + bar_w, bar_y - 9 * mm, "1.00")

    # 右侧大号概率。
    pdf.setFillColor(MUTED)
    pdf.setFont(font, 7.5)
    pdf.drawRightString(186 * mm, 116 * mm, "SPOOF PROBABILITY  /  伪造概率")
    pdf.setFillColor(INK)
    pdf.setFont(font, 24)
    pdf.drawRightString(186 * mm, 96 * mm, f"{probability * 100:.1f}%")
    pdf.setFillColor(MUTED)
    pdf.setFont(font, 8)
    pdf.drawRightString(186 * mm, 87 * mm, f"原始值 {probability:.4f}")


def _draw_footer(
    pdf: canvas.Canvas,
    data: dict[str, Any],
    font: str,
) -> None:
    """Draw report footer and attribution.

    绘制页脚、生成说明与页码。
    """
    pdf.setStrokeColor(BORDER)
    pdf.setLineWidth(0.5)
    pdf.line(18 * mm, 24 * mm, PAGE_WIDTH - 18 * mm, 24 * mm)

    pdf.setFillColor(MUTED)
    pdf.setFont(font, 7)
    pdf.drawString(
        18 * mm,
        18 * mm,
        "本报告由人脸真伪鉴别可视化展示系统自动生成，检测结论仅供辅助参考。",
    )
    pdf.drawRightString(PAGE_WIDTH - 18 * mm, 18 * mm, "Page 1 / 1")


def _draw_image(
    pdf: canvas.Canvas,
    image_path: Any,
    x: float,
    y: float,
    width: float,
    height: float,
    font: str,
) -> None:
    """Draw an image centered inside a fixed frame.

    在固定区域内等比缩放并居中绘制缩略图，缺图时显示占位提示。
    """
    if not image_path:
        _draw_image_placeholder(pdf, x, y, width, height, font)
        return

    path = Path(str(image_path))
    if not path.is_file():
        _draw_image_placeholder(pdf, x, y, width, height, font)
        return

    try:
        reader = ImageReader(str(path))
        image_width, image_height = reader.getSize()
        scale = min(width / image_width, height / image_height)
        draw_width = image_width * scale
        draw_height = image_height * scale
        draw_x = x + (width - draw_width) / 2
        draw_y = y + (height - draw_height) / 2
        pdf.drawImage(
            reader,
            draw_x,
            draw_y,
            width=draw_width,
            height=draw_height,
            preserveAspectRatio=True,
            mask="auto",
        )
    except Exception:
        _draw_image_placeholder(pdf, x, y, width, height, font)


def _draw_image_placeholder(
    pdf: canvas.Canvas,
    x: float,
    y: float,
    width: float,
    height: float,
    font: str,
) -> None:
    """Draw a neutral placeholder when the preview cannot be read.

    图片不可读取时绘制中性占位区域。
    """
    pdf.setFillColor(HexColor("#F8FAFC"))
    pdf.rect(x, y, width, height, stroke=0, fill=1)
    pdf.setFillColor(MUTED)
    pdf.setFont(font, 9)
    pdf.drawCentredString(x + width / 2, y + height / 2, "图像预览不可用")


def _rounded_card(
    pdf: canvas.Canvas,
    x: float,
    y: float,
    width: float,
    height: float,
    fill: colors.Color = WHITE,
) -> None:
    """Draw a rounded card with a thin border.

    绘制带细边框的圆角卡片。
    """
    pdf.setFillColor(fill)
    pdf.setStrokeColor(BORDER)
    pdf.setLineWidth(0.6)
    pdf.roundRect(x, y, width, height, 3 * mm, stroke=1, fill=1)


def _draw_fitted_text(
    pdf: canvas.Canvas,
    x: float,
    y: float,
    max_width: float,
    text: str,
    font: str,
    size: float,
) -> None:
    """Draw text and truncate it with an ellipsis when necessary.

    绘制文本，超出宽度时截断并追加省略号。
    """
    value = str(text)
    if pdfmetrics.stringWidth(value, font, size) <= max_width:
        pdf.drawString(x, y, value)
        return

    ellipsis = "..."
    while value and pdfmetrics.stringWidth(value + ellipsis, font, size) > max_width:
        value = value[:-1]
    pdf.drawString(x, y, value + ellipsis)


def report_id(data: dict[str, Any]) -> str:
    """Return a formatted report identifier.

    返回格式化的报告编号。
    """
    return f"FAS-{int(data.get('id', 0) or 0):06d}"


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert a value to float defensively.

    安全转换浮点数，异常时使用默认值。
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
