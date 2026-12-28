"""Dark theme and icons."""

from pathlib import Path
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap, QPolygonF
from PyQt5.QtWidgets import QApplication, QWidget

BACKGROUND = "#16191d"
SURFACE = "#1f2329"
RAISED = "#2b3038"
BORDER = "#3a414b"
TEXT = "#e6e9ed"
MUTED = "#9aa4b1"
DISABLED = "#69727e"
ACCENT = "#3d8bfd"
GOOD = "#4cc38a"
WARNING = "#f0b429"
BAD = "#ff6b6b"

CHECK_IMAGE = (Path(__file__).parent / "assets" / "check.svg").as_posix()

STYLESHEET = f"""
QWidget {{ font-size: 9pt; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px; }}
QFrame#card[dropTarget="true"] {{ border: 1px solid {ACCENT}; }}
QLabel#title {{ font-weight: 600; font-size: 10pt; }}
QLabel[tone="muted"] {{ color: {MUTED}; }}
QLabel[tone="good"] {{ color: {GOOD}; }}
QLabel[tone="warning"] {{ color: {WARNING}; }}
QLabel[tone="bad"] {{ color: {BAD}; }}

QPushButton {{
    background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 4px; padding: 4px 10px;
}}
QPushButton:hover {{ background: #363d47; }}
QPushButton:pressed {{ background: {SURFACE}; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {DISABLED}; background: {SURFACE}; }}
QPushButton#icon {{ padding: 4px; }}
QPushButton#primary {{
    background: {ACCENT}; color: #0b1220; border-color: {ACCENT};
    font-weight: 600; padding: 9px;
}}
QPushButton#primary:hover {{ background: #62a2ff; }}
QPushButton#primary:focus {{ border-color: {TEXT}; }}
QPushButton#primary:disabled {{ background: {RAISED}; color: {DISABLED}; border-color: {BORDER}; }}

QCheckBox::indicator {{
    width: 14px; height: 14px; background: {BACKGROUND};
    border: 1px solid {DISABLED}; border-radius: 3px;
}}
QCheckBox::indicator:hover, QCheckBox::indicator:focus {{ border-color: {TEXT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{CHECK_IMAGE}"); }}
QCheckBox::indicator:checked:disabled {{ background: {DISABLED}; border-color: {DISABLED}; }}
QCheckBox:focus {{ color: white; }}

QLineEdit {{
    background: {BACKGROUND}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 4px; padding: 3px 5px;
}}
QLineEdit:focus {{ border-color: {ACCENT}; }}
QLineEdit[invalid="true"] {{ border-color: {BAD}; }}
QLineEdit:disabled {{ color: {DISABLED}; }}

QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 12px; height: 12px; margin: -4px 0; border-radius: 6px; background: {TEXT};
}}
QSlider::sub-page:horizontal:disabled {{ background: {DISABLED}; }}
QSlider::handle:horizontal:disabled {{ background: {DISABLED}; }}

QProgressBar {{
    background: {BACKGROUND}; border: 1px solid {BORDER}; border-radius: 4px;
    height: 16px; text-align: center;
}}
QProgressBar::chunk {{ background: #245fb8; border-radius: 3px; }}

QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ color: {MUTED}; padding: 6px 16px; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}

QTableWidget {{
    background: {BACKGROUND}; border: 1px solid {BORDER}; border-radius: 4px;
    selection-background-color: #245fb8; selection-color: {TEXT};
}}
QHeaderView::section {{
    background: {SURFACE}; color: {MUTED}; border: none;
    border-bottom: 1px solid {BORDER}; padding: 4px 6px;
}}
QStatusBar {{ color: {MUTED}; }}
"""


def apply_theme(app: QApplication) -> None:
    """Use the dark theme for the whole application, including its dialogs."""
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in (
        (QPalette.Window, BACKGROUND), (QPalette.WindowText, TEXT),
        (QPalette.Base, SURFACE), (QPalette.AlternateBase, RAISED),
        (QPalette.Text, TEXT), (QPalette.Button, RAISED), (QPalette.ButtonText, TEXT),
        (QPalette.ToolTipBase, RAISED), (QPalette.ToolTipText, TEXT),
        (QPalette.Highlight, ACCENT), (QPalette.HighlightedText, "#0b1220"),
        (QPalette.Link, ACCENT),
    ):
        palette.setColor(role, QColor(color))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor(DISABLED))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)


def set_property(widget: QWidget, name: str, value) -> None:
    """Set a property that the stylesheet uses and restyle the widget."""
    if widget.property(name) != value:
        widget.setProperty(name, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def media_icon(name: str) -> QIcon:
    """
    Draw a playback icon.

    Args:
        name: "play", "pause", "back", "forward" or "home"
    """
    icon = QIcon()
    for mode, color in ((QIcon.Normal, TEXT), (QIcon.Disabled, DISABLED)):
        pixmap = QPixmap(64, 64)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(color))
        bars, triangle = {
            "play": ([], [(18, 10), (18, 54), (54, 32)]),
            "pause": ([(16, 12, 11, 40), (37, 12, 11, 40)], []),
            "back": ([(46, 14, 7, 36)], [(40, 14), (40, 50), (12, 32)]),
            "forward": ([(11, 14, 7, 36)], [(24, 14), (24, 50), (52, 32)]),
            "home": ([(11, 14, 7, 36)], [(52, 14), (52, 50), (22, 32)]),
        }[name]
        for bar in bars:
            painter.drawRect(QRectF(*bar))
        if triangle:
            painter.drawPolygon(QPolygonF([QPointF(*point) for point in triangle]))
        painter.end()
        icon.addPixmap(pixmap, mode)
    return icon
