"""Crop rectangle widget for ROI selection."""

from typing import Optional, Tuple
from PyQt5.QtWidgets import QWidget
from PyQt5.QtCore import QPointF, QRect, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPainterPath, QPen
from .theme import ACCENT

GRAB_DISTANCE = 12   # screen pixels around an edge or corner that resize the ROI
HANDLE_LENGTH = 18
MIN_SIZE = 20        # in ROI coordinates


class CropRectangle(QWidget):
    """
    Overlay for selecting the region of interest of a video.

    The ROI is kept in fixed coordinates (width x height given at construction),
    whatever size the overlay has on screen. Presets and hand-off routes depend
    on these coordinates.
    """

    roi_changed = pyqtSignal()

    def __init__(self, parent: Optional[QWidget], width: int, height: int):
        """
        Initialize crop rectangle covering the full frame.

        Args:
            parent: Parent widget
            width: Width of the coordinate system
            height: Height of the coordinate system
        """
        super().__init__(parent)
        self.bounds = QRect(0, 0, width, height)
        self.roi = QRect(self.bounds)
        self._edges = ""  # edges being dragged: any of l, r, t, b, or "move"
        self._press_pos = QPointF()
        self._press_roi = QRect()
        self.setMouseTracking(True)
        self.setToolTip("Drag inside the region to move it, drag an edge or corner to resize it.")

    def get_rectangle_dimensions(self) -> Tuple[int, int, int, int]:
        """Get the ROI as (x, y, width, height)."""
        return self.roi.x(), self.roi.y(), self.roi.width(), self.roi.height()

    def set_rectangle_dimensions(self, x: int, y: int, width: int, height: int) -> None:
        """Set the ROI, limited to the frame."""
        self._set_roi(QRect(x, y, width, height).intersected(self.bounds))

    def reset(self) -> None:
        """Select the full frame."""
        self._set_roi(QRect(self.bounds))

    def _set_roi(self, roi: QRect) -> None:
        if roi != self.roi:
            self.roi = roi
            self.update()
            self.roi_changed.emit()

    def _screen_rect(self) -> QRectF:
        """ROI in widget pixels."""
        sx, sy = self.width() / self.bounds.width(), self.height() / self.bounds.height()
        return QRectF(self.roi.x() * sx, self.roi.y() * sy, self.roi.width() * sx, self.roi.height() * sy)

    def _hit(self, pos: QPointF) -> str:
        """Find out what a mouse press at a position would drag."""
        rect = self._screen_rect()
        if not rect.adjusted(-GRAB_DISTANCE, -GRAB_DISTANCE, GRAB_DISTANCE, GRAB_DISTANCE).contains(pos):
            return ""
        # Small regions keep a middle part for moving
        reach_x = min(GRAB_DISTANCE, rect.width() / 4)
        reach_y = min(GRAB_DISTANCE, rect.height() / 4)
        edges = ""
        if pos.x() < rect.left() + reach_x:
            edges += "l"
        elif pos.x() > rect.right() - reach_x:
            edges += "r"
        if pos.y() < rect.top() + reach_y:
            edges += "t"
        elif pos.y() > rect.bottom() - reach_y:
            edges += "b"
        return edges or "move"

    def _update_cursor(self, edges: str) -> None:
        self.setCursor({
            "": Qt.ArrowCursor, "move": Qt.SizeAllCursor,
            "l": Qt.SizeHorCursor, "r": Qt.SizeHorCursor,
            "t": Qt.SizeVerCursor, "b": Qt.SizeVerCursor,
            "lt": Qt.SizeFDiagCursor, "rb": Qt.SizeFDiagCursor,
            "rt": Qt.SizeBDiagCursor, "lb": Qt.SizeBDiagCursor
        }[edges])

    def mousePressEvent(self, event) -> None:
        """Start moving or resizing."""
        if event.button() == Qt.LeftButton:
            self._edges = self._hit(event.localPos())
            self._press_pos = event.localPos()
            self._press_roi = QRect(self.roi)

    def mouseMoveEvent(self, event) -> None:
        """Move or resize, or show what a press would do."""
        if not self._edges:
            self._update_cursor(self._hit(event.localPos()))
            return
        # Always measured from the press, so that rounding does not add up
        delta = event.localPos() - self._press_pos
        dx = round(delta.x() * self.bounds.width() / self.width())
        dy = round(delta.y() * self.bounds.height() / self.height())
        x, y, w, h = self._press_roi.getRect()
        max_w, max_h = self.bounds.width(), self.bounds.height()

        if self._edges == "move":
            x = max(0, min(x + dx, max_w - w))
            y = max(0, min(y + dy, max_h - h))
        else:
            left, top, right, bottom = x, y, x + w, y + h
            if "l" in self._edges:
                left = max(0, min(left + dx, right - MIN_SIZE))
            if "r" in self._edges:
                right = min(max_w, max(right + dx, left + MIN_SIZE))
            if "t" in self._edges:
                top = max(0, min(top + dy, bottom - MIN_SIZE))
            if "b" in self._edges:
                bottom = min(max_h, max(bottom + dy, top + MIN_SIZE))
            x, y, w, h = left, top, right - left, bottom - top
        self._set_roi(QRect(x, y, w, h))

    def mouseReleaseEvent(self, event) -> None:
        """Stop moving or resizing."""
        if event.button() == Qt.LeftButton:
            self._edges = ""
            self.update()

    def paintEvent(self, event) -> None:
        """Darken everything outside the ROI and draw its border, corners and size."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self._screen_rect()

        outside = QPainterPath()
        outside.addRect(QRectF(self.rect()))
        inside = QPainterPath()
        inside.addRect(rect)
        painter.fillPath(outside.subtracted(inside), QColor(0, 0, 0, 150))

        border = rect.adjusted(1, 1, -1, -1)
        painter.setPen(QPen(QColor(ACCENT), 1.5))
        painter.drawRect(border)

        # Corner marks lie inside the ROI, so they stay visible at the frame border
        painter.setPen(QPen(QColor("white"), 4, Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin))
        corner = rect.adjusted(2, 2, -2, -2)
        length_x, length_y = min(HANDLE_LENGTH, rect.width() / 3), min(HANDLE_LENGTH, rect.height() / 3)
        for cx, step_x in ((corner.left(), length_x), (corner.right(), -length_x)):
            for cy, step_y in ((corner.top(), length_y), (corner.bottom(), -length_y)):
                painter.drawPolyline(QPointF(cx + step_x, cy), QPointF(cx, cy), QPointF(cx, cy + step_y))

        text = f"{self.roi.width()} × {self.roi.height()}  at {self.roi.x()}, {self.roi.y()}"
        box = QRectF(painter.fontMetrics().boundingRect(text)).adjusted(-6, -3, 6, 3)
        box.moveTopLeft(QPointF(
            max(0.0, min(rect.left() + 10, self.width() - box.width())),
            max(0.0, rect.bottom() - box.height() - 10)
        ))
        painter.fillRect(box, QColor(0, 0, 0, 170))
        painter.setPen(QColor("white"))
        painter.drawText(box, Qt.AlignCenter, text)
