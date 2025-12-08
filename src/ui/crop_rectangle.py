"""Crop rectangle widget for ROI selection."""

from typing import Optional, Tuple
from PyQt5.QtWidgets import QWidget
from PyQt5.QtCore import QRect, QPoint, Qt
from PyQt5.QtGui import QPainter, QPen, QColor
from ..utils.constants import DEFAULT_RESIZE_HANDLE_SIZE


class CropRectangle(QWidget):
    """
    Interactive crop rectangle widget for selecting regions of interest.
    
    Supports dragging and resizing with corner handles.
    """
    
    def __init__(self, parent: Optional[QWidget] = None, initial_width: int = 500, initial_height: int = 300):
        """
        Initialize crop rectangle.
        
        Args:
            parent: Parent widget
            initial_width: Initial rectangle width
            initial_height: Initial rectangle height
        """
        super().__init__(parent)
        self.last_pos: Optional[QPoint] = None
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.rect = QRect(0, 0, initial_width, initial_height)
        self.dragging = False
        self.resizing = False
        self.resize_handle_size = DEFAULT_RESIZE_HANDLE_SIZE
        self.resize_direction: Optional[str] = None
        self.center_crop_rectangle()
    
    def center_crop_rectangle(self) -> None:
        """Center the crop rectangle within its parent widget."""
        if self.parent():
            parent_rect = self.parent().rect()
            x = (parent_rect.width() - self.rect.width()) // 2
            y = (parent_rect.height() - self.rect.height()) // 2
            self.rect.moveTopLeft(QPoint(x, y))
            self.update()
    
    def mousePressEvent(self, event) -> None:
        """Handle mouse press events for dragging and resizing."""
        if event.button() == Qt.LeftButton:
            adjusted_rect = self.rect.adjusted(
                0, 0, -self.resize_handle_size, -self.resize_handle_size
            )
            if adjusted_rect.contains(event.pos()):
                self.dragging = True
            else:
                self.resize_direction = self.get_resize_direction(event.pos())
                if self.resize_direction:
                    self.resizing = True
            self.last_pos = event.pos()
    
    def mouseMoveEvent(self, event) -> None:
        """Handle mouse move events for dragging and resizing."""
        if self.dragging:
            delta = event.pos() - self.last_pos
            new_rect = self.rect.translated(delta)
            if self.parent():
                parent_rect = self.parent().rect()
                new_rect = self.check_boundary_collision(new_rect, parent_rect)
            self.rect = new_rect
            self.last_pos = event.pos()
            self.update()
        elif self.resizing:
            self.resize_rectangle(event.pos())
            self.last_pos = event.pos()
            self.update()
    
    def mouseReleaseEvent(self, event) -> None:
        """Handle mouse release events."""
        if event.button() == Qt.LeftButton:
            self.dragging = False
            self.resizing = False
            self.resize_direction = None
    
    def paintEvent(self, event) -> None:
        """Paint the rectangle and resize handles."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 255), 2))
        painter.drawRect(self.rect)
        painter.setBrush(QColor(0, 0, 255))
        self.draw_resize_handles(painter)
    
    def check_boundary_collision(self, rect: QRect, bounds: QRect) -> QRect:
        """
        Keep the rectangle within the given bounds.
        
        Args:
            rect: Rectangle to constrain
            bounds: Boundary rectangle
            
        Returns:
            Constrained rectangle
        """
        if rect.left() < bounds.left():
            rect.moveLeft(bounds.left())
        if rect.right() > bounds.right():
            rect.moveRight(bounds.right())
        if rect.top() < bounds.top():
            rect.moveTop(bounds.top())
        if rect.bottom() > bounds.bottom():
            rect.moveBottom(bounds.bottom())
        return rect
    
    def draw_resize_handles(self, painter: QPainter) -> None:
        """
        Draw resize handles at the corners.
        
        Args:
            painter: QPainter instance
        """
        handle_size = self.resize_handle_size
        corners = [
            self.rect.topLeft(),
            self.rect.topRight(),
            self.rect.bottomLeft(),
            self.rect.bottomRight()
        ]
        
        for corner in corners:
            painter.drawRect(
                corner.x() - handle_size // 2,
                corner.y() - handle_size // 2,
                handle_size,
                handle_size
            )
    
    def get_resize_direction(self, pos: QPoint) -> Optional[str]:
        """
        Determine which corner is being resized based on mouse position.
        
        Args:
            pos: Mouse position
            
        Returns:
            Resize direction or None
        """
        handle_size = self.resize_handle_size
        corners = {
            'top_left': self.rect.topLeft(),
            'top_right': self.rect.topRight(),
            'bottom_left': self.rect.bottomLeft(),
            'bottom_right': self.rect.bottomRight()
        }
        
        for direction, corner in corners.items():
            handle_rect = QRect(
                corner.x() - handle_size // 2,
                corner.y() - handle_size // 2,
                handle_size,
                handle_size
            )
            if handle_rect.contains(pos):
                return direction
        
        return None
    
    def resize_rectangle(self, pos: QPoint) -> None:
        """
        Resize the rectangle based on resize direction and mouse position.
        
        Args:
            pos: Current mouse position
        """
        if not self.last_pos:
            return
        
        delta = pos - self.last_pos
        new_rect = QRect(self.rect)
        min_size = self.resize_handle_size * 2
        
        # Update rectangle based on resize direction
        if self.resize_direction == 'top_left':
            new_rect.setTopLeft(self.rect.topLeft() + delta)
        elif self.resize_direction == 'top_right':
            new_rect.setTopRight(self.rect.topRight() + delta)
        elif self.resize_direction == 'bottom_left':
            new_rect.setBottomLeft(self.rect.bottomLeft() + delta)
        elif self.resize_direction == 'bottom_right':
            new_rect.setBottomRight(self.rect.bottomRight() + delta)
        
        # Ensure the rectangle stays within parent boundaries
        if self.parent():
            parent_rect = self.parent().rect()
            
            # Keep within parent bounds
            if new_rect.left() < parent_rect.left():
                new_rect.setLeft(parent_rect.left())
            if new_rect.top() < parent_rect.top():
                new_rect.setTop(parent_rect.top())
            if new_rect.right() > parent_rect.right():
                new_rect.setRight(parent_rect.right())
            if new_rect.bottom() > parent_rect.bottom():
                new_rect.setBottom(parent_rect.bottom())
            
            # Enforce minimum size
            if new_rect.width() < min_size:
                if self.resize_direction in ['top_left', 'bottom_left']:
                    new_rect.setLeft(self.rect.right() - min_size)
                else:
                    new_rect.setRight(self.rect.left() + min_size)
            
            if new_rect.height() < min_size:
                if self.resize_direction in ['top_left', 'top_right']:
                    new_rect.setTop(self.rect.bottom() - min_size)
                else:
                    new_rect.setBottom(self.rect.top() + min_size)
            
            self.rect = new_rect
    
    def get_rectangle_dimensions(self) -> Tuple[int, int, int, int]:
        """
        Get current rectangle dimensions.
        
        Returns:
            Tuple of (x, y, width, height)
        """
        return self.rect.x(), self.rect.y(), self.rect.width(), self.rect.height()
    
    def set_rectangle_dimensions(self, x: int, y: int, width: int, height: int) -> None:
        """
        Set rectangle dimensions.
        
        Args:
            x: X coordinate
            y: Y coordinate
            width: Width
            height: Height
        """
        self.rect = QRect(x, y, width, height)
        self.update()


