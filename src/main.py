"""Main entry point for the application."""

import sys

if not __package__:
    # Started as "python src/main.py": make the relative imports below work
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import src
    __package__ = "src"

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
from .utils.config import Config
from .utils.logger import setup_logger
from .utils.exceptions import ConfigError
from .ui.main_window import VideoPlayerApp
from .ui.theme import apply_theme

logger = setup_logger()


def main() -> int:
    """
    Main application entry point.
    
    Returns:
        Exit code
    """
    try:
        # Load configuration
        config = Config()
        logger.info("Configuration loaded successfully")
        
        # Create application
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
        QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        app = QApplication(sys.argv)
        apply_theme(app)
        
        # Create and show main window
        window = VideoPlayerApp(config)
        window.show()
        
        logger.info("Application started")
        
        # Run event loop
        return app.exec_()
    
    except ConfigError as e:
        logger.error(f"Configuration error: {e}", exc_info=True)
        print(f"Configuration error: {e}")
        return 1
    
    except Exception as e:
        logger.error(f"Application error: {e}", exc_info=True)
        print(f"Application error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())


