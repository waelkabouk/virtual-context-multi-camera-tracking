"""Main entry point for the application."""

import sys
from PyQt5.QtWidgets import QApplication
from .utils.config import Config
from .utils.logger import setup_logger
from .utils.exceptions import ConfigError
from .ui.main_window import VideoPlayerApp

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
        app = QApplication(sys.argv)
        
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


