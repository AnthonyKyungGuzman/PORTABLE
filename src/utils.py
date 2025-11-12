import logging
from logging.handlers import RotatingFileHandler
import os
from datetime import datetime



def setup_logger(exp_name="experiment", logFileName="log", max_bytes=5_000_000, backup_count=3):
    """
    Sets up a logger that writes both to console and to a rotating file.
    
    Args:
        exp_name (str): Experiment name used for the log file name.
        logFileName (str): Full path to the file name + file name
        max_bytes (int): Max size per log file before rotation (default 5MB).
        backup_count (int): Number of backup log files to keep.
    """
    # Ensure logs folder exists
    os.makedirs("logs", exist_ok=True)
    
    # Log file with timestamp
    log_filename = f"{logFileName}"
    
    # Create the rotating file handler
    file_handler = RotatingFileHandler(
        log_filename, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
    )
    
    # Set up console handler
    console_handler = logging.StreamHandler()
    
    # Common formatter
    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Get logger
    logger = logging.getLogger(exp_name)
    logger.setLevel(logging.INFO)
    
    # Avoid duplicate handlers if setup_logger() is called multiple times
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger