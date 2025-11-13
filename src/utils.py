import logging
from logging.handlers import RotatingFileHandler
import os
from datetime import datetime
import shutil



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
    formatter = logging.Formatter("[%(asctime)s | %(levelname)-4s | %(name)s ] %(message)s")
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


def getLogger(args):
    logFileName = getFileName(args)
    logger = setup_logger(args.exp_name, logFileName, max_bytes=500_000_000, backup_count=10)
    return logger

def getFileName(args):
    log_dir = ""
    if args.pickle_file != "none":
        # mode_str = "/eval" if args.eval else "/train"
        log_dir = "logs/" + args.pickle_file
        # logFileName = "logs/" + args.pickle_file + mode_str + f"_{datetime.datetime.now().strftime('%Y_%m_%d_%H%M%S')}.log"
    else:
        if args.eval:
            log_dirs = [os.path.join("logs", d) for d in os.listdir("logs") if os.path.isdir(os.path.join("logs", d))]
            log_dir = max(log_dirs, key=os.path.getmtime) #get latest log dir
        else:
            log_dir = f"logs/{args.exp_name}-{datetime.now().strftime('%Y_%m_%d_%H%M%S')}"
            if os.path.exists(log_dir):
                shutil.rmtree(log_dir)
            os.makedirs(log_dir, exist_ok=True)

    args.log_dir = log_dir

    mode_str = "/eval" if args.eval else "/train"
    logFileName = log_dir + mode_str+ f"_{datetime.now().strftime('%Y_%m_%d_%H%M%S')}.log"

    return logFileName