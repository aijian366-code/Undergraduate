"""统一日志配置：控制台 + 文件，所有模块复用 get_logger。"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from src.config import LOGS_DIR

_FMT = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, level: int = logging.INFO,
               log_file: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    formatter = logging.Formatter(_FMT, datefmt=_DATEFMT)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    file_path: Path = LOGS_DIR / (log_file or "system.log")
    fh = logging.FileHandler(file_path, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    logger.propagate = False
    return logger
