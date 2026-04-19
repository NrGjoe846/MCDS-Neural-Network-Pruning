"""
Utilities
=========
Shared helpers for logging, reproducibility, timing, and formatting.
"""

import os
import sys
import time
import random
import logging
import numpy as np
import torch


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging(log_level: str = 'INFO', log_dir: str = './results') -> logging.Logger:
    """
    Configure root logger with both console and file handlers.

    Parameters
    ----------
    log_level : str
        One of 'DEBUG', 'INFO', 'WARNING', 'ERROR'.
    log_dir : str
        Directory for the log file.

    Returns
    -------
    logging.Logger
    """
    os.makedirs(log_dir, exist_ok=True)

    level = getattr(logging, log_level.upper(), logging.INFO)

    logger = logging.getLogger('mcds')
    logger.setLevel(level)

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        '%(asctime)s │ %(levelname)-7s │ %(message)s',
        datefmt='%H:%M:%S',
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(os.path.join(log_dir, 'pipeline.log'), mode='w')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def get_logger() -> logging.Logger:
    """Get the mcds logger (must call setup_logging first)."""
    return logging.getLogger('mcds')


# ── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """
    Set all random seeds for full reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    logger = get_logger()
    logger.info(f'Random seed set to {seed}')


# ── Timer ─────────────────────────────────────────────────────────────────────

class Timer:
    """
    Context manager for timing pipeline steps.

    Usage
    -----
        with Timer('Building graphs'):
            build_graphs()
    """
    def __init__(self, label: str = ''):
        self.label = label
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start
        logger = get_logger()
        logger.info(f'⏱  {self.label}: {self.elapsed:.2f}s')


# ── Formatting ────────────────────────────────────────────────────────────────

def format_number(n: int) -> str:
    """Format large numbers: 1234567 → '1.23M'."""
    if n >= 1e9:
        return f'{n/1e9:.2f}B'
    elif n >= 1e6:
        return f'{n/1e6:.2f}M'
    elif n >= 1e3:
        return f'{n/1e3:.1f}K'
    return str(n)


def count_parameters(model: torch.nn.Module) -> int:
    """Count total parameters in a model."""
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
