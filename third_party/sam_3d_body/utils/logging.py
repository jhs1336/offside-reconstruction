# offside-reconstruction: changed from upstream: no PyTorch Lightning.
# Copyright (c) Meta Platforms, Inc. and affiliates.
import logging



def get_pylogger(name=__name__) -> logging.Logger:
    """Initializes multi-GPU-friendly python command line logger."""

    logger = logging.getLogger(name)

    # this ensures all logging levels get marked with the rank zero decorator
    # otherwise logs would get multiplied for each GPU process in multi-GPU setup
    logging_levels = (
        "debug",
        "info",
        "warning",
        "error",
        "exception",
        "fatal",
        "critical",
    )
    for level in logging_levels:
        pass  # offside-reconstruction: no rank_zero_only (single process, no Lightning)

    return logger
