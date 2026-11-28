"""Zero-dependency offline curve fitting and regression library."""

from .core import (
    FitError,
    FitResult,
    compare_models,
    fit_curve,
)

__all__ = [
    "FitError",
    "FitResult",
    "compare_models",
    "fit_curve",
]
__version__ = "0.1.0"
