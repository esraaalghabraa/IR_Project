from typing import Any

__all__ = ["PreprocessingConfig", "PreprocessingService", "ProcessedText"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from .preprocessing_service import (
            PreprocessingConfig,
            PreprocessingService,
            ProcessedText,
        )

        exports = {
            "PreprocessingConfig": PreprocessingConfig,
            "PreprocessingService": PreprocessingService,
            "ProcessedText": ProcessedText,
        }
        return exports[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
