from typing import Any

__all__ = [
    "QueryRefinementConfig",
    "QueryRefinementResult",
    "QueryRefinementService",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from .query_refinement_service import (
            QueryRefinementConfig,
            QueryRefinementResult,
            QueryRefinementService,
        )

        exports = {
            "QueryRefinementConfig": QueryRefinementConfig,
            "QueryRefinementResult": QueryRefinementResult,
            "QueryRefinementService": QueryRefinementService,
        }
        return exports[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
