"""M4: Multi-channel calibrated score fusion and sliding-window cuisine gap reranker."""

from .contracts import (
    ChannelCalibrationStats,
    GapRelaxationEvent,
    RankedMenuItem,
    RankedMenuResult,
)
from .service import CuisineGapRerankerService

__all__ = [
    "ChannelCalibrationStats",
    "CuisineGapRerankerService",
    "GapRelaxationEvent",
    "RankedMenuItem",
    "RankedMenuResult",
]
