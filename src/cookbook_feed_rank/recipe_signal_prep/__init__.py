"""M1: Recipe signal ingestion, variable-length batch packing, and safe dirty-input fallback."""

from .contracts import (
    IngredientSignal,
    PreparedRecipeSignal,
    RawRecipeInput,
    SignalBatch,
)
from .service import RecipeSignalPrepService

__all__ = [
    "IngredientSignal",
    "PreparedRecipeSignal",
    "RawRecipeInput",
    "RecipeSignalPrepService",
    "SignalBatch",
]
