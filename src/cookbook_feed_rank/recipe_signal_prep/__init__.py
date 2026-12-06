"""M1: Recipe signal ingestion, variable-length batch packing, and safe dirty-input fallback."""

from .contracts import (
    DISH_IDENTITY_POLICY,
    DishIdentityReport,
    DishMergeRecord,
    IngredientSignal,
    PreparedRecipeSignal,
    RawRecipeInput,
    SignalBatch,
)
from .service import RecipeSignalPrepService

__all__ = [
    "DISH_IDENTITY_POLICY",
    "DishIdentityReport",
    "DishMergeRecord",
    "IngredientSignal",
    "PreparedRecipeSignal",
    "RawRecipeInput",
    "RecipeSignalPrepService",
    "SignalBatch",
]
