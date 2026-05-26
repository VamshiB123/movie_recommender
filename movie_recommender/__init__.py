"""Movie recommendation package."""

from .recommender import MovieRecommender
from .service import ensure_model

__all__ = ["MovieRecommender", "ensure_model"]
