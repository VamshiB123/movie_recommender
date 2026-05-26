from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer

from .data import build_query_content


@dataclass
class Recommendation:
    title: str
    score: float
    similarity: float
    release_year: int
    genres: list[str]
    vote_average: float
    overview: str


class MovieRecommender:
    def __init__(
        self,
        dataframe: pd.DataFrame,
        vectorizer: TfidfVectorizer,
        matrix,
        svd: Optional[TruncatedSVD] = None,
        semantic_matrix: Optional[np.ndarray] = None,
        semantic_normalizer: Optional[Normalizer] = None,
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.vectorizer = vectorizer
        self.matrix = matrix
        self.svd = svd
        self.semantic_matrix = semantic_matrix
        self.semantic_normalizer = semantic_normalizer
        self.title_to_index = {
            title.lower(): idx for idx, title in enumerate(self.dataframe["title"].tolist())
        }
        self.quality_scores = self._build_quality_scores()

    @classmethod
    def build(cls, dataframe: pd.DataFrame) -> "MovieRecommender":
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_features=25000,
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(dataframe["content"])
        svd = None
        semantic_matrix = None
        semantic_normalizer = None
        if matrix.shape[0] > 2 and matrix.shape[1] > 2:
            components = max(2, min(300, matrix.shape[0] - 1, matrix.shape[1] - 1))
            svd = TruncatedSVD(n_components=components, random_state=42)
            semantic_normalizer = Normalizer(copy=False)
            semantic_matrix = semantic_normalizer.fit_transform(svd.fit_transform(matrix))
        return cls(
            dataframe=dataframe,
            vectorizer=vectorizer,
            matrix=matrix,
            svd=svd,
            semantic_matrix=semantic_matrix,
            semantic_normalizer=semantic_normalizer,
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "MovieRecommender":
        payload = joblib.load(path)
        return cls(
            dataframe=payload["dataframe"],
            vectorizer=payload["vectorizer"],
            matrix=payload["matrix"],
            svd=payload.get("svd"),
            semantic_matrix=payload.get("semantic_matrix"),
            semantic_normalizer=payload.get("semantic_normalizer"),
        )

    def save(self, path: Union[str, Path]) -> None:
        joblib.dump(
            {
                "dataframe": self.dataframe,
                "vectorizer": self.vectorizer,
                "matrix": self.matrix,
                "svd": self.svd,
                "semantic_matrix": self.semantic_matrix,
                "semantic_normalizer": self.semantic_normalizer,
            },
            path,
        )

    def _build_quality_scores(self) -> np.ndarray:
        vote_counts = self.dataframe["vote_count"].astype(float)
        vote_averages = self.dataframe["vote_average"].astype(float)
        popularity = self.dataframe["popularity"].astype(float)
        threshold = max(vote_counts.quantile(0.6), 1.0)
        average_rating = max(vote_averages.mean(), 1.0)
        weighted_rating = (
            (vote_counts / (vote_counts + threshold) * vote_averages)
            + (threshold / (vote_counts + threshold) * average_rating)
        )
        normalized_weighted = self._normalize(weighted_rating.to_numpy())
        normalized_popularity = self._normalize(popularity.to_numpy())
        return 0.75 * normalized_weighted + 0.25 * normalized_popularity

    @staticmethod
    def _normalize(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        if np.isclose(minimum, maximum):
            return np.ones_like(values, dtype=float)
        return (values - minimum) / (maximum - minimum)

    def _closest_title(self, title: str) -> Optional[str]:
        candidates = difflib.get_close_matches(
            title.lower(), self.title_to_index.keys(), n=1, cutoff=0.5
        )
        return candidates[0] if candidates else None

    def _apply_filters(
        self,
        frame: pd.DataFrame,
        genre: Optional[str] = None,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        min_rating: Optional[float] = None,
    ) -> pd.DataFrame:
        filtered = frame.copy()
        if genre:
            filtered = filtered[
                filtered["genres"].apply(lambda genres: genre.lower() in {g.lower() for g in genres})
            ]
        if min_year is not None:
            filtered = filtered[filtered["release_year"] >= min_year]
        if max_year is not None:
            filtered = filtered[filtered["release_year"] <= max_year]
        if min_rating is not None:
            filtered = filtered[filtered["vote_average"] >= min_rating]
        return filtered

    def autocomplete(self, query: str, limit: int = 8) -> list[str]:
        query = query.strip().lower()
        if not query:
            return self.dataframe["title"].head(limit).tolist()
        starts_with = self.dataframe[self.dataframe["search_title"].str.startswith(query)]
        contains = self.dataframe[
            self.dataframe["search_title"].str.contains(query, regex=False)
        ]
        combined = pd.concat([starts_with, contains]).drop_duplicates(subset=["title"])
        titles = combined["title"].head(limit).tolist()
        if titles:
            return titles
        return difflib.get_close_matches(query, self.dataframe["title"].tolist(), n=limit, cutoff=0.4)

    def movie_details(self, title: str) -> Optional[dict]:
        resolved = self.resolve_title(title)
        if not resolved:
            return None
        row = self.dataframe.iloc[self.title_to_index[resolved.lower()]]
        return self._serialize_row(row, score=1.0, similarity=1.0)

    def resolve_title(self, title: str) -> Optional[str]:
        if not title:
            return None
        normalized = title.strip().lower()
        if normalized in self.title_to_index:
            return self.dataframe.iloc[self.title_to_index[normalized]]["title"]
        closest = self._closest_title(normalized)
        if closest:
            return self.dataframe.iloc[self.title_to_index[closest]]["title"]
        return None

    def recommend(
        self,
        title: str,
        top_k: int = 10,
        genre: Optional[str] = None,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        min_rating: Optional[float] = None,
    ) -> list[dict]:
        resolved = self.resolve_title(title)
        if not resolved:
            raise ValueError(f"Movie '{title}' was not found.")

        idx = self.title_to_index[resolved.lower()]
        cosine_scores = linear_kernel(self.matrix[idx : idx + 1], self.matrix).flatten()
        semantic_scores = self._semantic_similarity_from_index(idx)
        combined_similarity = 0.72 * cosine_scores + 0.28 * semantic_scores
        candidates = self.dataframe.copy()
        candidates["similarity"] = combined_similarity
        candidates["quality_score"] = self.quality_scores
        candidates["score"] = 0.82 * candidates["similarity"] + 0.18 * candidates["quality_score"]
        candidates = candidates[candidates.index != idx]
        candidates = self._apply_filters(
            candidates,
            genre=genre,
            min_year=min_year,
            max_year=max_year,
            min_rating=min_rating,
        )
        ranked = candidates.sort_values(["score", "vote_average", "popularity"], ascending=False).head(top_k)
        return [self._serialize_row(row, row["score"], row["similarity"]) for _, row in ranked.iterrows()]

    def discover(
        self,
        query: str,
        top_k: int = 10,
        genre: Optional[str] = None,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        min_rating: Optional[float] = None,
    ) -> list[dict]:
        if not query.strip():
            raise ValueError("A discovery query is required.")
        query_vector = self.vectorizer.transform([build_query_content(query)])
        cosine_scores = linear_kernel(query_vector, self.matrix).flatten()
        semantic_scores = self._semantic_similarity_from_query(query_vector)
        combined_similarity = 0.35 * cosine_scores + 0.65 * semantic_scores
        candidates = self.dataframe.copy()
        candidates["similarity"] = combined_similarity
        candidates["quality_score"] = self.quality_scores
        candidates["score"] = 0.95 * candidates["similarity"] + 0.05 * candidates["quality_score"]
        candidates = self._apply_filters(
            candidates,
            genre=genre,
            min_year=min_year,
            max_year=max_year,
            min_rating=min_rating,
        )
        ranked = candidates.sort_values(["score", "vote_average", "popularity"], ascending=False).head(top_k)
        return [self._serialize_row(row, row["score"], row["similarity"]) for _, row in ranked.iterrows()]

    @staticmethod
    def _serialize_row(row: pd.Series, score: float, similarity: float) -> dict:
        return {
            "title": row["title"],
            "score": round(float(score), 4),
            "similarity": round(float(similarity), 4),
            "release_year": int(row.get("release_year", 0)),
            "runtime": int(row.get("runtime", 0)),
            "vote_average": round(float(row.get("vote_average", 0.0)), 2),
            "vote_count": int(row.get("vote_count", 0)),
            "popularity": round(float(row.get("popularity", 0.0)), 2),
            "genres": row.get("genres", []),
            "directors": row.get("directors", []),
            "cast": row.get("cast", []),
            "overview": row.get("overview", ""),
            "tagline": row.get("tagline", ""),
        }

    def _semantic_similarity_from_index(self, idx: int) -> np.ndarray:
        if self.semantic_matrix is None:
            return np.zeros(self.matrix.shape[0], dtype=float)
        return np.dot(self.semantic_matrix[idx], self.semantic_matrix.T)

    def _semantic_similarity_from_query(self, query_vector) -> np.ndarray:
        if self.svd is None or self.semantic_matrix is None or self.semantic_normalizer is None:
            return np.zeros(self.matrix.shape[0], dtype=float)
        query_semantic = self.semantic_normalizer.transform(self.svd.transform(query_vector))
        return np.dot(query_semantic, self.semantic_matrix.T).flatten()
