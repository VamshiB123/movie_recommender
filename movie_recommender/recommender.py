from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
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
        summary_vectorizer: TfidfVectorizer,
        summary_matrix,
        svd: Optional[TruncatedSVD] = None,
        semantic_matrix: Optional[np.ndarray] = None,
        semantic_normalizer: Optional[Normalizer] = None,
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.vectorizer = vectorizer
        self.matrix = matrix
        self.summary_vectorizer = summary_vectorizer
        self.summary_matrix = summary_matrix
        self.svd = svd
        self.semantic_matrix = semantic_matrix
        self.semantic_normalizer = semantic_normalizer
        self.title_to_index = {
            title.lower(): idx for idx, title in enumerate(self.dataframe["title"].tolist())
        }
        self.genre_sets = [self._to_set(values) for values in self.dataframe["genres"]]
        self.keyword_sets = [self._to_set(values) for values in self.dataframe["keywords"]]
        self.cast_sets = [self._to_set(values) for values in self.dataframe["cast"]]
        self.director_sets = [self._to_set(values) for values in self.dataframe["directors"]]
        self.company_sets = [
            self._to_set(values) for values in self.dataframe["production_companies"]
        ]
        self.summary_lengths = self.dataframe["summary_content"].str.split().map(len).to_numpy()
        self.review_signal, self.popularity_signal, self.freshness_signal = self._build_quality_signals()

    @classmethod
    def build(cls, dataframe: pd.DataFrame) -> "MovieRecommender":
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_features=25000,
            sublinear_tf=True,
        )
        summary_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_features=18000,
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(dataframe["content"])
        summary_matrix = summary_vectorizer.fit_transform(dataframe["summary_content"])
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
            summary_vectorizer=summary_vectorizer,
            summary_matrix=summary_matrix,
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
            summary_vectorizer=payload["summary_vectorizer"],
            summary_matrix=payload["summary_matrix"],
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
                "summary_vectorizer": self.summary_vectorizer,
                "summary_matrix": self.summary_matrix,
                "svd": self.svd,
                "semantic_matrix": self.semantic_matrix,
                "semantic_normalizer": self.semantic_normalizer,
            },
            path,
        )

    @staticmethod
    def _to_set(values) -> set[str]:
        return {str(value).strip().lower() for value in values if str(value).strip()}

    def _build_quality_signals(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vote_counts = self.dataframe["vote_count"].astype(float)
        vote_averages = self.dataframe["vote_average"].astype(float)
        popularity = self.dataframe["popularity"].astype(float)
        release_year = self.dataframe["release_year"].astype(float)
        summary_lengths = self.summary_lengths.astype(float)

        threshold = max(vote_counts.quantile(0.6), 1.0)
        average_rating = max(vote_averages.mean(), 1.0)
        weighted_rating = (
            (vote_counts / (vote_counts + threshold) * vote_averages)
            + (threshold / (vote_counts + threshold) * average_rating)
        )
        normalized_weighted = self._normalize(weighted_rating.to_numpy())
        normalized_vote_count = self._normalize(vote_counts.to_numpy())
        normalized_vote_average = self._normalize(vote_averages.to_numpy())
        normalized_popularity = self._normalize(popularity.to_numpy())
        normalized_freshness = self._normalize(release_year.to_numpy())
        normalized_summary_length = self._normalize(summary_lengths)

        review_signal = (
            0.55 * normalized_weighted
            + 0.20 * normalized_vote_count
            + 0.15 * normalized_vote_average
            + 0.10 * normalized_summary_length
        )
        popularity_signal = 0.7 * normalized_popularity + 0.3 * normalized_vote_count
        freshness_signal = normalized_freshness
        return review_signal, popularity_signal, freshness_signal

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
        return difflib.get_close_matches(
            query,
            self.dataframe["title"].tolist(),
            n=limit,
            cutoff=0.4,
        )

    def movie_details(self, title: str) -> Optional[dict]:
        resolved = self.resolve_title(title)
        if not resolved:
            return None
        idx = self.title_to_index[resolved.lower()]
        row = self.dataframe.iloc[idx]
        return self._serialize_row(
            row=row,
            score=1.0,
            similarity=1.0,
            score_breakdown={
                "summary_match": 1.0,
                "metadata_match": 1.0,
                "semantic_match": 1.0,
                "relationship_match": 1.0,
                "review_signal": float(self.review_signal[idx]),
            },
            reasons=self._quality_reasons(idx),
        )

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

    @staticmethod
    def _set_overlap(left: set[str], right: set[str]) -> float:
        if not left or not right:
            return 0.0
        union = left | right
        if not union:
            return 0.0
        return len(left & right) / len(union)

    def _relationship_signal(self, source_idx: int) -> np.ndarray:
        source_genres = self.genre_sets[source_idx]
        source_keywords = self.keyword_sets[source_idx]
        source_cast = self.cast_sets[source_idx]
        source_directors = self.director_sets[source_idx]
        source_companies = self.company_sets[source_idx]
        scores = np.zeros(len(self.dataframe), dtype=float)
        for idx in range(len(self.dataframe)):
            genre_overlap = self._set_overlap(source_genres, self.genre_sets[idx])
            keyword_overlap = self._set_overlap(source_keywords, self.keyword_sets[idx])
            cast_overlap = self._set_overlap(source_cast, self.cast_sets[idx])
            director_overlap = 1.0 if source_directors & self.director_sets[idx] else 0.0
            company_overlap = self._set_overlap(source_companies, self.company_sets[idx])
            scores[idx] = (
                0.32 * genre_overlap
                + 0.24 * keyword_overlap
                + 0.16 * cast_overlap
                + 0.18 * director_overlap
                + 0.10 * company_overlap
            )
        return scores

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
        metadata_scores = linear_kernel(self.matrix[idx : idx + 1], self.matrix).flatten()
        summary_scores = linear_kernel(
            self.summary_matrix[idx : idx + 1], self.summary_matrix
        ).flatten()
        semantic_scores = self._semantic_similarity_from_index(idx)
        relationship_scores = self._relationship_signal(idx)

        combined_similarity = (
            0.34 * metadata_scores
            + 0.26 * summary_scores
            + 0.16 * semantic_scores
            + 0.24 * relationship_scores
        )

        candidates = self.dataframe.copy()
        candidates["metadata_similarity"] = metadata_scores
        candidates["summary_similarity"] = summary_scores
        candidates["semantic_similarity"] = semantic_scores
        candidates["relationship_similarity"] = relationship_scores
        candidates["similarity"] = combined_similarity
        candidates["review_signal"] = self.review_signal
        candidates["popularity_signal"] = self.popularity_signal
        candidates["freshness_signal"] = self.freshness_signal
        candidates["score"] = (
            0.78 * candidates["similarity"]
            + 0.16 * candidates["review_signal"]
            + 0.04 * candidates["popularity_signal"]
            + 0.02 * candidates["freshness_signal"]
        )
        candidates = candidates[candidates.index != idx]
        candidates = self._apply_filters(
            candidates,
            genre=genre,
            min_year=min_year,
            max_year=max_year,
            min_rating=min_rating,
        )
        ranked = candidates.sort_values(
            ["score", "review_signal", "vote_average", "popularity"],
            ascending=False,
        ).head(top_k)
        return [
            self._serialize_row(
                row=row,
                score=row["score"],
                similarity=row["similarity"],
                score_breakdown={
                    "summary_match": row["summary_similarity"],
                    "metadata_match": row["metadata_similarity"],
                    "semantic_match": row["semantic_similarity"],
                    "relationship_match": row["relationship_similarity"],
                    "review_signal": row["review_signal"],
                },
                reasons=self._recommendation_reasons(idx, row),
            )
            for _, row in ranked.iterrows()
        ]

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
        normalized_query = build_query_content(query)
        query_vector = self.vectorizer.transform([normalized_query])
        summary_query_vector = self.summary_vectorizer.transform([normalized_query])
        metadata_scores = linear_kernel(query_vector, self.matrix).flatten()
        summary_scores = linear_kernel(summary_query_vector, self.summary_matrix).flatten()
        semantic_scores = self._semantic_similarity_from_query(query_vector)

        combined_similarity = (
            0.26 * metadata_scores + 0.42 * summary_scores + 0.32 * semantic_scores
        )

        candidates = self.dataframe.copy()
        candidates["metadata_similarity"] = metadata_scores
        candidates["summary_similarity"] = summary_scores
        candidates["semantic_similarity"] = semantic_scores
        candidates["similarity"] = combined_similarity
        candidates["review_signal"] = self.review_signal
        candidates["popularity_signal"] = self.popularity_signal
        candidates["freshness_signal"] = self.freshness_signal
        candidates["score"] = (
            0.80 * candidates["similarity"]
            + 0.14 * candidates["review_signal"]
            + 0.04 * candidates["popularity_signal"]
            + 0.02 * candidates["freshness_signal"]
        )
        candidates = self._apply_filters(
            candidates,
            genre=genre,
            min_year=min_year,
            max_year=max_year,
            min_rating=min_rating,
        )
        ranked = candidates.sort_values(
            ["score", "review_signal", "vote_average", "popularity"],
            ascending=False,
        ).head(top_k)
        return [
            self._serialize_row(
                row=row,
                score=row["score"],
                similarity=row["similarity"],
                score_breakdown={
                    "summary_match": row["summary_similarity"],
                    "metadata_match": row["metadata_similarity"],
                    "semantic_match": row["semantic_similarity"],
                    "relationship_match": 0.0,
                    "review_signal": row["review_signal"],
                },
                reasons=self._discovery_reasons(query, row),
            )
            for _, row in ranked.iterrows()
        ]

    def _recommendation_reasons(self, source_idx: int, row: pd.Series) -> list[str]:
        reasons = []
        candidate_idx = int(row.name)
        shared_genres = sorted(self.genre_sets[source_idx] & self.genre_sets[candidate_idx])
        shared_directors = sorted(
            self.director_sets[source_idx] & self.director_sets[candidate_idx]
        )
        shared_cast = sorted(self.cast_sets[source_idx] & self.cast_sets[candidate_idx])
        shared_keywords = sorted(
            self.keyword_sets[source_idx] & self.keyword_sets[candidate_idx]
        )

        if row.get("summary_similarity", 0.0) >= 0.20:
            reasons.append("Very similar story summary and tone")
        if shared_genres:
            reasons.append("Shared genres: " + ", ".join(item.title() for item in shared_genres[:3]))
        if shared_directors:
            reasons.append(
                "Same director: " + ", ".join(item.title() for item in shared_directors[:2])
            )
        if shared_cast:
            reasons.append("Shared cast: " + ", ".join(item.title() for item in shared_cast[:2]))
        if shared_keywords:
            reasons.append(
                "Common themes: " + ", ".join(item.replace("_", " ").title() for item in shared_keywords[:3])
            )
        reasons.extend(self._quality_reasons(candidate_idx))
        return reasons[:5]

    def _discovery_reasons(self, query: str, row: pd.Series) -> list[str]:
        reasons = []
        lowered_query = query.lower()
        if row.get("summary_similarity", 0.0) >= 0.18:
            reasons.append("Strong match to your description summary")
        if row.get("semantic_similarity", 0.0) >= 0.20:
            reasons.append("Semantic match on theme and mood")
        if "sci" in lowered_query and "Science Fiction" in row.get("genres", []):
            reasons.append("Matches your science fiction request")
        if "space" in lowered_query and "space" in row.get("overview", "").lower():
            reasons.append("Direct space-exploration story match")
        if "revenge" in lowered_query and "revenge" in row.get("overview", "").lower():
            reasons.append("Direct revenge-story match")
        reasons.extend(self._quality_reasons(int(row.name)))
        return reasons[:5]

    def _quality_reasons(self, idx: int) -> list[str]:
        reasons = []
        row = self.dataframe.iloc[idx]
        if row["vote_average"] >= 7.5:
            reasons.append(f"Strong TMDb rating: {row['vote_average']:.1f}/10")
        if row["vote_count"] >= self.dataframe["vote_count"].quantile(0.75):
            reasons.append("Backed by a high volume of user reviews")
        if self.review_signal[idx] >= 0.75:
            reasons.append("High review-confidence signal")
        return reasons

    @staticmethod
    def _serialize_row(
        row: pd.Series,
        score: float,
        similarity: float,
        score_breakdown: dict,
        reasons: list[str],
    ) -> dict:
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
            "score_breakdown": {
                key: round(float(value), 4) for key, value in score_breakdown.items()
            },
            "reasons": reasons,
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
