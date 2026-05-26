import ast
import json
import re
import urllib.request
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from nltk.stem import PorterStemmer

from .config import CREDITS_CSV_PATH, DATASET_URLS, MOVIES_CSV_PATH, SAMPLE_DATA_PATH

STEMMER = PorterStemmer()
GENRE_ALIASES = {
    "sci fi": "science_fiction",
    "scifi": "science_fiction",
    "science fiction": "science_fiction",
    "rom com": "romance_comedy",
    "super hero": "superhero",
}


def _safe_literal_eval(value):
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return value
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


def _extract_names(value, limit: Optional[int] = None, field: str = "name") -> list[str]:
    items = _safe_literal_eval(value)
    names = []
    for item in items:
        if isinstance(item, dict) and item.get(field):
            names.append(str(item[field]))
        if limit and len(names) >= limit:
            break
    return names


def _extract_directors(value) -> list[str]:
    items = _safe_literal_eval(value)
    return [
        str(item["name"])
        for item in items
        if isinstance(item, dict) and item.get("job") == "Director" and item.get("name")
    ]


def normalize_text(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", str(text).lower())
    words = [STEMMER.stem(word) for word in text.split() if word.strip()]
    return " ".join(words)


def normalize_token(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", str(text).lower())
    return "_".join(part for part in text.split() if part.strip())


def build_query_content(query: str) -> str:
    normalized = normalize_text(query)
    words = [word for word in normalized.split() if word.strip()]
    phrase_tokens = []
    for size in (1, 2, 3):
        for index in range(len(words) - size + 1):
            phrase_tokens.append("_".join(words[index : index + size]))

    alias_tokens = []
    lowered_query = re.sub(r"[^a-zA-Z0-9\s]", " ", str(query).lower())
    for alias, replacement in GENRE_ALIASES.items():
        if alias in lowered_query:
            alias_tokens.append(replacement)

    return " ".join(part for part in [normalized, *phrase_tokens, *alias_tokens] if part)


def _weighted_tokens(values: Iterable[str], weight: int) -> list[str]:
    tokens = [normalize_token(value) for value in values if str(value).strip()]
    return tokens * max(weight, 1)


def _build_content(row: pd.Series) -> str:
    text_parts = [row.get("summary_content", "")]
    entity_parts = []
    entity_parts.extend(_weighted_tokens(row.get("genres", []), 4))
    entity_parts.extend(_weighted_tokens(row.get("keywords", []), 3))
    entity_parts.extend(_weighted_tokens(row.get("cast", []), 2))
    entity_parts.extend(_weighted_tokens(row.get("directors", []), 3))
    entity_parts.extend(_weighted_tokens(row.get("production_companies", []), 2))
    entity_parts.extend(_weighted_tokens(row.get("spoken_languages", []), 1))

    if row.get("original_language"):
        entity_parts.append(f"language_{normalize_token(row['original_language'])}")
    if row.get("release_year"):
        entity_parts.append(f"year_{int(row['release_year'])}")
        entity_parts.append(f"decade_{int(row['release_year']) // 10 * 10}")

    return " ".join(part for part in [*text_parts, *entity_parts] if part)


def download_tmdb_dataset(force: bool = False) -> bool:
    MOVIES_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MOVIES_CSV_PATH.exists() and CREDITS_CSV_PATH.exists() and not force:
        return True

    for label, target_path in (("movies", MOVIES_CSV_PATH), ("credits", CREDITS_CSV_PATH)):
        if target_path.exists() and not force:
            continue
        downloaded = False
        for url in DATASET_URLS[label]:
            try:
                urllib.request.urlretrieve(url, target_path)
                downloaded = True
                break
            except Exception:
                continue
        if not downloaded:
            if MOVIES_CSV_PATH.exists() and CREDITS_CSV_PATH.exists():
                return True
            return False
    return True


def load_sample_movies() -> pd.DataFrame:
    with SAMPLE_DATA_PATH.open("r", encoding="utf-8") as file:
        sample_rows = json.load(file)
    return _canonicalize_dataframe(pd.DataFrame(sample_rows))


def _canonicalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {
        "movie_id": "movie_id",
        "title": "title",
        "overview": "overview",
        "tagline": "tagline",
        "genres": "genres",
        "keywords": "keywords",
        "cast": "cast",
        "directors": "directors",
        "production_companies": "production_companies",
        "spoken_languages": "spoken_languages",
        "release_year": "release_year",
        "runtime": "runtime",
        "popularity": "popularity",
        "vote_average": "vote_average",
        "vote_count": "vote_count",
        "original_language": "original_language",
    }
    for column in required_columns:
        if column not in df.columns:
            if column in {
                "genres",
                "keywords",
                "cast",
                "directors",
                "production_companies",
                "spoken_languages",
            }:
                df[column] = [[] for _ in range(len(df))]
            else:
                df[column] = None

    df = df[list(required_columns.keys())].copy()
    df["title"] = df["title"].fillna("").astype(str)
    df = df[df["title"].str.strip().astype(bool)].drop_duplicates(subset=["title"], keep="first")
    for list_column in [
        "genres",
        "keywords",
        "cast",
        "directors",
        "production_companies",
        "spoken_languages",
    ]:
        df[list_column] = df[list_column].apply(
            lambda values: values if isinstance(values, list) else []
        )
    for numeric_column in ["release_year", "runtime", "popularity", "vote_average", "vote_count"]:
        df[numeric_column] = pd.to_numeric(df[numeric_column], errors="coerce").fillna(0)

    df["summary_content"] = (
        df["overview"].fillna("").astype(str) + " " + df["tagline"].fillna("").astype(str)
    ).map(normalize_text)
    df["content"] = df.apply(_build_content, axis=1)
    df["search_title"] = df["title"].str.lower()
    return df.reset_index(drop=True)


def load_tmdb_movies() -> pd.DataFrame:
    movies_df = pd.read_csv(MOVIES_CSV_PATH)
    credits_df = pd.read_csv(CREDITS_CSV_PATH)
    credits_df = credits_df.rename(columns={"movie_id": "id"})
    merged = movies_df.merge(credits_df[["id", "cast", "crew"]], on="id", how="left")

    canonical = pd.DataFrame(
        {
            "movie_id": merged["id"],
            "title": merged["title"],
            "overview": merged["overview"].fillna(""),
            "tagline": merged["tagline"].fillna(""),
            "genres": merged["genres"].apply(lambda value: _extract_names(value, field="name")),
            "keywords": merged["keywords"].apply(lambda value: _extract_names(value, field="name")),
            "cast": merged["cast"].apply(lambda value: _extract_names(value, limit=5, field="name")),
            "directors": merged["crew"].apply(_extract_directors),
            "production_companies": merged["production_companies"].apply(
                lambda value: _extract_names(value, limit=3, field="name")
            ),
            "spoken_languages": merged["spoken_languages"].apply(
                lambda value: _extract_names(value, limit=3, field="name")
            ),
            "release_year": pd.to_datetime(
                merged["release_date"], errors="coerce"
            ).dt.year.fillna(0),
            "runtime": merged["runtime"],
            "popularity": merged["popularity"],
            "vote_average": merged["vote_average"],
            "vote_count": merged["vote_count"],
            "original_language": merged["original_language"].fillna(""),
        }
    )
    canonical = canonical[canonical["overview"].astype(str).str.strip().astype(bool)]
    return _canonicalize_dataframe(canonical)


def prepare_movies_dataframe(force_download: bool = False) -> pd.DataFrame:
    if download_tmdb_dataset(force=force_download):
        return load_tmdb_movies()
    return load_sample_movies()


def dataset_source_name() -> str:
    if Path(MOVIES_CSV_PATH).exists() and Path(CREDITS_CSV_PATH).exists():
        return "TMDb 5000 dataset"
    return "built-in sample dataset"
