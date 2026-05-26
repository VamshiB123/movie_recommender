from pathlib import Path

from .config import MODEL_PATH, MODEL_SOURCE_PATH
from .data import dataset_source_name, prepare_movies_dataframe
from .recommender import MovieRecommender


def ensure_model(force_rebuild: bool = False) -> tuple[MovieRecommender, str]:
    Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and not force_rebuild:
        source = (
            MODEL_SOURCE_PATH.read_text(encoding="utf-8").strip()
            if MODEL_SOURCE_PATH.exists()
            else dataset_source_name()
        )
        try:
            return MovieRecommender.load(MODEL_PATH), source
        except Exception:
            force_rebuild = True

    movies_df = prepare_movies_dataframe(force_download=force_rebuild)
    source = dataset_source_name()
    recommender = MovieRecommender.build(movies_df)
    recommender.save(MODEL_PATH)
    MODEL_SOURCE_PATH.write_text(source, encoding="utf-8")
    return recommender, source
