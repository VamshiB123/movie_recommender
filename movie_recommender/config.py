from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "movie_recommender.joblib"
MODEL_SOURCE_PATH = MODELS_DIR / "movie_recommender.source"
SAMPLE_DATA_PATH = DATA_DIR / "sample_movies.json"
MOVIES_CSV_PATH = DATA_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV_PATH = DATA_DIR / "tmdb_5000_credits.csv"

DATASET_URLS = {
    "movies": [
        "https://raw.githubusercontent.com/harshitcodes/tmdb_movie_data_analysis/master/tmdb-5000-movie-dataset/tmdb_5000_movies.csv",
    ],
    "credits": [
        "https://raw.githubusercontent.com/harshitcodes/tmdb_movie_data_analysis/master/tmdb-5000-movie-dataset/tmdb_5000_credits.csv",
    ],
}
