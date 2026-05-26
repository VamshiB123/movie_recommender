# Movie Recommendation System

A production-ready content-based movie recommendation system built with NLP, TF-IDF feature extraction, and cosine similarity. It uses rich movie metadata from the TMDb 5000 dataset when available and falls back to a built-in sample dataset so the project still runs out of the box.

## Highlights

- Content-based recommendations using plot summaries, genres, keywords, cast, directors, languages, and production companies
- NLP preprocessing with stemming and token normalization
- Cosine similarity ranking with a quality-aware reranker using rating and popularity
- Free-text "discover by vibe" search in addition to title-to-title recommendations
- Streamlit app for demos
- FastAPI service for integration
- CLI for model building, recommendations, and API startup
- Tests covering autocomplete, recommendation quality, and free-text discovery

## Tech Stack

- Python
- pandas
- scikit-learn
- NLTK
- FastAPI
- Streamlit

## Project Structure

```text
movie_recommender/
├── data/
│   └── sample_movies.json
├── models/
├── movie_recommender/
│   ├── api.py
│   ├── cli.py
│   ├── config.py
│   ├── data.py
│   ├── recommender.py
│   └── service.py
├── tests/
│   └── test_recommender.py
├── pyproject.toml
├── requirements.txt
├── README.md
└── streamlit_app.py
```

## How It Works

1. The system downloads and merges the TMDb movies and credits CSV files.
2. It extracts and cleans metadata such as genres, keywords, cast, crew, language, and overview text.
3. It builds a weighted content document per movie.
4. `TfidfVectorizer` converts the content into sparse NLP features.
5. Cosine similarity finds semantically similar movies.
6. A secondary score blends similarity with vote quality and popularity for more useful rankings.

## Quick Start

### 1. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 2. Build the model

```bash
python3 -m movie_recommender.cli build
```

If TMDb CSV downloads are blocked, the app automatically falls back to the built-in sample dataset.

### 3. Run the Streamlit app

```bash
streamlit run streamlit_app.py
```

### 4. Run the API

```bash
python3 -m movie_recommender.cli serve-api
```

Then open `http://127.0.0.1:8000/docs` for the interactive Swagger UI.

## CLI Examples

Recommend movies similar to a title:

```bash
python3 -m movie_recommender.cli recommend "The Dark Knight" --top-k 8
```

Discover movies from a free-text vibe:

```bash
python3 -m movie_recommender.cli discover "stylish revenge thriller with a lone assassin" --top-k 8
```

Force a fresh dataset download and model rebuild:

```bash
python3 -m movie_recommender.cli build --force
```

## API Endpoints

- `GET /health`
- `GET /movies/search?query=batman`
- `GET /movies/details?title=Interstellar`
- `GET /recommend?title=Inception&top_k=10`
- `GET /discover?query=space%20exploration%20and%20time`

## Notes

- The best results come from the full TMDb 5000 dataset because it includes richer cast, crew, genre, and keyword metadata.
- The project is fully content-based, so it does not require user ratings history.
- The code is structured so a collaborative or hybrid recommender can be added later.
