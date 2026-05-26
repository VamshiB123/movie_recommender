from functools import lru_cache
from typing import Optional

from fastapi import FastAPI, HTTPException, Query

from .service import ensure_model


@lru_cache(maxsize=1)
def get_model():
    return ensure_model()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Movie Recommendation System",
        description="Content-based movie recommendations powered by NLP and cosine similarity.",
        version="0.1.0",
    )

    @app.get("/health")
    def health():
        _, source = get_model()
        return {"status": "ok", "dataset": source}

    @app.get("/movies/search")
    def search_movies(query: str = Query(..., min_length=1), limit: int = Query(8, ge=1, le=20)):
        model, _ = get_model()
        return {"results": model.autocomplete(query, limit=limit)}

    @app.get("/movies/details")
    def movie_details(title: str = Query(..., min_length=1)):
        model, _ = get_model()
        details = model.movie_details(title)
        if not details:
            raise HTTPException(status_code=404, detail=f"Movie '{title}' was not found.")
        return details

    @app.get("/recommend")
    def recommend(
        title: str = Query(..., min_length=1),
        top_k: int = Query(10, ge=1, le=20),
        genre: Optional[str] = None,
        min_year: Optional[int] = Query(None, ge=1900, le=2100),
        max_year: Optional[int] = Query(None, ge=1900, le=2100),
        min_rating: Optional[float] = Query(None, ge=0, le=10),
    ):
        model, source = get_model()
        try:
            results = model.recommend(
                title=title,
                top_k=top_k,
                genre=genre,
                min_year=min_year,
                max_year=max_year,
                min_rating=min_rating,
            )
        except ValueError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return {"input_title": model.resolve_title(title), "dataset": source, "results": results}

    @app.get("/discover")
    def discover(
        query: str = Query(..., min_length=2),
        top_k: int = Query(10, ge=1, le=20),
        genre: Optional[str] = None,
        min_year: Optional[int] = Query(None, ge=1900, le=2100),
        max_year: Optional[int] = Query(None, ge=1900, le=2100),
        min_rating: Optional[float] = Query(None, ge=0, le=10),
    ):
        model, source = get_model()
        try:
            results = model.discover(
                query=query,
                top_k=top_k,
                genre=genre,
                min_year=min_year,
                max_year=max_year,
                min_rating=min_rating,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"query": query, "dataset": source, "results": results}

    return app


app = create_app()
