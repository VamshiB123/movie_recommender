import argparse
import json

import uvicorn

from .api import app
from .service import ensure_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Movie recommendation system CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Download data and build the model")
    build_parser.add_argument("--force", action="store_true", help="Force dataset download and model rebuild")

    recommend_parser = subparsers.add_parser("recommend", help="Recommend similar movies")
    recommend_parser.add_argument("title", help="Movie title to match")
    recommend_parser.add_argument("--top-k", type=int, default=10)
    recommend_parser.add_argument("--genre")
    recommend_parser.add_argument("--min-year", type=int)
    recommend_parser.add_argument("--max-year", type=int)
    recommend_parser.add_argument("--min-rating", type=float)

    discover_parser = subparsers.add_parser("discover", help="Recommend movies from a free-text prompt")
    discover_parser.add_argument("query", help="Free-text movie vibe query")
    discover_parser.add_argument("--top-k", type=int, default=10)
    discover_parser.add_argument("--genre")
    discover_parser.add_argument("--min-year", type=int)
    discover_parser.add_argument("--max-year", type=int)
    discover_parser.add_argument("--min-rating", type=float)

    serve_parser = subparsers.add_parser("serve-api", help="Run the FastAPI service")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "build":
        _, source = ensure_model(force_rebuild=args.force)
        print(f"Model built successfully using {source}.")
        return

    if args.command == "recommend":
        model, source = ensure_model()
        results = model.recommend(
            title=args.title,
            top_k=args.top_k,
            genre=args.genre,
            min_year=args.min_year,
            max_year=args.max_year,
            min_rating=args.min_rating,
        )
        print(json.dumps({"dataset": source, "results": results}, indent=2))
        return

    if args.command == "discover":
        model, source = ensure_model()
        results = model.discover(
            query=args.query,
            top_k=args.top_k,
            genre=args.genre,
            min_year=args.min_year,
            max_year=args.max_year,
            min_rating=args.min_rating,
        )
        print(json.dumps({"dataset": source, "results": results}, indent=2))
        return

    if args.command == "serve-api":
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
