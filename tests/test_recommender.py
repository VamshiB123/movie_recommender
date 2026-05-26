from movie_recommender.data import load_sample_movies
from movie_recommender.recommender import MovieRecommender


def build_sample_model():
    movies_df = load_sample_movies()
    return MovieRecommender.build(movies_df)


def test_autocomplete_handles_partial_title():
    model = build_sample_model()
    suggestions = model.autocomplete("batman")
    assert "Batman Begins" in suggestions


def test_recommend_returns_similar_superhero_movie():
    model = build_sample_model()
    results = model.recommend("The Dark Knight", top_k=5)
    titles = [item["title"] for item in results]
    assert "Batman Begins" in titles or "The Batman" in titles


def test_discover_returns_space_movie_for_space_query():
    model = build_sample_model()
    results = model.discover("emotional space exploration and black holes", top_k=3)
    assert results[0]["title"] == "Interstellar"
