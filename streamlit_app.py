import streamlit as st

from movie_recommender.service import ensure_model

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

st.markdown(
    """
    <style>
      .stApp {
        background:
          radial-gradient(circle at top left, rgba(255, 210, 140, 0.28), transparent 24%),
          radial-gradient(circle at top right, rgba(255, 120, 90, 0.18), transparent 26%),
          linear-gradient(180deg, #fff7ef 0%, #fffdf9 45%, #fff3df 100%);
      }
      .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
      }
      .hero {
        padding: 1.6rem 1.8rem;
        border-radius: 24px;
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid rgba(180, 100, 60, 0.15);
        box-shadow: 0 18px 45px rgba(142, 92, 56, 0.08);
      }
      .card {
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid rgba(180, 100, 60, 0.12);
        border-radius: 20px;
        padding: 1rem 1.1rem;
        box-shadow: 0 12px 30px rgba(142, 92, 56, 0.06);
        margin-bottom: 1rem;
      }
      .eyebrow {
        color: #a4512b;
        font-size: 0.9rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
      }
      .title {
        color: #20110a;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
      }
      .subtle {
        color: #684939;
        font-size: 1.02rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return ensure_model()


def render_result(movie: dict) -> None:
    genres = ", ".join(movie["genres"]) if movie["genres"] else "Unknown"
    cast = ", ".join(movie["cast"][:3]) if movie["cast"] else "Unknown"
    directors = ", ".join(movie["directors"]) if movie["directors"] else "Unknown"
    st.markdown(
        f"""
        <div class="card">
          <h3 style="margin-bottom:0.35rem;">{movie["title"]} <span style="color:#8a5a45;">({movie["release_year"]})</span></h3>
          <p style="margin:0 0 0.5rem 0;color:#7b4e38;">
            Match score: <strong>{movie["score"]:.2f}</strong> | Similarity: <strong>{movie["similarity"]:.2f}</strong> | Rating: <strong>{movie["vote_average"]:.1f}</strong>
          </p>
          <p style="margin:0 0 0.45rem 0;"><strong>Genres:</strong> {genres}</p>
          <p style="margin:0 0 0.45rem 0;"><strong>Director:</strong> {directors}</p>
          <p style="margin:0 0 0.45rem 0;"><strong>Cast:</strong> {cast}</p>
          <p style="margin:0;">{movie["overview"]}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


model, source = load_model()
all_genres = sorted({genre for genres in model.dataframe["genres"] for genre in genres})
years = model.dataframe["release_year"].astype(int)
min_year_value = int(years[years > 0].min()) if (years > 0).any() else 1900
max_year_value = int(years.max()) if not years.empty else 2025

st.markdown(
    f"""
    <div class="hero">
      <div class="eyebrow">NLP + Cosine Similarity</div>
      <div class="title">Movie Recommendation System</div>
      <div class="subtle">
        Built on rich movie metadata, TF-IDF feature extraction, stemming, and cosine similarity.
        Current dataset source: <strong>{source}</strong>.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Filters")
    top_k = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)
    selected_genre = st.selectbox("Genre", ["Any"] + all_genres)
    min_rating = st.slider("Minimum rating", min_value=0.0, max_value=10.0, value=6.0, step=0.5)
    year_range = st.slider("Release year range", min_year_value, max_year_value, (min_year_value, max_year_value))

genre = None if selected_genre == "Any" else selected_genre

tab1, tab2 = st.tabs(["Similar Movies", "Discover by Vibe"])

with tab1:
    st.subheader("Find movies like a title you already love")
    movie_query = st.text_input("Movie title", placeholder="Try: The Dark Knight")
    if movie_query:
        suggestions = model.autocomplete(movie_query)
        if suggestions:
            st.caption("Suggestions: " + ", ".join(suggestions[:5]))
    if st.button("Recommend", type="primary", use_container_width=True):
        if not movie_query.strip():
            st.warning("Enter a movie title to get recommendations.")
        else:
            try:
                results = model.recommend(
                    title=movie_query,
                    top_k=top_k,
                    genre=genre,
                    min_year=year_range[0],
                    max_year=year_range[1],
                    min_rating=min_rating,
                )
                if results:
                    for movie in results:
                        render_result(movie)
                else:
                    st.info("No results matched the current filter combination.")
            except ValueError as error:
                st.error(str(error))

with tab2:
    st.subheader("Describe the kind of movie experience you want")
    vibe_query = st.text_area(
        "Movie vibe",
        placeholder="Examples: emotional space exploration, smart sci-fi mind-bender, stylish revenge thriller",
        height=120,
    )
    if st.button("Discover", use_container_width=True):
        if not vibe_query.strip():
            st.warning("Describe a theme, mood, or plot idea first.")
        else:
            results = model.discover(
                query=vibe_query,
                top_k=top_k,
                genre=genre,
                min_year=year_range[0],
                max_year=year_range[1],
                min_rating=min_rating,
            )
            if results:
                for movie in results:
                    render_result(movie)
            else:
                st.info("No results matched the current filter combination.")
