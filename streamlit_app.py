import streamlit as st

from movie_recommender.service import ensure_model

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

st.markdown(
    """
    <style>
      .stApp {
        background:
          radial-gradient(circle at 12% 18%, rgba(255, 183, 107, 0.33), transparent 24%),
          radial-gradient(circle at 88% 10%, rgba(226, 92, 63, 0.18), transparent 22%),
          linear-gradient(180deg, #fff8ef 0%, #fff9f3 40%, #f8efe5 100%);
      }
      .block-container {
        max-width: 1240px;
        padding-top: 1.4rem;
        padding-bottom: 3rem;
      }
      .hero-shell {
        position: relative;
        overflow: hidden;
        padding: 1.8rem 1.9rem;
        border-radius: 28px;
        background: linear-gradient(135deg, rgba(35, 22, 15, 0.95), rgba(105, 50, 26, 0.92));
        color: #fff7ef;
        box-shadow: 0 22px 58px rgba(82, 46, 29, 0.18);
        margin-bottom: 1rem;
      }
      .hero-shell::after {
        content: "";
        position: absolute;
        width: 340px;
        height: 340px;
        right: -120px;
        top: -120px;
        background: radial-gradient(circle, rgba(255, 210, 156, 0.22), transparent 62%);
      }
      .eyebrow {
        font-size: 0.78rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: #ffc28f;
        font-weight: 700;
      }
      .hero-title {
        font-size: 3rem;
        line-height: 1;
        font-weight: 900;
        margin: 0.35rem 0 0.75rem 0;
      }
      .hero-copy {
        max-width: 760px;
        color: rgba(255, 247, 239, 0.88);
        font-size: 1rem;
      }
      .mini-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.9rem;
        margin-top: 1.35rem;
      }
      .mini-card {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 18px;
        padding: 0.85rem 0.95rem;
      }
      .mini-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: rgba(255, 226, 205, 0.7);
      }
      .mini-value {
        font-size: 1.35rem;
        font-weight: 800;
        margin-top: 0.22rem;
      }
      .source-card {
        background: rgba(255, 255, 255, 0.9);
        border: 1px solid rgba(124, 71, 45, 0.12);
        box-shadow: 0 16px 34px rgba(82, 46, 29, 0.08);
        border-radius: 24px;
        padding: 1.05rem 1.1rem;
        margin-bottom: 1rem;
      }
      .result-card {
        background: rgba(255, 255, 255, 0.96);
        border: 1px solid rgba(124, 71, 45, 0.12);
        box-shadow: 0 16px 34px rgba(82, 46, 29, 0.08);
        border-radius: 24px;
        padding: 1.15rem 1.15rem 0.95rem 1.15rem;
        margin-bottom: 1rem;
      }
      .result-head {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        align-items: flex-start;
      }
      .result-title {
        font-size: 1.45rem;
        font-weight: 800;
        color: #25130c;
      }
      .result-sub {
        color: #7a4a34;
        margin-top: 0.18rem;
      }
      .score-pill {
        white-space: nowrap;
        padding: 0.55rem 0.78rem;
        border-radius: 999px;
        background: linear-gradient(135deg, #2b1910, #a14e29);
        color: #fff7ef;
        font-weight: 800;
        font-size: 0.92rem;
      }
      .badge-row {
        display: flex;
        gap: 0.45rem;
        flex-wrap: wrap;
        margin: 0.7rem 0;
      }
      .badge {
        padding: 0.32rem 0.62rem;
        border-radius: 999px;
        background: #fff2e7;
        border: 1px solid #f0cfb7;
        color: #8d4e2c;
        font-size: 0.82rem;
        font-weight: 700;
      }
      .reason-list {
        margin: 0.55rem 0 0.75rem 0;
        padding-left: 1.05rem;
        color: #4d2f22;
      }
      .bar-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.7rem 1rem;
        margin-top: 0.85rem;
      }
      .bar-item {
        background: #fffaf5;
        border: 1px solid #f1ddd0;
        border-radius: 16px;
        padding: 0.7rem 0.75rem;
      }
      .bar-label {
        color: #6f4430;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
      }
      .bar-track {
        height: 10px;
        border-radius: 999px;
        background: #f1e1d4;
        overflow: hidden;
      }
      .bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #ffaf59, #c7582c);
      }
      .bar-value {
        color: #8d5a42;
        font-size: 0.78rem;
        margin-top: 0.28rem;
      }
      .section-note {
        color: #6a4a3c;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return ensure_model()


def rating_bucket(vote_average: float) -> str:
    if vote_average >= 8:
        return "Excellent reviews"
    if vote_average >= 7:
        return "Strong reviews"
    if vote_average >= 6:
        return "Solid reviews"
    return "Mixed reviews"


def format_badges(items: list[str]) -> str:
    return "".join(f'<span class="badge">{item}</span>' for item in items)


def render_source_movie(movie: dict) -> None:
    badge_items = movie["genres"][:3] + [rating_bucket(movie["vote_average"])]
    st.markdown(
        f"""
        <div class="source-card">
          <div class="eyebrow" style="color:#a4512b;">Reference Movie</div>
          <div class="result-title">{movie["title"]} <span style="color:#8d5a42;">({movie["release_year"]})</span></div>
          <div class="result-sub">Runtime {movie["runtime"]} min | Rating {movie["vote_average"]:.1f}/10 from {movie["vote_count"]:,} votes</div>
          <div class="badge-row">{format_badges(badge_items)}</div>
          <p style="margin:0;color:#4d2f22;">{movie["overview"]}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_breakdown(breakdown: dict) -> str:
    labels = [
        ("summary_match", "Summary Match"),
        ("metadata_match", "Metadata Match"),
        ("semantic_match", "Semantic Match"),
        ("relationship_match", "Shared DNA"),
        ("review_signal", "Review Strength"),
    ]
    parts = []
    for key, label in labels:
        value = max(0.0, min(1.0, float(breakdown.get(key, 0.0))))
        parts.append(
            f"""
            <div class="bar-item">
              <div class="bar-label">{label}</div>
              <div class="bar-track"><div class="bar-fill" style="width:{value * 100:.1f}%"></div></div>
              <div class="bar-value">{value:.2f}</div>
            </div>
            """
        )
    return '<div class="bar-grid">' + "".join(parts) + "</div>"


def render_result(movie: dict, position: int) -> None:
    genres = movie["genres"][:3] if movie["genres"] else ["Unknown genre"]
    directors = ", ".join(movie["directors"][:2]) if movie["directors"] else "Unknown"
    cast = ", ".join(movie["cast"][:3]) if movie["cast"] else "Unknown"
    reasons_html = "".join(f"<li>{reason}</li>" for reason in movie.get("reasons", []))
    badge_items = genres + [rating_bucket(movie["vote_average"])]
    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-head">
            <div>
              <div class="eyebrow" style="color:#a4512b;">Recommendation #{position}</div>
              <div class="result-title">{movie["title"]} <span style="color:#8d5a42;">({movie["release_year"]})</span></div>
              <div class="result-sub">Directed by {directors} | Cast: {cast}</div>
            </div>
            <div class="score-pill">Match {movie["score"]:.2f}</div>
          </div>
          <div class="badge-row">{format_badges(badge_items)}</div>
          <p style="margin:0.2rem 0 0.55rem 0;color:#4d2f22;">{movie["overview"]}</p>
          <ul class="reason-list">{reasons_html}</ul>
          {render_breakdown(movie.get("score_breakdown", {}))}
        </div>
        """,
        unsafe_allow_html=True,
    )


model, source = load_model()
all_genres = sorted({genre for genres in model.dataframe["genres"] for genre in genres})
years = model.dataframe["release_year"].astype(int)
min_year_value = int(years[years > 0].min()) if (years > 0).any() else 1900
max_year_value = int(years.max()) if not years.empty else 2025
avg_rating = float(model.dataframe["vote_average"].mean()) if not model.dataframe.empty else 0.0

st.markdown(
    f"""
    <div class="hero-shell">
      <div class="eyebrow">Hybrid Recommendation Engine</div>
      <div class="hero-title">Movie Recommendation System</div>
      <div class="hero-copy">
        Recommendations now blend plot-summary similarity, metadata similarity, semantic topic matching,
        shared cast and director signals, and review strength from TMDb vote averages and vote volume.
        Dataset source: <strong>{source}</strong>.
      </div>
      <div class="mini-grid">
        <div class="mini-card">
          <div class="mini-label">Movies Indexed</div>
          <div class="mini-value">{len(model.dataframe):,}</div>
        </div>
        <div class="mini-card">
          <div class="mini-label">Average Rating</div>
          <div class="mini-value">{avg_rating:.1f}/10</div>
        </div>
        <div class="mini-card">
          <div class="mini-label">Scoring Inputs</div>
          <div class="mini-value">5 signals</div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Tune Results")
    top_k = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)
    selected_genre = st.selectbox("Genre filter", ["Any"] + all_genres)
    min_rating = st.slider("Minimum TMDb rating", min_value=0.0, max_value=10.0, value=6.0, step=0.5)
    year_range = st.slider(
        "Release year range",
        min_year_value,
        max_year_value,
        (max(min_year_value, 1980), max_year_value),
    )
    st.markdown(
        """
        <div class="section-note">
          The score combines summary match, metadata match, semantic match, shared movie DNA,
          and review strength.
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Quick UI checks"):
        st.write("Try `The Dark Knight` and confirm Batman films rise to the top.")
        st.write("Try `space exploration black holes emotional sci-fi` and confirm `Interstellar` appears.")
        st.write("Raise the minimum rating and watch weaker-reviewed movies drop.")

genre = None if selected_genre == "Any" else selected_genre

title_tab, vibe_tab, about_tab = st.tabs(
    ["Recommend from a Title", "Discover from a Description", "How Scoring Works"]
)

with title_tab:
    left_col, right_col = st.columns([1.1, 1.9], gap="large")

    with left_col:
        with st.form("title_recommend_form", clear_on_submit=False):
            movie_query = st.text_input(
                "Movie title",
                value=st.session_state.get("last_title_query", "The Dark Knight"),
                placeholder="Try: The Dark Knight",
            )
            submit_title = st.form_submit_button(
                "Generate Recommendations",
                type="primary",
                use_container_width=True,
            )
        suggestions = model.autocomplete(movie_query) if movie_query else []
        if suggestions:
            st.caption("Suggestions: " + ", ".join(suggestions[:6]))

    with right_col:
        if submit_title or st.session_state.get("last_title_results"):
            if not movie_query.strip():
                st.warning("Enter a movie title to get recommendations.")
            else:
                try:
                    st.session_state["last_title_query"] = movie_query
                    source_movie = model.movie_details(movie_query)
                    results = model.recommend(
                        title=movie_query,
                        top_k=top_k,
                        genre=genre,
                        min_year=year_range[0],
                        max_year=year_range[1],
                        min_rating=min_rating,
                    )
                    st.session_state["last_title_results"] = results
                    st.session_state["last_title_source"] = source_movie
                except ValueError as error:
                    st.error(str(error))
                    st.session_state.pop("last_title_results", None)
                    st.session_state.pop("last_title_source", None)

        if st.session_state.get("last_title_source"):
            render_source_movie(st.session_state["last_title_source"])
        if st.session_state.get("last_title_results"):
            for idx, movie in enumerate(st.session_state["last_title_results"], start=1):
                render_result(movie, idx)

with vibe_tab:
    left_col, right_col = st.columns([1.1, 1.9], gap="large")

    with left_col:
        with st.form("discover_form", clear_on_submit=False):
            vibe_query = st.text_area(
                "Describe the movie you want",
                value=st.session_state.get(
                    "last_vibe_query",
                    "space exploration black holes emotional sci-fi",
                ),
                placeholder="Examples: stylish revenge thriller, romantic jazz drama, cerebral sci-fi dream heist",
                height=160,
            )
            submit_vibe = st.form_submit_button(
                "Discover Movies",
                type="primary",
                use_container_width=True,
            )
        st.markdown(
            """
            <div class="section-note">
              Free-text discovery leans harder on summary meaning and semantic topic similarity,
              then reranks with review strength so stronger movies rise.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        if submit_vibe or st.session_state.get("last_vibe_results"):
            if not vibe_query.strip():
                st.warning("Describe a theme, mood, genre, or story first.")
            else:
                st.session_state["last_vibe_query"] = vibe_query
                results = model.discover(
                    query=vibe_query,
                    top_k=top_k,
                    genre=genre,
                    min_year=year_range[0],
                    max_year=year_range[1],
                    min_rating=min_rating,
                )
                st.session_state["last_vibe_results"] = results

        if st.session_state.get("last_vibe_results"):
            st.markdown(
                f"""
                <div class="source-card">
                  <div class="eyebrow" style="color:#a4512b;">Discovery Prompt</div>
                  <div class="result-title">"{st.session_state.get("last_vibe_query", "")}"</div>
                  <div class="section-note">These results emphasize description summary, semantics, and reviews.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            for idx, movie in enumerate(st.session_state["last_vibe_results"], start=1):
                render_result(movie, idx)

with about_tab:
    st.subheader("What the system now considers")
    info_cols = st.columns(5)
    items = [
        ("Summary Match", "Overview and tagline similarity"),
        ("Metadata Match", "Genres, keywords, cast, companies, language"),
        ("Semantic Match", "Latent topic similarity from SVD"),
        ("Shared DNA", "Genre, cast, keyword, and director overlap"),
        ("Review Strength", "TMDb rating quality plus vote confidence"),
    ]
    for column, (title, detail) in zip(info_cols, items):
        with column:
            st.markdown(
                f"""
                <div class="source-card" style="min-height:180px;">
                  <div class="result-title" style="font-size:1.05rem;">{title}</div>
                  <p style="color:#5f3c2c;margin-top:0.5rem;">{detail}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="source-card">
          <div class="eyebrow" style="color:#a4512b;">Verification Tip</div>
          <p style="margin:0;color:#4d2f22;">
            If the system is working well, the score breakdown should change meaningfully between movies.
            Some titles win because they share a summary and theme, others because they share cast, director,
            or strong review support.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
