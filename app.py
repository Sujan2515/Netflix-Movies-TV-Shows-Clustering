import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------------------------------
# 1. PAGE CONFIGURATION AND PATHS
# -----------------------------------------------------
st.set_page_config(
    page_title="Netflix Discover",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

# OMDb is optional. The app and recommendation engine still work without a key.
try:
    OMDB_API_KEY = st.secrets.get("OMDB_API_KEY", "")
except Exception:
    OMDB_API_KEY = ""

# -----------------------------------------------------
# 2. CUSTOM CSS
# -----------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background-color: #141414; color: #FFFFFF; }
    header[data-testid="stHeader"] { background-color: #141414; }
    section[data-testid="stSidebar"] { background-color: #101010; }
    section[data-testid="stSidebar"] * { color: #FFFFFF; }
    h1, h2, h3 { color: #FFFFFF !important; }
    p, label { color: #DDDDDD; }
    div.stButton > button {
        background-color: #E50914; color: white; border: none;
        border-radius: 6px; font-weight: bold; min-height: 42px;
    }
    div.stButton > button:hover {
        background-color: #B20710; color: white; border: none;
    }
    input, div[data-baseweb="select"] > div {
        background-color: #292929 !important; color: white !important;
    }
    .poster-placeholder {
        height: 250px; border-radius: 7px; display: flex;
        align-items: center; justify-content: center; font-size: 48px;
        background: linear-gradient(135deg, #5c1018, #191919);
        margin-bottom: 10px;
    }
    .hero {
        background: linear-gradient(100deg, #3a080d, #171717 80%);
        padding: 35px; border-radius: 12px; margin-bottom: 25px;
    }
    .hero h1 { font-size: 36px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------
# 3. LOAD TRAINED MODELS AND DATA
# -----------------------------------------------------
@st.cache_resource
def load_models():
    vectorizer_path = ARTIFACT_DIR / "tfidf_vectorizer.pkl"
    matrix_path = ARTIFACT_DIR / "tfidf_matrix.pkl"
    if not vectorizer_path.exists() or not matrix_path.exists():
        raise FileNotFoundError(
            "Required TF-IDF files were not found in the artifacts folder."
        )
    vectorizer = joblib.load(vectorizer_path)
    matrix = joblib.load(matrix_path)
    return vectorizer, matrix


@st.cache_data
def load_data():
    data_path = ARTIFACT_DIR / "netflix_clustered.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            "netflix_clustered.csv was not found in the artifacts folder."
        )
    return pd.read_csv(data_path).reset_index(drop=True)


try:
    tfidf, tfidf_matrix = load_models()
    df = load_data()
    if len(df) != tfidf_matrix.shape[0]:
        st.error(
            "The catalogue and TF-IDF matrix have different row counts. "
            "Please check that the artifacts were exported together."
        )
        st.stop()
except Exception as error:
    st.error(f"Unable to load application files: {error}")
    st.info(
        "Make sure artifacts contains tfidf_vectorizer.pkl, "
        "tfidf_matrix.pkl, and netflix_clustered.csv."
    )
    st.stop()

# -----------------------------------------------------
# 4. DATA PREPARATION
# -----------------------------------------------------
for column in ["title", "type", "listed_in", "description"]:
    if column not in df.columns:
        df[column] = "Unknown"
    df[column] = df[column].fillna("Unknown").astype(str)

df["title"] = df["title"].str.strip()
if "release_year" in df.columns:
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")

# -----------------------------------------------------
# 5. OMDb POSTER RETRIEVAL
# -----------------------------------------------------
@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def get_poster(title, content_type, year=None):
    """Return an OMDb poster URL, or an empty string if unavailable."""
    if not OMDB_API_KEY or not title or title == "Unknown":
        return ""

    params = {
        "apikey": OMDB_API_KEY,
        "t": str(title),
        "type": "movie" if str(content_type).strip().lower() == "movie" else "series",
    }
    if year is not None and pd.notna(year):
        params["y"] = str(int(year))

    try:
        response = requests.get(
            "https://www.omdbapi.com/", params=params, timeout=8
        )
        response.raise_for_status()
        result = response.json()
        if result.get("Response") == "True":
            poster = result.get("Poster", "")
            if isinstance(poster, str) and poster.startswith("https://"):
                return poster
    except (requests.RequestException, ValueError):
        pass
    return ""

# -----------------------------------------------------
# 6. HELPER FUNCTIONS
# -----------------------------------------------------
def render_title_card(row, score=None):
    title = str(row.get("title", "Unknown"))
    content_type = str(row.get("type", "Unknown"))
    genre = str(row.get("listed_in", "Unknown"))
    description = str(row.get("description", "No description available."))
    year = row.get("release_year", None)

    # Always normalize the result to a string. OMDb misses are normal and
    # must show the placeholder instead of causing a None.startswith error.
    poster_url = get_poster(title, content_type, year) or ""

    with st.container(border=True):
        if poster_url and poster_url.startswith(("https://", "http://")):
            st.image(poster_url, use_column_width=True)
        else:
            st.markdown(
                '<div class="poster-placeholder">🎬</div>',
                unsafe_allow_html=True,
            )
        st.markdown(f"**{html.escape(title)}**")
        st.caption(content_type)
        st.caption(genre)
        if pd.notna(year):
            st.caption(f"Release year: {int(year)}")
        if score is not None:
            st.caption(f"Similarity: {score:.3f}")
        with st.expander("View details"):
            st.write(description)


def display_title_grid(data, columns=4):
    if data.empty:
        st.info("No titles found.")
        return
    for start in range(0, len(data), columns):
        group = data.iloc[start : start + columns]
        cols = st.columns(columns)
        for col, (_, row) in zip(cols, group.iterrows()):
            with col:
                render_title_card(row)


def get_title_matches(query, limit=30):
    query = query.strip().casefold()
    if not query:
        return df.iloc[0:0]
    titles = df["title"].str.casefold()
    exact_matches = df[titles == query]
    partial_matches = df[
        titles.str.contains(query, regex=False, na=False)
        & ~df.index.isin(exact_matches.index)
    ]
    return pd.concat([exact_matches, partial_matches]).head(limit)

# -----------------------------------------------------
# 7. RECOMMENDATION FUNCTION
# -----------------------------------------------------
def get_recommendations(selected_index, top_n=5):
    similarity_scores = cosine_similarity(
        tfidf_matrix[selected_index], tfidf_matrix
    ).flatten()
    ranked_indices = np.argsort(similarity_scores)[::-1]
    selected_title = df.iloc[selected_index]["title"]
    recommendations = []

    for index in ranked_indices:
        if index == selected_index:
            continue
        if df.iloc[index]["title"] == selected_title:
            continue
        recommendations.append(
            {"index": int(index), "score": float(similarity_scores[index])}
        )
        if len(recommendations) >= top_n:
            break
    return recommendations

# -----------------------------------------------------
# 8. SIDEBAR NAVIGATION
# -----------------------------------------------------
st.sidebar.markdown(
    """
    <h1 style="color:#E50914 !important;">NETFLIX</h1>
    <p style="color:#AAAAAA;">Discover your next favourite</p>
    """,
    unsafe_allow_html=True,
)
page = st.sidebar.radio("Navigation", ["Home", "Recommendations", "Explore", "About"])
st.sidebar.markdown("---")
st.sidebar.caption("Discover movies and TV shows you'll love.")
if not OMDB_API_KEY:
    st.sidebar.caption("OMDb key not configured: poster images are disabled.")

# -----------------------------------------------------
# 9. HOME PAGE
# -----------------------------------------------------
if page == "Home":
    st.markdown(
        """
        <div class="hero">
            <h1>Discover something worth watching.</h1>
            <p>Explore movies and TV shows. Find similar titles and discover
            your next favourite.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Search Netflix Titles")
    search_query = st.text_input(
        "Search", placeholder="Enter a movie or TV show name...",
        label_visibility="collapsed",
    )
    if search_query:
        search_results = get_title_matches(search_query, 12)
        if not search_results.empty:
            st.subheader("Search Results")
            display_title_grid(search_results, columns=4)
        else:
            st.warning("No matching titles found.")

    st.divider()
    st.subheader("Browse by Content Type")
    content_choice = st.radio(
        "Choose content", ["All", "Movies", "TV Shows"], horizontal=True
    )
    if content_choice == "Movies":
        browse_data = df[df["type"].str.casefold() == "movie"]
    elif content_choice == "TV Shows":
        browse_data = df[df["type"].str.casefold() == "tv show"]
    else:
        browse_data = df
    st.caption(f"Showing {len(browse_data):,} available titles")
    display_title_grid(browse_data.head(12), columns=4)

# -----------------------------------------------------
# 10. RECOMMENDATIONS PAGE
# -----------------------------------------------------
elif page == "Recommendations":
    st.title("Find Similar Movies & Shows")
    st.write(
        "Choose a title you enjoy and discover other content "
        "with similar themes and genres."
    )
    search_query = st.text_input(
        "Search for a title", placeholder="For example: Stranger Things"
    )
    if search_query:
        matches = get_title_matches(search_query)
        if matches.empty:
            st.warning("No matching titles found.")
        else:
            options = matches.index.tolist()
            selected_index = st.selectbox(
                "Select your title",
                options=options,
                format_func=lambda index: (
                    f"{df.iloc[index]['title']} ({df.iloc[index]['type']})"
                ),
            )
            top_n = st.slider("Number of recommendations", 1, 10, 5)
            if st.button("Find Similar Titles", use_container_width=True):
                st.session_state["selected_index"] = int(selected_index)
                st.session_state["top_n"] = int(top_n)

    if "selected_index" in st.session_state:
        selected_index = st.session_state["selected_index"]
        selected = df.iloc[selected_index]
        st.divider()
        st.subheader("Your Selected Title")
        render_title_card(selected)
        st.divider()
        st.subheader("You May Also Like")
        recommendations = get_recommendations(
            selected_index, st.session_state.get("top_n", 5)
        )
        if recommendations:
            cols = st.columns(5)
            for col, item in zip(cols, recommendations):
                with col:
                    render_title_card(df.iloc[item["index"]], item["score"])
        else:
            st.info("No similar titles could be found.")

# -----------------------------------------------------
# 11. EXPLORE PAGE
# -----------------------------------------------------
elif page == "Explore":
    st.title("Explore Movies & TV Shows")
    st.write("Discover content based on your favourite genres.")
    content_type = st.selectbox("Content Type", ["All", "Movie", "TV Show"])
    if content_type == "All":
        filtered_data = df.copy()
    else:
        filtered_data = df[df["type"] == content_type].copy()

    all_genres = filtered_data["listed_in"].str.split(", ").explode().dropna()
    genres = sorted(all_genres[all_genres != "Unknown"].unique())
    selected_genre = st.selectbox("Choose a Genre", ["All Genres"] + genres)
    if selected_genre != "All Genres":
        filtered_data = filtered_data[
            filtered_data["listed_in"].apply(
                lambda value: selected_genre in value.split(", ")
            )
        ]
    st.divider()
    st.subheader(f"Available Titles ({len(filtered_data):,})")
    display_title_grid(filtered_data.head(40), columns=4)

# -----------------------------------------------------
# 12. ABOUT PAGE
# -----------------------------------------------------
elif page == "About":
    st.title("About Netflix Discover")
    st.write(
        "Netflix Discover is a content discovery application designed to help "
        "users explore movies and television shows and find similar titles."
    )
    st.subheader("How does it work?")
    st.write(
        """
        1. Select a movie or TV show from the Netflix catalogue.
        2. The application analyzes its genres and description.
        3. Similarity between titles is calculated using text features.
        4. The application displays titles with similar content characteristics.
        """
    )
    st.subheader("Discover more")
    st.write(
        "The recommendation engine uses TF-IDF text features and cosine "
        "similarity to identify similar content. OMDb is used separately "
        "to retrieve poster images when available."
    )
    st.caption("A machine-learning-based Netflix content discovery project.")

# -----------------------------------------------------
# 13. FOOTER
# -----------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:#888888;">
        Netflix Discover | Find something you'll love.
    </div>
    """,
    unsafe_allow_html=True,
)
