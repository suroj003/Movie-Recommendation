import pickle
import streamlit as st
import requests
import lzma

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Movie Recommendation System")
st.write("Discover movies similar to your favourite movie.")

# --------------------------------
# 2. LOAD YOUR MODEL
# --------------------------------

@st.cache_resource
def load_model():

    with open("new_df.pkl", "rb") as file:
        new_df = pickle.load(file)

    with lzma.open("similarity.pkl.xz", "rb") as file:
        similarity = pickle.load(file)

    if len(new_df) != similarity.shape[0]:
        raise ValueError(
            "DataFrame and similarity matrix size mismatch."
        )

    return new_df.reset_index(drop=True), similarity


try:
    new_df, similarity = load_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# --------------------------------
# 3. FETCH MOVIE POSTER FROM TMDB
# --------------------------------

@st.cache_data(show_spinner=False)
def fetch_poster(movie_id):

    api_key = st.secrets["TMDB_API_KEY"]

    url = f"https://api.themoviedb.org/3/movie/{movie_id}"

    params = {
        "api_key": api_key,
        "language": "en-US"
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        poster_path = data.get("poster_path")

        if poster_path:
            return (
                "https://image.tmdb.org/t/p/w500"
                + poster_path
            )

    except requests.RequestException:
        return None

    return None


# --------------------------------
# 4. RECOMMENDATION FUNCTION
# --------------------------------

def recommend(movie):

    movie_idx = new_df[
        new_df["title"].str.casefold() == movie.casefold()
    ].index

    if len(movie_idx) == 0:
        st.error("Movie not found!")
        return

    movie_idx = movie_idx[0]

    distances = similarity[movie_idx]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    st.subheader(f"Movies similar to {movie}")

    cols = st.columns(5)

    for col, item in zip(cols, movie_list):

        index = item[0]

        movie_id = new_df.iloc[index]["id"]
        movie_name = new_df.iloc[index]["title"]
        score = item[1]

        poster_url = fetch_poster(movie_id)

        with col:

            if poster_url:
                st.image(
                    poster_url,
                    use_container_width=True
                )
            else:
                st.info("Poster unavailable")

            st.markdown(f"**{movie_name}**")

            st.caption(f"Similarity: {score:.2f}")

            homepage = new_df.iloc[index].get("homepage")

            if isinstance(homepage, str) and homepage.startswith(
                ("https://", "http://")
            ):
                st.markdown(
                    f"[Official Website]({homepage})"
                )


# --------------------------------
# 5. USER INTERFACE
# --------------------------------

movie_names = sorted(
    new_df["title"].dropna().unique().tolist()
)

st.divider()

st.subheader("Choose Your Movie")

movie_input = st.text_input(
    "Enter movie name",
    placeholder="Example: Batman Begins"
)

selected_movie = st.selectbox(
    "Or select a movie from the dropdown",
    [""] + movie_names
)

if st.button("Recommend 5 Movies", type="primary"):

    if movie_input.strip():
        movie = movie_input.strip()
    else:
        movie = selected_movie

    if movie:
        recommend(movie)
    else:
        st.warning("Please enter or select a movie.")

st.divider()

st.caption(
    "Powered by CountVectorizer and Cosine Similarity."
)