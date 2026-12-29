"""Member 3: Streamlit interface. Run: streamlit run app.py"""
import streamlit as st
from data import load_data
from model import ItemCF


@st.cache_resource
def build():
    ratings, movies = load_data()
    return ItemCF(k=50).fit(ratings), movies.set_index("movieId")["title"].to_dict()


st.title("Movie Recommender")
st.caption("Item-based collaborative filtering on the MovieLens dataset")
model, titles = build()

chosen = st.multiselect("Pick some movies you have watched",
                        sorted(titles, key=titles.get), format_func=titles.get)
liked = {m: st.slider(titles[m], 0.5, 5.0, 4.0, 0.5, key=f"r{m}") for m in chosen}
n = st.slider("Number of recommendations", 5, 20, 10)

if st.button("Recommend"):
    if not liked:
        st.warning("Pick at least one movie first.")
    else:
        result = model.recommend(liked, n)
        if result.empty:
            st.info("No matches. Try rating a movie 3 stars or higher.")
        for rank, movie_id in enumerate(result.index, 1):
            reason = titles[model.because_of(movie_id, liked)]
            st.markdown(f"**{rank}. {titles[movie_id]}**")
            st.caption(f"Because you rated {reason}")
