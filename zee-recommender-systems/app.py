import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.data_loader import load_datasets
from src.recommender import MovieRecommender

st.set_page_config(page_title="Zee Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Zee Movie Recommender System")
st.caption("Collaborative filtering with Pearson correlation, cosine KNN and SVD")

@st.cache_data
def load_data(data_dir):
    return load_datasets(data_dir)

@st.cache_resource
def build_model(data, min_count, factors):
    return MovieRecommender(data, min_movie_ratings=min_count, latent_factors=factors)

data_dir = os.getenv("DATA_DIR", "data/raw")
try:
    users, movies, ratings, df = load_data(data_dir)
except Exception as exc:
    st.error(str(exc))
    st.info("Add zee-users.dat, zee-movies.dat and zee-ratings.dat to data/raw/. See README.")
    st.stop()

with st.sidebar:
    st.header("Model settings")
    min_count = st.slider("Minimum ratings per movie", 1, 100, 50)
    factors = st.slider("SVD latent factors", 2, 50, 20)
    method = st.selectbox("Recommendation method",
                          ["Pearson correlation", "Cosine similarity (KNN)", "SVD embeddings"])
    n = st.slider("Number of recommendations", 3, 15, 5)

try:
    model = build_model(df, min_count, factors)
except Exception as exc:
    st.error(f"Could not build recommender: {exc}")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Users", f"{users.UserID.nunique():,}")
c2.metric("Movies", f"{movies.MovieID.nunique():,}")
c3.metric("Ratings", f"{len(ratings):,}")

st.subheader("Explore movie recommendations")
title = st.selectbox("Choose a movie", sorted(model.filled.columns))
if st.button("Recommend", type="primary"):
    try:
        if method == "Pearson correlation":
            result = model.pearson_recommendations(title, n)
        elif method == "Cosine similarity (KNN)":
            result = model.cosine_recommendations(title, n)
        else:
            result = model.svd_recommendations(title, n)
        st.dataframe(result, use_container_width=True)
    except Exception as exc:
        st.warning(str(exc))

st.subheader("Model evaluation")
metrics = model.evaluate_training_fit()
m1, m2 = st.columns(2)
m1.metric("RMSE (training fit)", f"{metrics['RMSE']:.4f}")
m2.metric("MAPE (training fit)", f"{metrics['MAPE_percent']:.2f}%")
st.caption("These are in-sample reconstruction metrics, not a held-out test-set score.")

with st.expander("Dataset overview"):
    st.write("Merged dataset shape:", df.shape)
    st.dataframe(df.head(20), use_container_width=True)
    st.write("Top 10 movies by rating count")
    top = df.groupby("Title").Rating.agg(["mean", "count"]).sort_values("count", ascending=False).head(10)
    st.dataframe(top, use_container_width=True)

with st.expander("Movie embedding visualization (PCA)"):
    coords = model.embedding_coordinates()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(coords.PC1, coords.PC2, alpha=0.65)
    ax.set(title="SVD movie embeddings projected with PCA", xlabel="PC1", ylabel="PC2")
    st.pyplot(fig)
