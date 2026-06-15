import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load Model
model = joblib.load("movie_success_model.pkl")

# Load Director & Actor Lists
director_list = joblib.load("director_list.pkl")
actor_list = joblib.load("actor_list.pkl")

# Page Settings
st.set_page_config(
    page_title="Movie IMDb Predictor",
    page_icon="🎬",
    layout="wide"
)

# Title
st.title("🎬 Movie IMDb Score Predictor")

st.markdown(
    "Predict the potential IMDb score of a movie before release."
)

# Sidebar
st.sidebar.header("Movie Information")

# Genre Selection
genres = st.multiselect(
    "Select Genres",
    [
        "Action",
        "Adventure",
        "Animation",
        "Comedy",
        "Crime",
        "Drama",
        "Fantasy",
        "Horror",
        "Mystery",
        "Romance",
        "Sci-Fi",
        "Thriller"
    ]
)

genres = "|".join(genres)

# Content Rating
content_rating = st.selectbox(
    "Content Rating",
    [
        "G",
        "PG",
        "PG-13",
        "R",
        "TV-MA"
    ]
)

# Duration
duration = st.slider(
    "Movie Duration (Minutes)",
    60,
    240,
    120
)

# Budget
budget = st.number_input(
    "Movie Budget ($)",
    min_value=100000,
    value=50000000,
    step=1000000
)

# Language
language = st.selectbox(
    "Language",
    [
        "English",
        "Hindi",
        "French",
        "Spanish",
        "German"
    ]
)

# Country
country = st.selectbox(
    "Country",
    [
        "USA",
        "India",
        "UK",
        "Canada",
        "France"
    ]
)

# Release Year
title_year = st.slider(
    "Release Year",
    2025,
    2035,
    2026
)

# Director Dropdown
director_name = st.selectbox(
    "Choose Director",
    director_list
)

# Actor Dropdown
actor_1_name = st.selectbox(
    "Choose Lead Actor",
    actor_list
)

# Predict Button
if st.button("Predict IMDb Score"):

    input_df = pd.DataFrame({
        "genres":[genres],
        "content_rating":[content_rating],
        "duration":[duration],
        "budget":[budget],
        "gross":[0],
        "language":[language],
        "country":[country],
        "title_year":[title_year],
        "aspect_ratio":[2.35],
        "plot_keywords":["movie"],
        "director_name":[director_name],
        "actor_1_name":[actor_1_name],
        "num_critic_for_reviews":[0],
        "num_user_for_reviews":[0],
        "num_voted_users":[0],
        "movie_facebook_likes":[0],
        "director_facebook_likes":[0],
        "actor_1_facebook_likes":[0],
        "actor_2_facebook_likes":[0],
        "actor_3_facebook_likes":[0],
        "movie_facebook_likes_log":[0],
        "avg_genre_imdb_score":[6.5]
    })

    prediction = model.predict(input_df)[0]

    st.subheader("Prediction Result")

    st.success(
        f"⭐ Predicted IMDb Score: {prediction:.2f}/10"
    )

    if prediction >= 7:
        st.success("🎯 Excellent Movie Potential")
    elif prediction >= 6:
        st.info("👍 Good Movie Potential")
    elif prediction >= 5:
        st.warning("⚠ Average Movie Potential")
    else:
        st.error("🚨 High Risk Movie")

# Footer
st.markdown("---")
st.caption("Built with Streamlit + Random Forest Regressor")