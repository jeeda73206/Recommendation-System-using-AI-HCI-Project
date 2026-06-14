# Simple Movie Recommendation System

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Convert genres into vectors
tfidf = TfidfVectorizer()
genre_matrix = tfidf.fit_transform(movies["genre"])

# Calculate similarity
similarity = cosine_similarity(genre_matrix)

# Recommendation function
def recommend(movie_name):
    
    if movie_name not in movies["title"].values:
        print("Movie not found.")
        return

    movie_index = movies[movies["title"] == movie_name].index[0]

    scores = list(enumerate(similarity[movie_index]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommended Movies:\n")

    count = 0

    for i, score in scores[1:]:
        print(movies.iloc[i]["title"])
        count += 1

        if count == 5:
            break

# User input
movie = input("Enter a movie name: ")

recommend(movie)