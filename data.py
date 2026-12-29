"""Member 1: loading, cleaning and train/test split."""
import numpy as np
import pandas as pd


def load_data(folder="data", min_ratings=5):
    ratings = pd.read_csv(f"{folder}/ratings.csv")
    movies = pd.read_csv(f"{folder}/movies.csv")

    # Cleaning: no missing values, one rating per user per movie
    ratings = ratings.dropna().drop_duplicates(["userId", "movieId"], keep="last")

    # Movies with very few ratings give unreliable similarities
    counts = ratings["movieId"].value_counts()
    ratings = ratings[ratings["movieId"].isin(counts[counts >= min_ratings].index)]
    movies = movies[movies["movieId"].isin(ratings["movieId"])]
    return ratings, movies


def split(ratings, test_size=0.2, seed=42):
    """Hide 20% of every user's ratings for testing."""
    test = ratings.groupby("userId").sample(frac=test_size, random_state=seed)
    train = ratings.drop(test.index)
    return train, test


if __name__ == "__main__":  # EDA: python data.py
    import matplotlib.pyplot as plt

    ratings, movies = load_data(min_ratings=1)
    users, items = ratings["userId"].nunique(), ratings["movieId"].nunique()
    print("Users:", users, "Movies:", items, "Ratings:", len(ratings))
    print(f"Sparsity: {1 - len(ratings) / (users * items):.2%}")

    ratings["rating"].value_counts().sort_index().plot(kind="bar", title="Rating distribution")
    plt.tight_layout()
    plt.savefig("rating_distribution.png")
    plt.close()

    counts = ratings["movieId"].value_counts().to_numpy()  # most rated first
    plt.plot(counts)
    plt.yscale("log")
    plt.title("Ratings per movie (long tail)")
    plt.xlabel("Movies, most rated first")
    plt.ylabel("Number of ratings")
    plt.tight_layout()
    plt.savefig("long_tail.png")
