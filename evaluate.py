"""Member 1: compare the model with a simple baseline. Run: python evaluate.py"""
import numpy as np
from data import load_data, split
from model import ItemCF

ratings, _ = load_data()
train, test = split(ratings)

movie_mean = train.groupby("movieId")["rating"].mean()
popular = train["movieId"].value_counts().index


def errors(predicted):
    diff = test["rating"].to_numpy() - np.asarray(predicted)
    return np.sqrt((diff ** 2).mean()), np.abs(diff).mean()


def precision_at_10(recommender):
    """Share of the 10 recommended movies that the user rated 4+ in the hidden data."""
    scores = []
    for user, rows in test.groupby("userId"):
        relevant = set(rows.loc[rows["rating"] >= 4, "movieId"])
        if not relevant:
            continue
        seen = train[train["userId"] == user]
        top = recommender(dict(zip(seen["movieId"], seen["rating"])))
        scores.append(len(relevant & set(top)) / 10)
    return np.mean(scores)


def most_popular(seen):
    return [m for m in popular if m not in seen][:10]


base = errors(test["movieId"].map(movie_mean).fillna(train["rating"].mean()))
print(f"Baseline         RMSE {base[0]:.3f}  MAE {base[1]:.3f}  "
      f"Precision@10 {precision_at_10(most_popular):.3f} (most popular)")

for k in (10, 30, 50):
    model = ItemCF(k=k).fit(train)
    rmse, mae = errors([model.predict(u, m) for u, m in zip(test["userId"], test["movieId"])])
    p = precision_at_10(lambda seen: model.recommend(seen).index)
    print(f"Item CF (k={k:<3})   RMSE {rmse:.3f}  MAE {mae:.3f}  Precision@10 {p:.3f}")
