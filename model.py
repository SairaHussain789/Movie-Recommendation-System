"""Member 2: item-based collaborative filtering (KNN + cosine similarity)."""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class ItemCF:
    def __init__(self, k=50, shrink=50):
        self.k = k            # number of neighbour movies
        self.shrink = shrink  # common users needed to fully trust a similarity

    def fit(self, ratings):
        table = ratings.pivot(index="userId", columns="movieId", values="rating")
        self.items = table.columns
        self.users = table.index
        self.table = table
        self.user_mean = table.mean(axis=1)
        self.global_mean = ratings["rating"].mean()

        # Adjusted cosine: remove each user's average (strict vs generous raters)
        centred = table.sub(self.user_mean, axis=0).fillna(0).to_numpy(np.float32)
        sim = cosine_similarity(centred.T)

        # Lower the similarity when only a few users rated both movies
        rated = table.notna().to_numpy(np.float32)
        common = rated.T @ rated
        sim *= np.minimum(common, self.shrink) / self.shrink
        np.fill_diagonal(sim, 0)
        sim[sim < 0] = 0

        # Keep only the k most similar movies of every movie (KNN)
        if self.k < len(self.items):
            drop = np.argpartition(sim, -self.k, axis=1)[:, :-self.k]
            np.put_along_axis(sim, drop, 0, axis=1)
        self.sim = pd.DataFrame(sim, index=self.items, columns=self.items)
        return self

    def predict(self, user_id, movie_id):
        """Predicted star rating, used for RMSE/MAE."""
        mean = self.user_mean.get(user_id, self.global_mean)
        if user_id not in self.users or movie_id not in self.items:
            return float(mean)
        seen = self.table.loc[user_id].dropna()
        weights = self.sim.loc[movie_id, seen.index]
        if weights.sum() == 0:
            return float(mean)
        value = mean + (weights * (seen - mean)).sum() / weights.sum()
        return float(np.clip(value, 0.5, 5))

    def recommend(self, liked, n=10):
        """liked = {movieId: stars}. Returns movieIds with scores, best first."""
        liked = pd.Series(liked, dtype=float)
        liked = liked[liked.index.isin(self.items)]
        if liked.empty:
            return pd.Series(dtype=float)
        # Above 2.5 stars pulls similar movies up, below 2.5 pushes them down
        scores = self.sim[liked.index] @ (liked - 2.5)
        scores = scores.drop(liked.index)
        return scores[scores > 0].nlargest(n)

    def because_of(self, movie_id, liked):
        """Which of the user's movies contributed most to this recommendation."""
        part = {m: self.sim.at[movie_id, m] * (r - 2.5)
                for m, r in liked.items() if m in self.items}
        return max(part, key=part.get)
