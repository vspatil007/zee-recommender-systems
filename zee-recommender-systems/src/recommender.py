import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA

class MovieRecommender:
    """Item/user collaborative filtering and truncated-SVD recommendations."""

    def __init__(self, ratings_df, min_movie_ratings=50, latent_factors=50):
        required = {"UserID", "Title", "Rating"}
        if not required.issubset(ratings_df.columns):
            raise ValueError(f"ratings_df must contain {sorted(required)}")
        counts = ratings_df.groupby("Title")["Rating"].count()
        eligible = counts[counts >= min_movie_ratings].index
        filtered = ratings_df[ratings_df["Title"].isin(eligible)]
        if filtered.empty:
            raise ValueError("No movies meet min_movie_ratings. Lower the threshold.")
        self.matrix = filtered.pivot_table(index="UserID", columns="Title",
                                           values="Rating", aggfunc="mean")
        self.filled = self.matrix.fillna(0)
        self.latent_factors = latent_factors
        self.knn = NearestNeighbors(metric="cosine", algorithm="brute")
        self.knn.fit(self.filled.T.values)
        self._fit_svd()

    def pearson_recommendations(self, title, n=5):
        if title not in self.matrix.columns:
            raise ValueError(f"'{title}' is not available in the filtered movie matrix.")
        corr = self.filled.corrwith(self.filled[title], method="pearson")
        return (corr.drop(index=title, errors="ignore")
                    .dropna().sort_values(ascending=False).head(n)
                    .rename("Pearson_Correlation").to_frame())

    def cosine_recommendations(self, title, n=5):
        if title not in self.matrix.columns:
            raise ValueError(f"'{title}' is not available in the filtered movie matrix.")
        idx = self.filled.columns.get_loc(title)
        k = min(n + 1, len(self.filled.columns))
        distances, indices = self.knn.kneighbors(
            self.filled.T.iloc[idx].values.reshape(1, -1), n_neighbors=k
        )
        rows = []
        for distance, item_idx in zip(distances[0], indices[0]):
            candidate = self.filled.columns[item_idx]
            if candidate != title:
                rows.append((candidate, 1.0 - float(distance)))
        return pd.DataFrame(rows, columns=["Recommended_Movie", "Cosine_Similarity"]).head(n)

    def _fit_svd(self):
        matrix = self.filled.to_numpy(dtype=float)
        self.user_means = matrix.mean(axis=1)
        demeaned = matrix - self.user_means[:, None]
        max_k = min(demeaned.shape) - 1
        if max_k < 1:
            raise ValueError("Not enough users/movies for SVD.")
        k = max(1, min(self.latent_factors, max_k))
        u, sigma, vt = svds(demeaned, k=k)
        order = np.argsort(sigma)[::-1]
        self.user_factors = u[:, order]
        self.singular_values = sigma[order]
        self.movie_factors = vt[order, :].T
        self.predicted = ((self.user_factors * self.singular_values)
                          @ self.movie_factors.T) + self.user_means[:, None]
        self.predicted = np.clip(self.predicted, 1, 5)
        self.movie_similarity = cosine_similarity(self.movie_factors)

    def svd_recommendations(self, title, n=5):
        if title not in self.filled.columns:
            raise ValueError(f"'{title}' is not available in the filtered movie matrix.")
        idx = self.filled.columns.get_loc(title)
        scores = pd.Series(self.movie_similarity[idx], index=self.filled.columns)
        return (scores.drop(index=title).sort_values(ascending=False).head(n)
                .rename("SVD_Cosine_Similarity").to_frame())

    def user_recommendations(self, user_id, n=5, similar_users=10):
        if user_id not in self.filled.index:
            raise ValueError(f"UserID {user_id} is not available.")
        corr = self.filled.T.corr(method="pearson")[user_id].drop(user_id)
        neighbors = corr.sort_values(ascending=False).head(similar_users)
        seen = set(self.matrix.loc[user_id].dropna().index)
        scores = {}
        for neighbor_id, similarity in neighbors.items():
            if similarity <= 0:
                continue
            liked = self.matrix.loc[neighbor_id]
            for movie, rating in liked[liked >= 4].items():
                if movie not in seen:
                    scores[movie] = scores.get(movie, 0) + float(similarity * rating)
        return (pd.Series(scores, name="Weighted_Score").sort_values(ascending=False)
                .head(n).to_frame())

    def evaluate_training_fit(self):
        actual_matrix = self.matrix.to_numpy(dtype=float)
        mask = ~np.isnan(actual_matrix)
        actual = actual_matrix[mask]
        predicted = self.predicted[mask]
        rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
        nonzero = actual != 0
        mape = float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) /
                                    actual[nonzero])) * 100)
        return {"RMSE": rmse, "MAPE_percent": mape}

    def embedding_coordinates(self):
        if self.movie_factors.shape[0] < 2:
            raise ValueError("At least two movies are required for PCA.")
        coords = PCA(n_components=2).fit_transform(self.movie_factors)
        return pd.DataFrame({"Movie": self.filled.columns,
                             "PC1": coords[:, 0], "PC2": coords[:, 1]})
