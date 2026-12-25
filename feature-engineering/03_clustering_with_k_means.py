# Kaggle Feature Engineering - Exercise: Clustering With K-Means

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor


def score_dataset(X, y, model=XGBRegressor()):
    for colname in X.select_dtypes(["category", "object"]):
        X[colname], _ = X[colname].factorize()
    score = cross_val_score(
        model, X, y, cv=5, scoring="neg_mean_squared_log_error",
    )
    score = -1 * score.mean()
    return np.sqrt(score)


df = pd.read_csv("../input/fe-course-data/ames.csv")

# 1) Scaling features
# Latitude/Longitude: do NOT rescale (it would distort real distances)
# Lot Area/Living Area: either could work; rescaling is reasonable
# Number of Doors/Horsepower: YES, rescale (units are not comparable)

# 2) Feature of cluster labels
X = df.copy()
y = X.pop("SalePrice")

features = ["LotArea", "TotalBsmtSF", "FirstFlrSF", "SecondFlrSF", "GrLivArea"]

# Standardize
X_scaled = X.loc[:, features]
X_scaled = (X_scaled - X_scaled.mean(axis=0)) / X_scaled.std(axis=0)

# Fit k-means and label every row with its cluster
kmeans = KMeans(n_clusters=10, n_init=10, random_state=0)
X["Cluster"] = kmeans.fit_predict(X_scaled)

print(score_dataset(X, y))  # 0.1424 RMSLE

# 3) Cluster-distance features (distance to each of the 10 centroids)
kmeans = KMeans(n_clusters=10, n_init=10, random_state=0)
X_cd = kmeans.fit_transform(X_scaled)
X_cd = pd.DataFrame(X_cd, columns=[f"Centroid_{i}" for i in range(X_cd.shape[1])])
X = X.join(X_cd)

print(score_dataset(X, y))  # 0.1382 RMSLE
