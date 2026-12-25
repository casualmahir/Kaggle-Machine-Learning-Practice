# Kaggle Feature Engineering - Exercise: Principal Component Analysis

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor


# Helpers from the course tutorial
def apply_pca(X, standardize=True):
    if standardize:
        X = (X - X.mean(axis=0)) / X.std(axis=0)
    pca = PCA()
    X_pca = pca.fit_transform(X)
    component_names = [f"PC{i+1}" for i in range(X_pca.shape[1])]
    X_pca = pd.DataFrame(X_pca, columns=component_names)
    loadings = pd.DataFrame(
        pca.components_.T,    # rows = original features, columns = components
        columns=component_names,
        index=X.columns,
    )
    return pca, X_pca, loadings


def score_dataset(X, y, model=XGBRegressor()):
    for colname in X.select_dtypes(["category", "object"]):
        X[colname], _ = X[colname].factorize()
    score = cross_val_score(
        model, X, y, cv=5, scoring="neg_mean_squared_log_error",
    )
    score = -1 * score.mean()
    return np.sqrt(score)


df = pd.read_csv("../input/fe-course-data/ames.csv")

features = ["GarageArea", "YearRemodAdd", "TotalBsmtSF", "GrLivArea"]
print("Correlation with SalePrice:\n")
print(df[features].corrwith(df.SalePrice))

X = df.copy()
y = X.pop("SalePrice")
X = X.loc[:, features]

pca, X_pca, loadings = apply_pca(X)
print(loadings)

# 1) Interpret the loadings
# PC1: a "size" component (all loadings positive: big vs small houses)
# PC3: mostly TotalBsmtSF vs GrLivArea: big living area + small basement
#      versus the opposite

# 2) Create new features: use the principal components as features
X = df.copy()
y = X.pop("SalePrice")
X = X.join(X_pca)
score = score_dataset(X, y)
print(f"Your score: {score:.5f} RMSLE")  # 0.13856 (needed < 0.140)

# 3) Outlier detection: look at the extremes of a component
sns.catplot(
    y="value", col="variable", data=X_pca.melt(),
    kind="boxen", sharey=False, col_wrap=2,
)

component = "PC1"  # try PC2, PC3, PC4 as well
idx = X_pca[component].sort_values(ascending=False).index
print(df.loc[idx, ["SalePrice", "Neighborhood", "SaleCondition"] + features])
# Several "Partial" sales in Edwards stand out. Partial sales (shared
# ownership, estate settlements) are not open-market sales, so they are
# real outliers.
