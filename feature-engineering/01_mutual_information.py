# Kaggle Feature Engineering - Exercise: Mutual Information
# Dataset: Ames housing (SalePrice is the target)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_regression

plt.style.use("seaborn-v0_8-whitegrid")

df = pd.read_csv("../input/fe-course-data/ames.csv")


# Helper functions from the course tutorial
def make_mi_scores(X, y):
    X = X.copy()
    for colname in X.select_dtypes(["object", "category"]):
        X[colname], _ = X[colname].factorize()
    # All discrete features should now have integer dtypes
    discrete_features = [pd.api.types.is_integer_dtype(t) for t in X.dtypes]
    mi_scores = mutual_info_regression(
        X, y, discrete_features=discrete_features, random_state=0
    )
    mi_scores = pd.Series(mi_scores, name="MI Scores", index=X.columns)
    return mi_scores.sort_values(ascending=False)


def plot_mi_scores(scores):
    scores = scores.sort_values(ascending=True)
    width = np.arange(len(scores))
    ticks = list(scores.index)
    plt.barh(width, scores)
    plt.yticks(width, ticks)
    plt.title("Mutual Information Scores")


# 1) Which feature should have the highest MI with SalePrice?
# Answer: YearBuilt (knowing the year narrows the price range; MoSold does not)
features = ["YearBuilt", "MoSold", "ScreenPorch"]
sns.relplot(
    x="value", y="SalePrice", col="variable",
    data=df.melt(id_vars="SalePrice", value_vars=features),
    facet_kws=dict(sharex=False),
)

# 2) MI scores for all Ames features
X = df.copy()
y = X.pop("SalePrice")
mi_scores = make_mi_scores(X, y)

print(mi_scores.head(20))
print(mi_scores.tail(20))

plt.figure(dpi=100, figsize=(8, 5))
plot_mi_scores(mi_scores.head(20))
plt.figure(dpi=100, figsize=(8, 5))
plot_mi_scores(mi_scores.tail(20))
# Top features describe location, size, quality and year: the things
# real-estate listings show. The lowest are rare or exceptional features.

# 3) Does BldgType interact with GrLivArea or MoSold?
feature = "GrLivArea"  # run again with "MoSold"
sns.lmplot(
    x=feature, y="SalePrice", hue="BldgType", col="BldgType",
    data=df, scatter_kws={"edgecolor": "w"}, col_wrap=3, height=4,
)
# Answer: GrLivArea shows a clear interaction (the trend lines differ per
# BldgType). MoSold does not (the lines are almost the same).

print(mi_scores.head(10))
