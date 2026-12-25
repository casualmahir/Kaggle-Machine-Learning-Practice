# Kaggle Feature Engineering - Exercise: Target Encoding

import numpy as np
import pandas as pd
from category_encoders import MEstimateEncoder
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

# 1) Choose features for encoding
# Neighborhood: most categories of any feature, and several are rare.
# SaleType, MSSubClass, Exterior1st, Exterior2nd are good candidates too.
print(df.select_dtypes(["object"]).nunique())
print(df["SaleType"].value_counts())

# Encoding split (20%) and training split. The encoder is fit on data held
# out from the model's training set to avoid overfitting.
X_encode = df.sample(frac=0.20, random_state=0)
y_encode = X_encode.pop("SalePrice")

X_pretrain = df.drop(X_encode.index)
y_train = X_pretrain.pop("SalePrice")

# 2) Apply M-estimate encoding to Neighborhood
encoder = MEstimateEncoder(cols=["Neighborhood"], m=1.0)
encoder.fit(X_encode, y_encode)
X_train = encoder.transform(X_pretrain, y_train)

X = df.copy()
y = X.pop("SalePrice")
score_base = score_dataset(X, y)
score_new = score_dataset(X_train, y_train)
print(f"Baseline Score: {score_base:.4f} RMSLE")        # 0.1434
print(f"Score with Encoding: {score_new:.4f} RMSLE")    # 0.1434

# 3) Overfitting with target encoders:
# encode a meaningless "Count" feature on the SAME data the model trains on
m = 0  # try 0, 1, 5, 50
X = df.copy()
y = X.pop("SalePrice")

X["Count"] = range(len(X))
X.loc[1, "Count"] = 0  # one duplicate value to get past MEstimateEncoder's checks

encoder = MEstimateEncoder(cols="Count", m=m)
X = encoder.fit_transform(X, y)

score = score_dataset(X, y)
print(f"Score: {score:.4f} RMSLE")  # 0.0375, almost perfect for a useless feature
# Count has no duplicates, so the mean-encoded Count is a copy of the target.
# It only "works" because the encoder and the model saw the same rows.
# Lesson: train the encoder and the model on separate data.
