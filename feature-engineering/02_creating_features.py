# Kaggle Feature Engineering - Exercise: Creating Features

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor


# Helper from the course: 5-fold CV score (RMSLE) of an XGBoost model
def score_dataset(X, y, model=XGBRegressor()):
    # Label encoding for categoricals
    for colname in X.select_dtypes(["category", "object"]):
        X[colname], _ = X[colname].factorize()
    # Metric for the Housing competition is RMSLE
    score = cross_val_score(
        model, X, y, cv=5, scoring="neg_mean_squared_log_error",
    )
    score = -1 * score.mean()
    return np.sqrt(score)


df = pd.read_csv("../input/fe-course-data/ames.csv")
X = df.copy()
y = X.pop("SalePrice")

# 1) Mathematical transforms
X_1 = pd.DataFrame()
X_1["LivLotRatio"] = df.GrLivArea / df.LotArea
X_1["Spaciousness"] = (df.FirstFlrSF + df.SecondFlrSF) / df.TotRmsAbvGrd
X_1["TotalOutsideSF"] = (
    df.WoodDeckSF + df.OpenPorchSF + df.EnclosedPorch
    + df.Threeseasonporch + df.ScreenPorch
)

# 2) Interaction with a categorical: one-hot BldgType x GrLivArea
X_2 = pd.get_dummies(df.BldgType, prefix="Bldg")
X_2 = X_2.mul(df.GrLivArea, axis=0)

# 3) Count feature: how many kinds of outdoor areas a home has
X_3 = pd.DataFrame()
X_3["PorchTypes"] = df[[
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "Threeseasonporch",
    "ScreenPorch",
]].gt(0.0).sum(axis=1)

# 4) Break down a categorical: first word of MSSubClass
X_4 = pd.DataFrame()
X_4["MSClass"] = df.MSSubClass.str.split("_", n=1, expand=True)[0]

# 5) Grouped transform: median living area of the neighborhood
X_5 = pd.DataFrame()
X_5["MedNhbdArea"] = df.groupby("Neighborhood")["GrLivArea"].transform("median")

# Score the model with all the new features added
X_new = X.join([X_1, X_2, X_3, X_4, X_5])
print(score_dataset(X_new, y))  # 0.1395 RMSLE
