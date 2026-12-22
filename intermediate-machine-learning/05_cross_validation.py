import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score

# Read the data
train_data = pd.read_csv('../input/train.csv', index_col='Id')
test_data = pd.read_csv('../input/test.csv', index_col='Id')

# Remove rows with missing target, separate target from predictors
train_data.dropna(axis=0, subset=['SalePrice'], inplace=True)
y = train_data.SalePrice
train_data.drop(['SalePrice'], axis=1, inplace=True)

# Select numeric columns only
numeric_cols = [cname for cname in train_data.columns
                if train_data[cname].dtype in ['int64', 'float64']]
X = train_data[numeric_cols].copy()
X_test = test_data[numeric_cols].copy()

# Step 1: average MAE over 3 cross-validation folds
def get_score(n_estimators):
    """Return the average MAE over 3 CV folds of a random forest model.

    Keyword argument:
    n_estimators -- the number of trees in the forest
    """
    my_pipeline = Pipeline(steps=[
        ('preprocessor', SimpleImputer()),
        ('model', RandomForestRegressor(n_estimators, random_state=0))
    ])
    scores = -1 * cross_val_score(my_pipeline, X, y, cv=3,
                                  scoring='neg_mean_absolute_error')
    return scores.mean()

# Step 2: test eight values for the number of trees: 50, 100, ..., 400
results = {}
for i in range(1, 9):
    results[50 * i] = get_score(50 * i)

plt.plot(list(results.keys()), list(results.values()))
plt.xlabel('n_estimators')
plt.ylabel('Average MAE (3-fold CV)')
plt.show()

# Step 3: the best value is the one with the lowest average MAE
n_estimators_best = min(results, key=results.get)
print('Best n_estimators:', n_estimators_best)  # 200
