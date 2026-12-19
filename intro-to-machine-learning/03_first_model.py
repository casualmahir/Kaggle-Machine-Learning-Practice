import pandas as pd
from sklearn.tree import DecisionTreeRegressor

iowa_file_path = '../input/home-data-for-ml-course/train.csv'
home_data = pd.read_csv(iowa_file_path)

# Step 1: prediction target
print(home_data.columns)
y = home_data.SalePrice

# Step 2: features
feature_names = ["LotArea", "YearBuilt", "1stFlrSF", "2ndFlrSF",
                 "FullBath", "BedroomAbvGr", "TotRmsAbvGrd"]
X = home_data[feature_names]
print(X.describe())
print(X.head())

# Step 3: specify and fit the model
iowa_model = DecisionTreeRegressor(random_state=1)
iowa_model.fit(X, y)

# Step 4: predictions
predictions = iowa_model.predict(X)
print(predictions)

# Compare the first predictions with the real prices
print(iowa_model.predict(X.head()))
print(y.head().tolist())
