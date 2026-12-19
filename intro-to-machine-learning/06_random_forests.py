import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

iowa_file_path = '../input/home-data-for-ml-course/train.csv'
home_data = pd.read_csv(iowa_file_path)
y = home_data.SalePrice
features = ['LotArea', 'YearBuilt', '1stFlrSF', '2ndFlrSF',
            'FullBath', 'BedroomAbvGr', 'TotRmsAbvGrd']
X = home_data[features]
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

# Baseline: decision tree, no limit on leaves
tree = DecisionTreeRegressor(random_state=1)
tree.fit(train_X, train_y)
print("Tree, no max_leaf_nodes:", mean_absolute_error(val_y, tree.predict(val_X)))  # 29,653

# Tuned decision tree
tree = DecisionTreeRegressor(max_leaf_nodes=100, random_state=1)
tree.fit(train_X, train_y)
print("Tree, 100 leaf nodes:", mean_absolute_error(val_y, tree.predict(val_X)))  # 27,283

# Random forest
rf_model = RandomForestRegressor(random_state=1)
rf_model.fit(train_X, train_y)
rf_val_mae = mean_absolute_error(val_y, rf_model.predict(val_X))
print("Random forest:", rf_val_mae)  # about 21,857
