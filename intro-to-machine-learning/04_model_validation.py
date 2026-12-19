import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

iowa_file_path = '../input/home-data-for-ml-course/train.csv'
home_data = pd.read_csv(iowa_file_path)
y = home_data.SalePrice
feature_columns = ['LotArea', 'YearBuilt', '1stFlrSF', '2ndFlrSF',
                   'FullBath', 'BedroomAbvGr', 'TotRmsAbvGrd']
X = home_data[feature_columns]

# Step 1: split the data into training and validation sets
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

# Step 2: specify and fit the model on the training data only
iowa_model = DecisionTreeRegressor(random_state=1)
iowa_model.fit(train_X, train_y)

# Step 3: predict on the validation data
val_predictions = iowa_model.predict(val_X)
print(val_predictions[:5])
print(val_y.head().tolist())

# Step 4: mean absolute error on the validation data
val_mae = mean_absolute_error(val_y, val_predictions)
print(val_mae)
