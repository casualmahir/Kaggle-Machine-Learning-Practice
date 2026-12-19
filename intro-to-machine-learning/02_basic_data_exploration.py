import pandas as pd

# Step 1: load the Iowa housing data
iowa_file_path = '../input/home-data-for-ml-course/train.csv'
home_data = pd.read_csv(iowa_file_path)

# Step 2: review the data
print(home_data.describe())

avg_lot_size = round(home_data['LotArea'].mean())  # 10517
newest_home_age = 2026 - home_data['YearBuilt'].max()  # 16 (newest house built in 2010)
print(avg_lot_size, newest_home_age)
