# Kaggle Machine Learning Practice

My exercise code from Kaggle Learn's **Intro to Machine Learning**, **Intermediate Machine Learning** and **Feature Engineering** courses, using scikit-learn, XGBoost, PCA and the Iowa house prices data.

## Intro to Machine Learning

| File | Lesson | What it does |
|---|---|---|
| `02_basic_data_exploration.py` | Basic Data Exploration | Load the data and read its summary statistics |
| `03_first_model.py` | Your First Machine Learning Model | Choose a target and features, fit a `DecisionTreeRegressor` |
| `04_model_validation.py` | Model Validation | Split the data and measure mean absolute error on unseen data |
| `05_underfitting_overfitting.py` | Underfitting and Overfitting | Try different `max_leaf_nodes` values and pick the best |
| `06_random_forests.py` | Random Forests | Replace the single tree with a `RandomForestRegressor` |
| `07_competition.py` | Machine Learning Competitions | Train on all the data and write a Kaggle submission |

Lesson 1 ("How Models Work") has no exercise, so there is no file for it.

## Results (validation mean absolute error, same train/validation split)

| Model | MAE |
|---|---|
| Decision tree, no limit on leaves | 29,653 |
| Decision tree, 100 leaf nodes | 27,283 |
| Random forest | 21,857 |

Housing Prices Competition for Kaggle Learn Users: public score (MAE) **20,987**.

## Intermediate Machine Learning

The code is in `intermediate-machine-learning/`.

| File | Topic |
|---|---|
| `01_introduction.py` | Comparing five random forests |
| `02_missing_values.py` | Dropping columns vs mean and median imputation |
| `03_categorical_variables.py` | Dropping, ordinal and one-hot encoding |
| `04_pipelines.py` | Preprocessing and model in one pipeline |
| `05_cross_validation.py` | Choosing the number of trees with cross-validation |
| `06_xgboost.py` | Gradient boosting with XGBoost |
| `07_data_leakage.py` | Notes on target leakage and train-test contamination |

### Results (validation MAE, 80/20 split, `random_state=0`)

The exercises use different sets of columns, so compare numbers only within the same exercise.

| Exercise | Approach | MAE |
|---|---|---|
| Introduction | Best of five random forests (model 3) | 23,528 |
| Missing values | Drop columns with missing values | 17,838 |
| Missing values | Mean imputation | 18,063 |
| Missing values | Median imputation | 17,792 |
| Categorical variables | Drop categorical columns | 17,838 |
| Categorical variables | Ordinal encoding | 17,098 |
| Categorical variables | One-hot encoding | 17,525 |
| Pipelines | Tutorial pipeline | 17,615 |
| Pipelines | My pipeline | 17,540 |
| Cross-validation | Best number of trees (3-fold) | 200 |
| XGBoost | Default parameters | 18,162 |
| XGBoost | 1000 trees, learning rate 0.05 | 17,224 |
| XGBoost | One tree (deliberately bad) | 42,679 |

## Feature Engineering

Exercises from Kaggle's Feature Engineering course, all on the Ames housing data. Folder: `feature-engineering/`.

| File | Topic |
|---|---|
| `01_mutual_information.py` | Ranking features by mutual information, finding interactions |
| `02_creating_features.py` | Ratios, sums, interactions, counts, grouped transforms |
| `03_clustering_with_k_means.py` | Cluster labels and cluster-distance features |
| `04_principal_component_analysis.py` | Loadings, PCA features, outlier detection |
| `05_target_encoding.py` | M-estimate encoding and why it overfits |

### Results (XGBoost, 5-fold CV, RMSLE, lower is better)

| Experiment | RMSLE |
|---|---|
| Baseline (original features) | 0.1434 |
| Created features (ratios, sums, counts, grouped median) | 0.1395 |
| K-means cluster labels | 0.1424 |
| Cluster labels + centroid distances | 0.1382 |
| PCA components added | 0.1386 |
| Target encoding of `Neighborhood` | 0.1434 (no gain) |
| Target encoding fit on the same data (overfitting demo) | 0.0375 (fake) |

## What I learned

- A model must be tested on data it has not seen. Predictions on the training data look perfect and tell you nothing.
- A tree that is too deep overfits and one that is too shallow underfits. I chose the size by comparing validation errors.
- Averaging many trees (a random forest) cut the error by about a quarter compared with one unlimited tree.
- Missing values: more complex is not always better. Median imputation beat mean imputation here, and dropping the columns was close behind.
- Categorical data must be encoded. Ordinal encoding fails if the validation data has categories the training data lacks, and one-hot encoding is only practical for columns with few unique values.
- A pipeline keeps preprocessing and the model together, so the same steps are applied to training, validation and test data.
- Cross-validation gives a steadier estimate than a single split, and I used it to choose the number of trees.
- XGBoost's parameters matter a lot: one tree gave an error of 42,679, the defaults 18,162.
- Data leakage: a feature is a problem if it would not be known at the moment of prediction.
- Mutual information is a quick way to rank features; the top Ames features were quality, location, size and year.
- Good new features were small gains here (best: 0.1434 to 0.1382), so every idea needs a score check.
- PCA loadings show what a component means (PC1 was a "size" component), and the extremes of a component can reveal outliers such as partial sales.
- Target encoding must be fit on data the model does not train on, otherwise a meaningless feature can look perfect.
## Notes

- The code runs inside Kaggle notebooks. The data is not included, so the file paths only work there.
- The code files are the course exercises with the course's setup and checking code removed.
- Next: Kaggle's Intro to SQL (in [Kaggle-Data-Science-Practice](https://github.com/casualmahir/Kaggle-Data-Science-Practice)), then my first end-to-end project.

Part of my [mobile-first AI/ML roadmap](https://github.com/casualmahir/mobile-ai-roadmap).
