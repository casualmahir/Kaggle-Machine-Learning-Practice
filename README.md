# Kaggle Machine Learning Practice

My exercise code from Kaggle Learn's **Intro to Machine Learning** course, using scikit-learn and the Iowa house prices data.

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

## What I learned

- A model must be tested on data it has not seen. Predictions on the training data look perfect and tell you nothing.
- A tree that is too deep overfits and one that is too shallow underfits. I chose the size by comparing validation errors.
- Averaging many trees (a random forest) cut the error by about a quarter compared with one unlimited tree.

## Notes

- The code runs inside Kaggle notebooks. The data is not included, so the file paths only work there.
- Lessons 2 to 7 are the same exercises, with the course's setup and checking code removed.
- Next: Kaggle's Intermediate Machine Learning (missing values, categorical data, pipelines, cross-validation).

Part of my [mobile-first AI/ML roadmap](https://github.com/casualmahir/mobile-ai-roadmap).
