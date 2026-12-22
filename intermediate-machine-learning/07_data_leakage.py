# Exercise: Data Leakage
# This exercise is mostly questions, so these are my notes.
#
# Target leakage: a feature contains information that would not be available
# when the prediction is made (for example, the amount of leather actually
# used in a month, if it is only known after the month ends).
#
# Train-test contamination: information from the validation or test data
# leaks into training (for example, a surgeon's infection rate calculated
# from all surgeries, including the ones in the test set).
#
# A model with a suspiciously small error is a warning sign, not proof that
# the model is good. A better target (for example, the price change instead
# of the price) can show whether a model is actually useful.

# Step 5: which housing feature is most likely to leak the target?
# 1. Size of the house          - safe
# 2. Average sales price of homes in the same neighborhood
#                               - leaks if the home's own sale is included in the average
# 3. Latitude and longitude     - safe
# 4. Whether the house has a basement - safe
potential_leakage_feature = 2
