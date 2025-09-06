import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# load the dataset
data=pd.read_csv("housing.csv")
# next we have addded a column
data["income_cat"]=pd.cut(data["median_income"], bins=[0, 1.5, 3, 4.5, 6, np.inf], labels=[1, 2, 3, 4, 5])
# stratified shuffle split
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index,test_index in split.split(data,data["income_cat"]):
    strat_train_set = data.loc[train_index].drop("income_cat",axis=1)
    strat_test_set = data.loc[test_index].drop("income_cat",axis=1)

housing_main=strat_train_set.copy()
housing_test=strat_test_set.copy()
# separate features and labels
housing_labels=housing_main["median_house_value"].copy()# labels 
housing_main=housing_main.drop("median_house_value",axis=1)# features 
# now we have to separate numerical and categorical columns
num_attribs=housing_main.drop("ocean_proximity",axis=1).columns.to_list()
cat_attribs=["ocean_proximity"]
# create a pipeline for numerical attributes
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
# create a pipeline for categorical attributes
cat_pipeline = Pipeline([
    # ("ordinal", OrdinalEncoder())  # Use this if you prefer ordinal encoding
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
# combine both pipelines into a single column transformer
full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attribs),
    ("cat", cat_pipeline, cat_attribs),
])
housing_prepared = full_pipeline.fit_transform(housing_main)

# now we can train the models but bedore that we will create a function to evaluate the models

# lin_red=LinearRegression()
# lin_red.fit(housing_prepared, housing_labels)
# tree_rmses = -cross_val_score(
#     lin_red,
#     housing_prepared,
#     housing_labels,
#     scoring="neg_root_mean_squared_error",
#     cv=10
# )
# print(pd.Series(tree_rmses).describe())
# dec_red=DecisionTreeRegressor()
# dec_red.fit(housing_prepared, housing_labels)
# tree1_rmses = -cross_val_score(
#     dec_red,
#     housing_prepared,
#     housing_labels,
#     scoring="neg_root_mean_squared_error",
#     cv=10
# )
# print(pd.Series(tree1_rmses).describe())
RandomForest_reg=RandomForestRegressor()
RandomForest_reg.fit(housing_prepared, housing_labels)
tree2_rmses = -cross_val_score(
    RandomForest_reg,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
print(pd.Series(tree2_rmses).describe())
# dec_red=DecisionTreeRegressor()
# dec_red.fit(housing_prepared, housing_labels)
# dec_red.rmse=root_mean_squared_error(housing_labels, dec_red.predict(housing_prepared))
# print(f"Decision Tree RMSE: {dec_red.rmse}")
# rf_reg=RandomForestRegressor()
# rf_reg.fit(housing_prepared, housing_labels)
# rf_reg.rmse=root_mean_squared_error(housing_labels, rf_reg.predict(housing_prepared))
# print(f"Random Forest RMSE: {rf_reg.rmse}")
# you will see that the error in the decision tree classiffier will be 0 beacuse it is overfitting the data
# so we will do crossvalidation and then again analyze it 

# after cross validation we will see that the error is not 0 and it is around 50000
# we can also use the trained model to make predictions on the test set
