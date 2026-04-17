import json
import warnings
import pickle
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

print("=" * 60)
print("1 / 3  Training Rainfall Model …")

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

RAIN_CSV = "rainfall_in_india_1901-2015.csv"
df_rain = pd.read_csv(RAIN_CSV, na_values='NA')
df_rain.dropna(how='any', inplace=True)

feature_columns = ['SUBDIVISION', 'YEAR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP']
X = df_rain[feature_columns]
y = df_rain['ANNUAL']

numeric_transformer    = Pipeline(steps=[('scaler', StandardScaler())])
categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer,    ['YEAR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP']),
    ('cat', categorical_transformer, ['SUBDIVISION'])
])

rainfall_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor',    Ridge(alpha=0.01))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rainfall_model.fit(X_train, y_train)
print(f"   R² (test): {r2_score(y_test, rainfall_model.predict(X_test)):.4f}")
pickle.dump(rainfall_model, open('Rainfall_Ridge.sav', 'wb'))
print("   Saved: Rainfall_Ridge.sav")

print("=" * 60)
print("2 / 3  Training Crop Recommendation Model …")

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

CROP_CSV = "Crop_recommendation.csv"
df_crop  = pd.read_csv(CROP_CSV)

features = df_crop[["N", "P", "K", "ph", "temperature", "humidity", "rainfall"]]
target   = df_crop["label"]

X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.3, random_state=2)

RF = RandomForestClassifier(n_estimators=20, random_state=0)
RF.fit(X_train, y_train)
print(f"   Accuracy (test): {accuracy_score(y_test, RF.predict(X_test)):.4f}")
pickle.dump(RF, open('RF_Crop.sav', 'wb'))
print("   Saved: RF_Crop.sav")

print("=" * 60)
print("3 / 3  Training Crop Yield Model …")

from sklearn.ensemble import VotingRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error

YIELD_CSV = "crop_production.csv"
df = pd.read_csv(YIELD_CSV)

df = df.drop(columns=["Unnamed: 0", "N", "K", "P"])
df.rename(columns={
    'Crop_Type':        'Season',
    'State_Name':       'State',
    'rainfall':         'Rainfall',
    'temperature':      'Temperature',
    'Area_in_hectares': 'Area',
    'Production_in_tons': 'Production',
    'Yield_ton_per_hec': 'Yield'
}, inplace=True)

threshold = 100
count = df['Crop'].value_counts()
df = df[df['Crop'].isin(count[count >= threshold].index)]

for cat_col in ["Season", "Crop", "State"]:
    dummies = pd.get_dummies(df[cat_col], drop_first=True)
    df = pd.concat([df, dummies], axis=1)
df = df.drop(columns=["Season", "Crop", "State"])
df = df.loc[:, ~df.columns.duplicated()]

df = df[df['Area'] <= 5000]
count = df['Area'].value_counts()
df = df[df['Area'].isin(count[count >= 50].index)]

df['Production'] = df['Production'].apply(lambda x: np.log(x) if x > 0 else 0)
df['Area']       = df['Area'].apply(lambda x: np.log(x) if x > 0 else 0)

for col in ['pH', 'Rainfall', 'Area', 'Production']:
    p25, p75 = df[col].quantile(0.25), df[col].quantile(0.75)
    df = df[df[col] < p75 + 1.5 * (p75 - p25)]

p25, p75 = df['pH'].quantile(0.25), df['pH'].quantile(0.75)
df = df[df['pH'] > p25 - 1.2 * (p75 - p25)]

X = df.drop(columns=['Yield'])
Y = df['Yield']
print(f"   Training shape: {X.shape}")

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

xgb = XGBRegressor(
    colsample_bytree=1.0, gamma=0.1, learning_rate=0.1,
    max_depth=3, n_estimators=300, subsample=1.0, verbosity=0)
cbr = CatBoostRegressor(
    learning_rate=0.1, l2_leaf_reg=3, iterations=300,
    depth=8, border_count=50, bagging_temperature=0, verbose=False)
dtr = DecisionTreeRegressor()

ensemble = VotingRegressor(estimators=[('xgb', xgb), ('cbr', cbr), ('dtr', dtr)])
ensemble.fit(X_train, Y_train)

Y_pred = ensemble.predict(X_test)
print(f"   R² (test): {r2_score(Y_test, Y_pred):.4f}")
print(f"   MAE:       {mean_absolute_error(Y_test, Y_pred):.4f}")

joblib.dump(ensemble, 'voting_yield.sav')
print("   Saved: voting_yield.sav")

with open('yield_feature_columns.json', 'w') as f:
    json.dump(list(X.columns), f, indent=2)
print("   Saved: yield_feature_columns.json")

print("=" * 60)
print("All models trained and saved successfully!")