import pandas as pd
import joblib

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import MinMaxScaler

# ---------------- LOAD DATA ----------------
data = pd.read_csv("dataset.csv")   # put dataset.csv in project root

# Drop unused columns
if 'id' in data.columns:
    data.drop('id', axis=1, inplace=True)

# One-hot encoding
categorical_cols = [
    'gender', 'ever_married',
    'work_type', 'Residence_type',
    'smoking_status'
]

data_encoded = pd.get_dummies(data, columns=categorical_cols, drop_first=False)

X = data_encoded.drop('stroke', axis=1)

# ---------------- IMPUTER ----------------
imputer = IterativeImputer(random_state=0)
X_imputed = imputer.fit_transform(X)

# ---------------- SCALER ----------------
scaler = MinMaxScaler()
scaler.fit(X_imputed)

# ---------------- SAVE OBJECTS ----------------
joblib.dump(imputer, "stroke_imputer.pkl")
joblib.dump(scaler, "stroke_scaler.pkl")

print("✅ PKL files regenerated successfully")
