import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# ---------------- LOAD DATA ----------------
data = pd.read_csv("dataset.csv")

if 'id' in data.columns:
    data.drop('id', axis=1, inplace=True)

categorical_cols = [
    'gender', 'ever_married',
    'work_type', 'Residence_type',
    'smoking_status'
]

data = pd.get_dummies(data, columns=categorical_cols, drop_first=False)

X = data.drop('stroke', axis=1)
y = data['stroke']

# ---------------- IMPUTE ----------------
imputer = IterativeImputer(random_state=42)
X = imputer.fit_transform(X)

# ---------------- SCALE ----------------
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

joblib.dump(imputer, "stroke_imputer.pkl")
joblib.dump(scaler, "stroke_scaler.pkl")

# ---------------- TRAIN MODEL ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.1)

# ---------------- SAVE MODEL (IMPORTANT) ----------------
model.save("dnn5.h5")

print("✅ Model trained and saved as dnn5.h5")
