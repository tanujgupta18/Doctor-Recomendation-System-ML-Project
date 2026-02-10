import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier


# ======================
# Load dataset
# ======================
df = pd.read_excel("dataset/diabetes_new.xlsx")


# ======================
# Drop useless columns
# ======================
df.drop(columns=["Pt initials", "Complications"], inplace=True)


# ======================
# Handle missing values
# ======================
df["Co-morbidities"] = df["Co-morbidities"].fillna("Unknown")
df["Medication"] = df["Medication"].fillna("None")
df["other"] = df["other"].fillna(df["other"].mode()[0])

num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())


# ======================
# Feature Engineering
# ======================
df["BMI_calc"] = df["Weight (kg)"] / ((df["Height (cm)"] / 100) ** 2)
df["glucose_hba1c_ratio"] = df["Fasting glucose (mg/dl)"] / (df["HbA1c"] + 1)
df["glucose_duration"] = df["Fasting glucose (mg/dl)"] * df["Duration of diabetes (YRS.)"]


# ======================
# Target conversion
# ======================
df["Neuropathy"] = (df["Neuropathy"] > 0).astype(int)


# ======================
# Split X and y
# ======================
X = df.drop(columns=["Neuropathy"])
y = df["Neuropathy"]

# ======================
# Preprocessing
# ======================
num_cols = X.select_dtypes(include=np.number).columns
cat_cols = X.select_dtypes(include="object").columns

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])


# ======================
# Train-test split
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)


# ======================
# Final Model (Random Forest)
# ======================
model = RandomForestClassifier(
    n_estimators=600,
    max_depth=None,
    min_samples_split=5,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# ensure backend folder exists
os.makedirs("backend", exist_ok=True)

joblib.dump(model, "backend/neuropathy_model.pkl")
joblib.dump(preprocessor, "backend/preprocessor.pkl")

print("Model & Preprocessor saved")

# ======================
# Evaluation
# ======================
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred) * 100

print(f"\nModel Accuracy: {acc:.2f}%\n")
print("Classification Report:\n")
print(classification_report(y_test, y_pred))
