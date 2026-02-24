from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd
from flask_cors import CORS
app = Flask(__name__)
CORS(app)


# =========================
# Load model & preprocessor
# =========================
model = joblib.load("neuropathy_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

print("✅ Model & Preprocessor loaded")


# =========================
# Home route (test)
# =========================
@app.route("/")
def home():
    return "Neuropathy Prediction API Running 🚀"


# =========================
# Prediction API
# =========================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # ===== Feature engineering =====
        data["BMI_calc"] = data["Weight (kg)"] / ((data["Height (cm)"]/100)**2)
        data["glucose_hba1c_ratio"] = data["Fasting glucose (mg/dl)"] / (data["HbA1c"] + 1)
        data["glucose_duration"] = data["Fasting glucose (mg/dl)"] * data["Duration of diabetes (YRS.)"]

        # ===== Convert to DataFrame (FIX) =====
        df_input = pd.DataFrame([data])

        values = preprocessor.transform(df_input)

        pred = model.predict(values)[0]
        prob = model.predict_proba(values)[0][1]

        return jsonify({
            "prediction": int(pred),
            "risk": "High Risk" if pred == 1 else "Low Risk",
            "probability": round(float(prob * 100), 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)})


# =========================
# Run server
# =========================
if __name__ == "__main__":
    app.run(debug=True)
