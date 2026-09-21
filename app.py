"""
Web interface for the Telecom Customer Churn Prediction System (issue #7).

Run `python train_model.py` first to generate churn_model.joblib, then:
    python app.py
and open http://127.0.0.1:5000
"""

import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from train_model import FEATURES, MODEL_PATH

app = Flask(__name__)

FORM_FIELDS = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
    "SeniorCitizen": ["0", "1"],
}

model = None
model_error = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model_error = (
        "No trained model found. Run `python train_model.py` first to "
        "generate churn_model.joblib."
    )


def build_risk_factors(form_data):
    """Rule-based churn-risk deltas for the dashboard breakdown view."""
    factors = []

    contract = form_data.get("Contract")
    if contract == "Month-to-month":
        factors.append({"label": "Month-to-month contract", "delta": 18, "direction": "up"})
    elif contract == "Two year":
        factors.append({"label": "Long-term contract", "delta": -12, "direction": "down"})

    tenure = form_data.get("tenure")
    if tenure not in (None, ""):
        try:
            tenure_value = float(tenure)
            if tenure_value < 12:
                factors.append({"label": "Short tenure", "delta": 16, "direction": "up"})
            elif tenure_value > 36:
                factors.append({"label": "Long tenure", "delta": -12, "direction": "down"})
        except ValueError:
            pass

    internet_service = form_data.get("InternetService")
    if internet_service == "Fiber optic":
        factors.append({"label": "Fiber optic service", "delta": 12, "direction": "up"})
    elif internet_service == "No":
        factors.append({"label": "No internet service", "delta": -8, "direction": "down"})

    payment_method = form_data.get("PaymentMethod")
    if payment_method == "Electronic check":
        factors.append({"label": "Electronic check billing", "delta": 10, "direction": "up"})
    elif payment_method in ["Bank transfer (automatic)", "Credit card (automatic)"]:
        factors.append({"label": "Auto payment", "delta": -8, "direction": "down"})

    monthly_charges = form_data.get("MonthlyCharges")
    if monthly_charges not in (None, ""):
        try:
            if float(monthly_charges) > 80:
                factors.append({"label": "High monthly charges", "delta": 7, "direction": "up"})
        except ValueError:
            pass

    if not factors:
        factors.append({"label": "Stable profile", "delta": -6, "direction": "down"})

    return factors[:4]


def build_interpretation(form_data, probability):
    """Provide a simple rule-based explanation using the submitted values."""
    hints = []

    contract = form_data.get("Contract")
    if contract == "Month-to-month":
        hints.append("a month-to-month contract")

    tenure = form_data.get("tenure")
    if tenure not in (None, ""):
        try:
            if float(tenure) < 12:
                hints.append("short tenure")
        except ValueError:
            pass

    monthly_charges = form_data.get("MonthlyCharges")
    if monthly_charges not in (None, ""):
        try:
            if float(monthly_charges) > 80:
                hints.append("higher monthly charges")
        except ValueError:
            pass

    payment_method = form_data.get("PaymentMethod")
    if payment_method == "Electronic check":
        hints.append("electronic check billing")

    internet_service = form_data.get("InternetService")
    if internet_service == "Fiber optic":
        hints.append("fiber optic service")

    total_charges = form_data.get("TotalCharges")
    if total_charges not in (None, ""):
        try:
            if float(total_charges) > 2000:
                hints.append("higher total charges")
        except ValueError:
            pass

    if not hints:
        return "This customer appears relatively stable with a balanced account profile."

    explanation = ", ".join(hints[:2])
    if probability >= 0.5:
        return (
            "This customer shows signs of high churn risk due to "
            f"{explanation}."
        )
    return (
        "This customer looks relatively stable, though "
        f"{explanation} may warrant monitoring."
    )


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        fields=FORM_FIELDS,
        prediction=None,
        probability=None,
        interpretation=None,
        risk_factors=[],
        error=model_error,
        values={},
    )


@app.route("/predict", methods=["POST"])
def predict():
    is_ajax = (
        request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or request.form.get("_ajax") == "1"
        or request.accept_mimetypes.accept_json
    )

    if model is None:
        error = model_error or "Unable to generate prediction. Please check the entered information and try again."
        if is_ajax:
            return jsonify({"success": False, "error": error}), 400
        return render_template(
            "index.html",
            fields=FORM_FIELDS,
            prediction=None,
            probability=None,
            interpretation=None,
            risk_factors=[],
            error=error,
            values=request.form,
        )

    try:
        row = {
            "gender": request.form["gender"],
            "Partner": request.form["Partner"],
            "Dependents": request.form["Dependents"],
            "InternetService": request.form["InternetService"],
            "Contract": request.form["Contract"],
            "PaymentMethod": request.form["PaymentMethod"],
            "SeniorCitizen": int(request.form["SeniorCitizen"]),
            "tenure": float(request.form["tenure"]),
            "MonthlyCharges": float(request.form["MonthlyCharges"]),
            "TotalCharges": float(request.form["TotalCharges"]),
        }
        X = pd.DataFrame([row], columns=FEATURES)

        pred = int(model.predict(X)[0])
        proba = float(model.predict_proba(X)[0][1])
        prediction = "Likely to churn" if pred == 1 else "Not likely to churn"
        interpretation = build_interpretation(request.form, proba)
        risk_factors = build_risk_factors(request.form)
        error = None
    except (KeyError, ValueError, TypeError):
        prediction = None
        proba = None
        interpretation = None
        risk_factors = []
        error = "Unable to generate prediction. Please check the entered information and try again."

    if is_ajax:
        if prediction is None or proba is None:
            return jsonify({"success": False, "error": error}), 400
        return jsonify(
            {
                "success": True,
                "prediction": prediction,
                "probability": round(proba, 4),
                "risk_percent": round(proba * 100, 1),
                "interpretation": interpretation,
                "risk_factors": risk_factors,
            }
        )

    return render_template(
        "index.html",
        fields=FORM_FIELDS,
        prediction=prediction,
        probability=proba,
        interpretation=interpretation,
        risk_factors=risk_factors,
        error=error,
        values=request.form,
    )


if __name__ == "__main__":
    app.run(debug=True)
