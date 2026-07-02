from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
import os
import sys

from analytics import (
    calculate_kpis,
    dataset_summary,
    dataset_preview,
    create_dashboard_charts,
    dashboard_statistics,
    probability_gauge,
    generate_insights
)

# -----------------------------------------------------
# Flask Application Configuration
# -----------------------------------------------------

app = Flask(__name__)

# -----------------------------------------------------
# Resource Path Helper
# -----------------------------------------------------

def resource_path(*parts):
    """
    Returns the correct resource path for both
    development and PyInstaller executable.
    """

    if getattr(sys, "frozen", False):
        base_path = getattr(sys, "_MEIPASS", os.path.abspath(os.path.dirname(sys.executable)))
    else:
        base_path = os.path.abspath(os.path.dirname(__file__))

    return os.path.join(base_path, *parts)


# -----------------------------------------------------
# Project Files
# -----------------------------------------------------

DATA_PATH = resource_path("data", "heart_cleaned.csv")
MODEL_PATH = resource_path("models", "chd_model.pkl")

print("DATA_PATH :", DATA_PATH)
print("DATA EXISTS:", os.path.exists(DATA_PATH))

print("MODEL_PATH:", MODEL_PATH)
print("MODEL EXISTS:", os.path.exists(MODEL_PATH))

print("=" * 70)
print("Heart Disease Analytics")
print("=" * 70)
print("DATA PATH :", DATA_PATH)
print("MODEL PATH:", MODEL_PATH)
print("DATA EXISTS :", os.path.exists(DATA_PATH))
print("MODEL EXISTS:", os.path.exists(MODEL_PATH))
print("=" * 70)

# -----------------------------------------------------
# Load Dataset
# -----------------------------------------------------

try:

    df = pd.read_csv(DATA_PATH)

    print("✓ Dataset loaded successfully.")

except Exception as e:

    print("✗ Dataset loading failed")
    print(e)

    df = pd.DataFrame()


# -----------------------------------------------------
# Load Machine Learning Model
# -----------------------------------------------------

try:

    model = joblib.load(MODEL_PATH)

    print("✓ Machine Learning model loaded successfully.")

except Exception as e:

    print("✗ Model loading failed")
    print(e)

    model = None


# -----------------------------------------------------
# Routes
# -----------------------------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# -----------------------------------------------------
# Dashboard
# -----------------------------------------------------

@app.route("/dashboard")
def dashboard():

    if df.empty:
        return "Dataset not found."

    kpis = calculate_kpis(df)

    summary = dataset_summary(df)

    preview = dataset_preview(df)

    charts = create_dashboard_charts(df)

    analytics = dashboard_statistics(df)

    return render_template(

        "dashboard.html",

        kpis=kpis,

        summary=summary,

        preview=preview,

        charts=charts,

        analytics=analytics

    )


# -----------------------------------------------------
# Prediction
# -----------------------------------------------------

@app.route("/prediction", methods=["GET", "POST"])
def prediction():

    prediction = None
    probability = None
    gauge = None
    risk_level = None
    recommendations = []
    error_message = None

    if request.method == "POST":

        try:

            input_data = pd.DataFrame([{

                "male": int(request.form["male"]),
                "age": float(request.form["age"]),
                "education": int(request.form["education"]),
                "currentSmoker": int(request.form["currentSmoker"]),
                "cigsPerDay": float(request.form["cigsPerDay"]),
                "BPMeds": int(request.form["BPMeds"]),
                "prevalentStroke": int(request.form["prevalentStroke"]),
                "prevalentHyp": int(request.form["prevalentHyp"]),
                "diabetes": int(request.form["diabetes"]),
                "totChol": float(request.form["totChol"]),
                "sysBP": float(request.form["sysBP"]),
                "diaBP": float(request.form["diaBP"]),
                "BMI": float(request.form["BMI"]),
                "heartRate": float(request.form["heartRate"]),
                "glucose": float(request.form["glucose"])

            }])

            prediction = int(model.predict(input_data)[0])

            probability = float(model.predict_proba(input_data)[0][1])

            gauge = probability_gauge(probability)

            if probability < 0.30:

                risk_level = "Low Risk"

                recommendations = [

                    "Maintain a healthy diet.",

                    "Exercise at least 150 minutes per week.",

                    "Continue regular health check-ups."

                ]

            elif probability < 0.70:

                risk_level = "Moderate Risk"

                recommendations = [

                    "Monitor blood pressure regularly.",

                    "Reduce smoking and alcohol consumption.",

                    "Improve diet and increase physical activity.",

                    "Consult a healthcare professional."

                ]

            else:

                risk_level = "High Risk"

                recommendations = [

                    "Consult a cardiologist as soon as possible.",

                    "Closely monitor blood pressure and cholesterol.",

                    "Follow prescribed medications.",

                    "Adopt a heart-healthy lifestyle immediately."

                ]

        except Exception as e:

            error_message = str(e)

    return render_template(

        "prediction.html",

        prediction=prediction,

        probability=probability,

        gauge=gauge,

        risk_level=risk_level,

        recommendations=recommendations,

        error_message=error_message

    )
# -----------------------------------------------------
# Insights
# -----------------------------------------------------

@app.route("/insights")
def insights():

    if df.empty:
        return "Dataset not found."

    insights_data = generate_insights(df)

    return render_template(
        "insights.html",
        insights=insights_data
    )


# -----------------------------------------------------
# About
# -----------------------------------------------------

@app.route("/about")
def about():

    return render_template("about.html")


# -----------------------------------------------------
# Contact
# -----------------------------------------------------

@app.route("/contact")
def contact():

    return render_template("contact.html")


# -----------------------------------------------------
# Custom Error Pages
# -----------------------------------------------------

@app.errorhandler(404)
def page_not_found(error):

    return render_template("404.html"), 404


@app.errorhandler(500)
def internal_server_error(error):

    return render_template("500.html"), 500


# -----------------------------------------------------
# Run Application
# -----------------------------------------------------

if __name__ == "__main__":

    import threading
    import webbrowser
    import time

    def open_browser():
        time.sleep(2)
        webbrowser.open("http://127.0.0.1:5000")

    threading.Thread(target=open_browser).start()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )