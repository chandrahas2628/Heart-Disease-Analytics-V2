"""
analytics.py
-------------
Dashboard analytics module for the Heart Disease Analytics application.

Responsibilities:
- KPI calculations
- Dataset summary
- Dataset preview
- Plotly chart generation

Author: Chandrahas
"""

import pandas as pd
import plotly.express as px
import plotly.io as pio
import numpy as np
import joblib
import plotly.graph_objects as go
import os
import sys

def resource_path(*parts):
    
    if getattr(sys, "frozen", False):
        base = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    else:
        base = os.path.abspath(os.path.dirname(__file__))

    return os.path.join(base, *parts)  
DATA_PATH = resource_path("data", "heart_cleaned.csv")
MODEL_PATH = resource_path("models", "chd_model.pkl")    
# ==========================================================
# KPI CALCULATIONS
# ==========================================================

def calculate_kpis(df):
    """
    Calculate dashboard KPI values.

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    dict
    """

    total_patients = len(df)

    chd_cases = int(df["TenYearCHD"].sum())

    avg_age = round(df["age"].mean(), 1)

    avg_bmi = round(df["BMI"].mean(), 1)

    male_patients = int(df["male"].sum())

    female_patients = total_patients - male_patients

    chd_percentage = round(
        (chd_cases / total_patients) * 100,
        2
    )

    return {

        "total_patients": total_patients,

        "chd_cases": chd_cases,

        "average_age": avg_age,

        "average_bmi": avg_bmi,

        "male_patients": male_patients,

        "female_patients": female_patients,

        "chd_percentage": chd_percentage

    }


# ==========================================================
# DATASET SUMMARY
# ==========================================================

def dataset_summary(df):
    """
    Return summary information.
    """

    return {

        "rows": df.shape[0],

        "columns": df.shape[1],

        "features": df.shape[1] - 1,

        "target": "TenYearCHD"

    }


# ==========================================================
# DATASET PREVIEW
# ==========================================================

def dataset_preview(df, rows=10):
    """
    Return first rows for HTML table.
    """

    return df.head(rows).to_html(

        classes="table table-striped table-hover",

        index=False,

        border=0

    )


# ==========================================================
# INTERNAL CHART HELPER
# ==========================================================

def _figure_to_html(fig):
    """
    Convert Plotly figure into embeddable HTML.
    """

    fig.update_layout(

        template="plotly_white",

        title_x=0.5,

        margin=dict(

            l=20,

            r=20,

            t=60,

            b=20

        )

    )

    return pio.to_html(

        fig,

        include_plotlyjs=False,

        full_html=False

    )


# ==========================================================
# CHD DISTRIBUTION
# ==========================================================

def chd_distribution_chart(df):

    chart = (

        df["TenYearCHD"]

        .value_counts()

        .rename(index={0: "No CHD", 1: "CHD"})

        .reset_index()

    )

    chart.columns = [

        "Status",

        "Count"

    ]

    fig = px.pie(

        chart,

        names="Status",

        values="Count",

        hole=0.45,

        color="Status",

        color_discrete_map={

            "No CHD": "#20C997",

            "CHD": "#DC3545"

        },

        title="CHD Distribution"

    )

    fig.update_traces(

        textposition="inside",

        textinfo="percent+label"

    )

    return _figure_to_html(fig)


# ==========================================================
# AGE DISTRIBUTION
# ==========================================================

def age_distribution_chart(df):

    fig = px.histogram(

        df,

        x="age",

        nbins=20,

        title="Age Distribution"

    )

    return _figure_to_html(fig)


# ==========================================================
# GENDER VS CHD
# ==========================================================

def gender_vs_chd_chart(df):

    data = (

        df.groupby(["male", "TenYearCHD"])

        .size()

        .reset_index(name="Count")

    )

    data["Gender"] = data["male"].map({

        1: "Male",

        0: "Female"

    })

    data["CHD"] = data["TenYearCHD"].map({

        1: "CHD",

        0: "No CHD"

    })

    fig = px.bar(

        data,

        x="Gender",

        y="Count",

        color="CHD",

        barmode="group",

        title="Gender vs CHD"

    )

    return _figure_to_html(fig)

# ==========================================================
# BMI DISTRIBUTION
# ==========================================================

def bmi_distribution_chart(df):
    """
    BMI distribution histogram.
    """

    fig = px.histogram(
        df,
        x="BMI",
        nbins=25,
        color_discrete_sequence=["#0D6EFD"],
        title="BMI Distribution"
    )

    fig.update_layout(
        xaxis_title="BMI",
        yaxis_title="Number of Patients"
    )

    return _figure_to_html(fig)


# ==========================================================
# TOTAL CHOLESTEROL DISTRIBUTION
# ==========================================================

def cholesterol_distribution_chart(df):
    """
    Total cholesterol distribution.
    """

    fig = px.histogram(
        df,
        x="totChol",
        nbins=30,
        color_discrete_sequence=["#DC3545"],
        title="Total Cholesterol Distribution"
    )

    fig.update_layout(
        xaxis_title="Total Cholesterol",
        yaxis_title="Number of Patients"
    )

    return _figure_to_html(fig)


# ==========================================================
# SMOKING VS CHD
# ==========================================================

def smoking_vs_chd_chart(df):
    """
    Compare smokers and non-smokers with CHD outcome.
    """

    data = (
        df.groupby(["currentSmoker", "TenYearCHD"])
        .size()
        .reset_index(name="Count")
    )

    data["Smoking"] = data["currentSmoker"].map({
        0: "Non-Smoker",
        1: "Smoker"
    })

    data["CHD"] = data["TenYearCHD"].map({
        0: "No CHD",
        1: "CHD"
    })

    fig = px.bar(
        data,
        x="Smoking",
        y="Count",
        color="CHD",
        barmode="group",
        title="Smoking Status vs CHD",
        color_discrete_map={
            "No CHD": "#20C997",
            "CHD": "#DC3545"
        }
    )

    fig.update_layout(
        xaxis_title="Smoking Status",
        yaxis_title="Patients"
    )

    return _figure_to_html(fig)


# ==========================================================
# DIABETES VS CHD
# ==========================================================

def diabetes_vs_chd_chart(df):
    """
    Diabetes and CHD comparison.
    """

    data = (
        df.groupby(["diabetes", "TenYearCHD"])
        .size()
        .reset_index(name="Count")
    )

    data["Diabetes"] = data["diabetes"].map({
        0: "No Diabetes",
        1: "Diabetes"
    })

    data["CHD"] = data["TenYearCHD"].map({
        0: "No CHD",
        1: "CHD"
    })

    fig = px.bar(
        data,
        x="Diabetes",
        y="Count",
        color="CHD",
        barmode="group",
        title="Diabetes vs CHD",
        color_discrete_map={
            "No CHD": "#198754",
            "CHD": "#DC3545"
        }
    )

    fig.update_layout(
        xaxis_title="Diabetes",
        yaxis_title="Patients"
    )

    return _figure_to_html(fig)


# ==========================================================
# HYPERTENSION VS CHD
# ==========================================================

def hypertension_vs_chd_chart(df):
    """
    Hypertension comparison using prevalentHyp.
    """

    data = (
        df.groupby(["prevalentHyp", "TenYearCHD"])
        .size()
        .reset_index(name="Count")
    )

    data["Hypertension"] = data["prevalentHyp"].map({
        0: "Normal",
        1: "Hypertension"
    })

    data["CHD"] = data["TenYearCHD"].map({
        0: "No CHD",
        1: "CHD"
    })

    fig = px.bar(
        data,
        x="Hypertension",
        y="Count",
        color="CHD",
        barmode="group",
        title="Hypertension vs CHD",
        color_discrete_map={
            "No CHD": "#20C997",
            "CHD": "#DC3545"
        }
    )

    fig.update_layout(
        xaxis_title="Blood Pressure Status",
        yaxis_title="Patients"
    )

    return _figure_to_html(fig)


# ==========================================================
# PHYSICAL ACTIVITY VS CHD
# ==========================================================

def physical_activity_chart(df):
    """
    Physical activity represented using education level
    (Framingham dataset does not contain exercise data).
    """

    data = (
        df.groupby(["education", "TenYearCHD"])
        .size()
        .reset_index(name="Count")
    )

    data["CHD"] = data["TenYearCHD"].map({
        0: "No CHD",
        1: "CHD"
    })

    fig = px.bar(
        data,
        x="education",
        y="Count",
        color="CHD",
        barmode="group",
        title="Education Level vs CHD",
        color_discrete_map={
            "No CHD": "#20C997",
            "CHD": "#DC3545"
        }
    )

    fig.update_layout(
        xaxis_title="Education Level",
        yaxis_title="Patients"
    )

    return _figure_to_html(fig)

# ==========================================================
# CORRELATION HEATMAP
# ==========================================================

def correlation_heatmap(df):
    """
    Display correlation among all numerical features.
    """

    corr = df.corr(numeric_only=True).round(2)

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        aspect="auto",
        title="Correlation Heatmap"
    )

    fig.update_layout(
        xaxis_title="Features",
        yaxis_title="Features"
    )

    return _figure_to_html(fig)


# ==========================================================
# AGE GROUP ANALYSIS
# ==========================================================

def age_group_chart(df):
    """
    CHD cases by age group.
    """

    data = df.copy()

    data["Age Group"] = pd.cut(
        data["age"],
        bins=[30, 40, 50, 60, 70],
        labels=[
            "30-40",
            "40-50",
            "50-60",
            "60-70"
        ]
    )

    grouped = (
        data.groupby("Age Group")["TenYearCHD"]
        .sum()
        .reset_index()
    )

    fig = px.bar(
        grouped,
        x="Age Group",
        y="TenYearCHD",
        color="TenYearCHD",
        title="CHD Cases by Age Group",
        color_continuous_scale="Reds"
    )

    fig.update_layout(
        xaxis_title="Age Group",
        yaxis_title="CHD Cases"
    )

    return _figure_to_html(fig)


# ==========================================================
# BMI BOXPLOT
# ==========================================================

def bmi_boxplot(df):
    """
    BMI distribution by CHD status.
    """

    data = df.copy()

    data["CHD"] = data["TenYearCHD"].map({
        0: "No CHD",
        1: "CHD"
    })

    fig = px.box(
        data,
        x="CHD",
        y="BMI",
        color="CHD",
        title="BMI Distribution by CHD"
    )

    return _figure_to_html(fig)


# ==========================================================
# CHOLESTEROL BOXPLOT
# ==========================================================

def cholesterol_boxplot(df):
    """
    Cholesterol distribution by CHD.
    """

    data = df.copy()

    data["CHD"] = data["TenYearCHD"].map({
        0: "No CHD",
        1: "CHD"
    })

    fig = px.box(
        data,
        x="CHD",
        y="totChol",
        color="CHD",
        title="Cholesterol by CHD"
    )

    return _figure_to_html(fig)


# ==========================================================
# SYSTOLIC BP DISTRIBUTION
# ==========================================================

def systolic_bp_chart(df):
    """
    Systolic Blood Pressure distribution.
    """

    fig = px.histogram(
        df,
        x="sysBP",
        nbins=30,
        title="Systolic Blood Pressure Distribution",
        color_discrete_sequence=["#FD7E14"]
    )

    return _figure_to_html(fig)


# ==========================================================
# GLUCOSE DISTRIBUTION
# ==========================================================

def glucose_chart(df):
    """
    Blood glucose distribution.
    """

    fig = px.histogram(
        df,
        x="glucose",
        nbins=25,
        title="Glucose Distribution",
        color_discrete_sequence=["#6F42C1"]
    )

    return _figure_to_html(fig)


# ==========================================================
# HEART RATE DISTRIBUTION
# ==========================================================

def heart_rate_chart(df):
    """
    Heart rate histogram.
    """

    fig = px.histogram(
        df,
        x="heartRate",
        nbins=25,
        title="Heart Rate Distribution",
        color_discrete_sequence=["#20C997"]
    )

    return _figure_to_html(fig)

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

def feature_importance_chart(model, feature_names):
    """
    Generate feature importance chart from trained model.
    Supports RandomForest, DecisionTree, XGBoost and similar models.
    """

    if not hasattr(model, "feature_importances_"):
        return None

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Viridis",
        title="Feature Importance"
    )

    fig.update_layout(
        yaxis=dict(categoryorder="total ascending")
    )

    return _figure_to_html(fig)

# ==========================================================
# RISK FACTOR SUMMARY
# ==========================================================

def risk_factor_summary(df):
    """
    Calculate overall prevalence of major risk factors.
    """

    summary = {

        "Smoking (%)":
            round(df["currentSmoker"].mean()*100,2),

        "Diabetes (%)":
            round(df["diabetes"].mean()*100,2),

        "Hypertension (%)":
            round(df["prevalentHyp"].mean()*100,2),

        "Stroke History (%)":
            round(df["prevalentStroke"].mean()*100,2),

        "Average BMI":
            round(df["BMI"].mean(),2),

        "Average Cholesterol":
            round(df["totChol"].mean(),2),

        "Average Glucose":
            round(df["glucose"].mean(),2),

        "Average Heart Rate":
            round(df["heartRate"].mean(),2)

    }

    return summary


 # ==========================================================
# PREDICTION PROBABILITY GAUGE
# ==========================================================

def probability_gauge(probability):
    """
    Create probability gauge.
    """

    fig = go.Figure(go.Indicator(

        mode="gauge+number",

        value=probability*100,

        title={"text":"Heart Disease Risk (%)"},

        gauge={

            "axis":{"range":[0,100]},

            "bar":{"color":"red"},

            "steps":[

                {"range":[0,30],"color":"#20C997"},

                {"range":[30,70],"color":"#FFC107"},

                {"range":[70,100],"color":"#DC3545"}

            ]

        }

    ))

    return _figure_to_html(fig)   

# ==========================================================
# DASHBOARD ANALYTICS
# ==========================================================

def dashboard_statistics(df):

    model = load_model()

    feature_names = df.drop(columns=["TenYearCHD"]).columns

    return {

        "risk_summary": risk_factor_summary(df),

        "insights": generate_insights(df),

        "feature_chart":
            feature_importance_chart(
                model,
                feature_names
            )

    }

# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================
_MODEL = None

def load_model():
    global _MODEL

    if _MODEL is None:

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        _MODEL = joblib.load(MODEL_PATH)

    return _MODEL
# ==========================================================
# DASHBOARD CHART COLLECTION
# ==========================================================

def create_dashboard_charts(df):

    charts = {

        # Existing charts
        "chd_chart": chd_distribution_chart(df),
        "age_chart": age_distribution_chart(df),
        "gender_chart": gender_vs_chd_chart(df),

        # Lifestyle charts
        "bmi_chart": bmi_distribution_chart(df),
        "cholesterol_chart": cholesterol_distribution_chart(df),
        "smoking_chart": smoking_vs_chd_chart(df),
        "diabetes_chart": diabetes_vs_chd_chart(df),
        "hypertension_chart": hypertension_vs_chd_chart(df),
        "activity_chart": physical_activity_chart(df),

        # Advanced analytics
        "heatmap": correlation_heatmap(df),
        "age_group": age_group_chart(df),
        "bmi_box": bmi_boxplot(df),
        "cholesterol_box": cholesterol_boxplot(df),
        "bp_chart": systolic_bp_chart(df),
        "glucose_chart": glucose_chart(df),
        "heart_rate_chart": heart_rate_chart(df)

    }

    return charts
# ==========================================================
# DASHBOARD INSIGHTS
# ==========================================================

def generate_insights(df):
    """
    Generate analytical insights from the dataset.
    """

    total_patients = len(df)

    chd_cases = int(df["TenYearCHD"].sum())

    chd_percentage = round((chd_cases / total_patients) * 100, 2)

    avg_age = round(df["age"].mean(), 1)

    avg_bmi = round(df["BMI"].mean(), 1)

    male_percentage = round((df["male"].sum() / total_patients) * 100, 2)

    female_percentage = round(100 - male_percentage, 2)

    smoker_percentage = round(
        (df["currentSmoker"].sum() / total_patients) * 100,
        2
    )

    diabetes_percentage = round(
        (df["diabetes"].sum() / total_patients) * 100,
        2
    )

    hypertension_percentage = round(
        (df["prevalentHyp"].sum() / total_patients) * 100,
        2
    )

    risk_factors = (
        df.corr(numeric_only=True)["TenYearCHD"]
        .drop("TenYearCHD")
        .sort_values(ascending=False)
        .head(5)
    )

    return {

        "total_patients": total_patients,

        "chd_cases": chd_cases,

        "chd_percentage": chd_percentage,

        "average_age": avg_age,

        "average_bmi": avg_bmi,

        "male_percentage": male_percentage,

        "female_percentage": female_percentage,

        "smoker_percentage": smoker_percentage,

        "diabetes_percentage": diabetes_percentage,

        "hypertension_percentage": hypertension_percentage,

        "risk_factors": risk_factors

    }