from flask import Flask, render_template, request
import joblib
import os
import pandas as pd
import plotly.express as px
import plotly.io as pio

app = Flask(__name__)

# ------------------ Load pre-trained objects ------------------
scaler = joblib.load("stroke_scaler.pkl")
imputer = joblib.load("stroke_imputer.pkl")

from keras.models import load_model
model = load_model("dnn5.h5", compile=False)

# One-hot encoded columns used during training
final_columns = [
    'age', 'hypertension', 'heart_disease', 'avg_glucose_level', 'bmi',
    'gender_Female', 'gender_Male', 'gender_Other',
    'ever_married_No', 'ever_married_Yes',
    'work_type_Govt_job', 'work_type_Never_worked', 'work_type_Private',
    'work_type_Self-employed', 'work_type_children',
    'Residence_type_Rural', 'Residence_type_Urban',
    'smoking_status_formerly smoked', 'smoking_status_never smoked',
    'smoking_status_smokes'
]

# ------------------ PAGE ROUTES ------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/risk")
def risk():
    return render_template("risk.html")

@app.route("/predict")
def predict():
    return render_template("predict.html")


# ------------------ PREDICT ROUTE ------------------
@app.route("/predict", methods=["POST"])
def predict_post():
    try:
        data = request.form

        input_data = {
            'age': float(data['age']),
            'hypertension': int(data['hypertension']),
            'heart_disease': int(data['heart_disease']),
            'avg_glucose_level': float(data['avg_glucose_level']),
            'bmi': float(data['bmi']),
            'gender_Female': 1 if data['gender'] == 'gender_Female' else 0,
            'gender_Male': 1 if data['gender'] == 'gender_Male' else 0,
            'gender_Other': 1 if data['gender'] == 'gender_Other' else 0,
            'ever_married_No': 1 if data['ever_married'] == 'ever_married_No' else 0,
            'ever_married_Yes': 1 if data['ever_married'] == 'ever_married_Yes' else 0,
            'work_type_Govt_job': 1 if data['work_type'] == 'work_type_Govt_job' else 0,
            'work_type_Never_worked': 1 if data['work_type'] == 'work_type_Never_worked' else 0,
            'work_type_Private': 1 if data['work_type'] == 'work_type_Private' else 0,
            'work_type_Self-employed': 1 if data['work_type'] == 'work_type_Self-employed' else 0,
            'work_type_children': 1 if data['work_type'] == 'work_type_children' else 0,
            'Residence_type_Rural': 1 if data['Residence_type'] == 'Residence_type_Rural' else 0,
            'Residence_type_Urban': 1 if data['Residence_type'] == 'Residence_type_Urban' else 0,
            'smoking_status_formerly smoked': 1 if data['smoking_status'] == 'smoking_status_formerly smoked' else 0,
            'smoking_status_never smoked': 1 if data['smoking_status'] == 'smoking_status_never smoked' else 0,
            'smoking_status_smokes': 1 if data['smoking_status'] == 'smoking_status_smokes' else 0,
        }

        df = pd.DataFrame([input_data])
        df = df[final_columns]

        df_imputed = imputer.transform(df)
        df_scaled = scaler.transform(df_imputed)

        prediction = float(model.predict(df_scaled)[0][0])

        # ------------------ RISK INTERPRETATION ------------------

        if prediction < 0.006:
            result = "Low Stroke Risk"

        elif prediction < 0.010:
            result = "Moderate Stroke Risk"

        else:
            result = "High Stroke Risk"

        advice = "Monitor blood pressure, maintain proper diet, reduce stress, and consult a doctor for preventive checkups."

        return render_template(
            "predict.html",
            prediction_text=f"{result}",
            score_text=f"Stroke Risk Score: {prediction:.3f}",
            advice_text=advice
        )

    except Exception as e:
        return render_template(
            "predict.html",
            prediction_text=f"Error: {str(e)}"
        )


# ------------------ EXCEL UPLOAD + EDA ------------------
@app.route("/excel_predict", methods=["GET"])
def excel_form():
    return render_template("excel_predict.html")


@app.route("/excel_predict", methods=["POST"])
def excel_predict():
    try:
        file = request.files["file"]
        df = pd.read_excel(file)

        needed_cols = [
            "age", "hypertension", "heart_disease", "avg_glucose_level", "bmi",
            "gender", "ever_married", "work_type",
            "Residence_type", "smoking_status"
        ]

        missing = [c for c in needed_cols if c not in df.columns]
        if missing:
            return render_template("excel_predict.html",
                                   results=[{"Error": f"Missing columns: {missing}"}])

        df_encoded = pd.get_dummies(df, columns=[
            "gender", "ever_married", "work_type", "Residence_type", "smoking_status"
        ])

        for col in final_columns:
            if col not in df_encoded.columns:
                df_encoded[col] = 0

        df_encoded = df_encoded[final_columns]

        df_imputed = imputer.transform(df_encoded)
        df_scaled = scaler.transform(df_imputed)

        preds = model.predict(df_scaled).flatten()

        df["Prediction"] = ["High Risk" if p > 0.35 else "Moderate Risk" if p > 0.15 else "Low Risk" for p in preds]
        df["Probability"] = preds.round(3)

        results = df.to_dict(orient="records")

        graph_htmls = []

        def pie_chart(data, title):
            counts = data.value_counts()
            fig = px.pie(names=counts.index, values=counts.values, title=title)
            return pio.to_html(fig, full_html=False)

        def histogram_chart(data, title):
            fig = px.histogram(data, x=data, nbins=20, title=title)
            return pio.to_html(fig, full_html=False)

        if "gender" in df.columns:
            graph_htmls.append(pie_chart(df["gender"], "Gender Distribution"))

        if "hypertension" in df.columns:
            graph_htmls.append(pie_chart(df["hypertension"], "Hypertension Distribution"))

        if "heart_disease" in df.columns:
            graph_htmls.append(pie_chart(df["heart_disease"], "Heart Disease Distribution"))

        if "smoking_status" in df.columns:
            graph_htmls.append(pie_chart(df["smoking_status"], "Smoking Status Distribution"))

        graph_htmls.append(pie_chart(df["Prediction"], "Stroke Risk Distribution"))

        if "bmi" in df.columns:
            graph_htmls.append(histogram_chart(df["bmi"], "BMI Distribution"))

        if "avg_glucose_level" in df.columns:
            graph_htmls.append(histogram_chart(df["avg_glucose_level"], "Glucose Level Distribution"))

        return render_template(
            "excel_predict.html",
            results=results,
            graph_htmls=graph_htmls
        )

    except Exception as e:
        return render_template(
            "excel_predict.html",
            results=[{"Error": str(e)}],
            graph_htmls=[]
        )


# ------------------ RUN FLASK APP ------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

# commands to enter one after one in a terminal to run the code 

#.\venv\Scripts\Activate.ps1
#python app.py