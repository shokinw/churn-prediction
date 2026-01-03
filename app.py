from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model and scaler
model = pickle.load(open("churn_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    tenure = float(request.form['tenure'])
    monthly_charges = float(request.form['MonthlyCharges'])

    input_data = np.array([[tenure, monthly_charges]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        result = "⚠️ Customer is likely to CHURN"
    else:
        result = "✅ Customer is likely to STAY"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=False)
