# app.py
from flask import Flask, request, render_template_string
import pandas as pd
import joblib
from train import train_model
from data_injection import add_data, generate_fake_data
import os
import logging

app = Flask(__name__)
logging.basicConfig(filename='app_log.txt', level=logging.INFO, format='%(asctime)s - %(message)s')

MODEL_PATH = 'model.pkl'
DATA_PATH = 'data.csv'

# Initialize with dummy data if not present
if not os.path.exists(DATA_PATH):
    df = pd.DataFrame({
        'vehicle_age': [5, 10, 3, 7],
        'engine_size': [1.2, 2.5, 1.0, 3.0],
        'distance_travelled': [20000, 50000, 15000, 70000],
        'carbon_emission': [120, 250, 100, 300]
    })
    df.to_csv(DATA_PATH, index=False)
    train_model()

if not os.path.exists(MODEL_PATH):
    train_model()

model = joblib.load(MODEL_PATH)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Carbon Emission Predictor</title>
</head>
<body style="font-family:Arial; text-align:center;">
    <h2>🌍 Carbon Emission Prediction App</h2>
    <form action="/predict" method="post">
        Vehicle Age: <input type="number" name="vehicle_age" required><br><br>
        Engine Size: <input type="number" step="0.1" name="engine_size" required><br><br>
        Distance Travelled: <input type="number" name="distance_travelled" required><br><br>
        <button type="submit">Predict Emission</button>
    </form>
    <hr>
    <form action="/upload" method="post" enctype="multipart/form-data">
        Upload new data CSV: <input type="file" name="file" required><br><br>
        <button type="submit">Upload & Retrain</button>
    </form>
    <hr>
    <form action="/generate" method="post">
        Generate Fake Data (n): <input type="number" name="n" value="5" required><br><br>
        <button type="submit">Generate & Retrain</button>
    </form>
    <p>{{ message }}</p>
</body>
</html>
"""

@app.route('/', methods=['GET'])
def home():
    return render_template_string(HTML_TEMPLATE, message="")

@app.route('/predict', methods=['POST'])
def predict():
    vehicle_age = float(request.form['vehicle_age'])
    engine_size = float(request.form['engine_size'])
    distance_travelled = float(request.form['distance_travelled'])
    pred = model.predict([[vehicle_age, engine_size, distance_travelled]])[0]
    logging.info(f"Prediction: {pred}")
    return render_template_string(HTML_TEMPLATE, message=f"Predicted Carbon Emission: {pred:.2f}")

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['file']
    if file:
        file.save(DATA_PATH)
        r2, mse = train_model()
        global model
        model = joblib.load(MODEL_PATH)
        return render_template_string(HTML_TEMPLATE, message=f"Model retrained! R2: {r2:.3f}, MSE: {mse:.3f}")
    return render_template_string(HTML_TEMPLATE, message="No file uploaded.")

@app.route('/generate', methods=['POST'])
def generate():
    n = int(request.form['n'])
    msg = generate_fake_data(n)
    r2, mse = train_model()
    global model
    model = joblib.load(MODEL_PATH)
    return render_template_string(HTML_TEMPLATE, message=f"{msg} Model retrained! R2: {r2:.3f}, MSE: {mse:.3f}")

if __name__ == '__main__':
    app.run(debug=True)
