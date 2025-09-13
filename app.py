from flask import Flask,render_template,url_for,request,jsonify
from flask_cors import cross_origin
import pandas as pd
import numpy as np
import datetime
import joblib
import os
import sklearn

# Print the scikit-learn version to help with debugging
print(f"Scikit-learn version: {sklearn.__version__}")

# Update the path to point to your svc.pkl file
try:
    model = joblib.load("./models/svc.pkl")
    print("Model Loaded")
except FileNotFoundError:
    print(f"Error: The file './models/svc.pkl' was not found.")
    print(f"Current working directory is: {os.getcwd()}")
    exit()
except Exception as e:
    print(f"Error: Failed to load the model file.")
    print(f"This is likely caused by a version mismatch or an invalid file format.")
    print(f"Please re-train and save your model using `joblib` in the same Python environment.")
    print(f"Original error: {e}")
    exit()

# Ensure the template_folder is set correctly
app = Flask(__name__, template_folder="templates")

@app.route("/",methods=['GET'])
@cross_origin()
def home():
    # Update the template name to match the new filename
    return render_template("weather_predictor.html")

@app.route("/predict",methods=['POST'])
@cross_origin()
def predict():
    if request.method == "POST":
        data = request.json
        
        input_lst = [
            data['location'], data['mintemp'], data['maxtemp'], data['rainfall'], data['evaporation'],
            data['sunshine'], data['windgustdir'], data['windgustspeed'], data['winddir9am'],
            data['winddir3pm'], data['windspeed9am'], data['windspeed3pm'], data['humidity9am'],
            data['humidity3pm'], data['pressure9am'], data['pressure3pm'], data['cloud9am'],
            data['cloud3pm'], data['temp9am'], data['temp3pm'], data['raintoday'],
            data['month'], data['day']
        ]

        # The model expects a 2D array, so we wrap the list
        pred = model.predict([input_lst])
        output = pred[0]

        if output == 0:
            return jsonify({'result': 'sunny'})
        else:
            return jsonify({'result': 'rainy'})

if __name__=='__main__':
    app.run(debug=True)
