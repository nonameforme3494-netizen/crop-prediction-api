# app.py - Crop Prediction Web App

# 1. Import required libraries
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

# 2. Load the saved model, scaler, and label encoder
model = joblib.load('crop_model.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')

# 3. Create a Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# 4. Home page – just a message (no HTML form)
@app.route('/')
def home():
    return "Use the React frontend at http://localhost:3000"

# 5. JSON API endpoint – returns top 5 crops with confidence
@app.route('/api/predict', methods=['POST'])
def predict():
    # Get JSON data from the request
    data = request.get_json()
    
    # Extract features in the correct order (N, P, K, temperature, humidity, ph, rainfall)
    features = np.array([[
        data['N'], data['P'], data['K'],
        data['temperature'], data['humidity'],
        data['ph'], data['rainfall']
    ]])
    
    # Scale the features using the saved scaler
    features_scaled = scaler.transform(features)
    
    # Get probability scores for all 22 crops
    probabilities = model.predict_proba(features_scaled)[0]
    
    # Get indices of top 5 crops (highest probabilities)
    top_indices = np.argsort(probabilities)[-5:][::-1]  # sort descending, take top 5
    
    # Get the crop names and confidence scores
    top_crops = le.inverse_transform(top_indices)
    top_confidences = probabilities[top_indices]
    
    # Build the result list
    result = []
    for i in range(len(top_crops)):
        result.append({
            'crop': top_crops[i],
            'confidence': float(top_confidences[i])  # convert numpy float to Python float
        })
    
    # Return as JSON
    return jsonify(result)

# 6. Run the app
if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True)