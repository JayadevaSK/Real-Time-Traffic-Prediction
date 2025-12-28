from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import datetime
import math

app = Flask(__name__)
CORS(app)

model = joblib.load("random_forest_traffic_prediction.pkl")

def haversine(coord1, coord2):
    R = 6371
    lat1, lon1 = map(math.radians, coord1)
    lat2, lon2 = map(math.radians, coord2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

@app.route("/")
def home():
    return "Traffic Prediction API running!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        origin = data["origin"]
        destination = data["destination"]

        distance = haversine(origin, destination)

        features = np.array([[distance]])  # ✅ Only distance since your model expects 1 feature

        predicted = model.predict(features)[0]
        usual = (distance / 40) * 60  # Assume 40 km/h average
        delay = predicted - usual

        return jsonify({
            "distance_km": round(distance, 2),
            "usual_time_min": round(usual, 2),
            "predicted_time_min": round(predicted, 2),
            "delay_min": round(delay, 2)
        })
    except Exception as e:
        print("Error occurred:", str(e))
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
