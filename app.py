from flask import Flask, request, jsonify, render_template
from geopy.distance import geodesic
from datetime import datetime
import pandas as pd
import joblib
import requests
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

ORS_API_KEY = os.getenv("ORS_API_KEY")  # Your OpenRouteService API key

app = Flask(__name__)

# Load the trained model
model = joblib.load("random_forest_traffic_prediction.pkl")

# Load backup traffic data
traffic_data = pd.read_csv("bangalore_traffic_realistic.csv", parse_dates=["Timestamp"])

def get_closest_traffic_delay(current_time):
    """Returns the closest traffic delay from historical data."""
    filtered = traffic_data[traffic_data["Timestamp"] <= current_time]
    if filtered.empty:
        return 0
    closest_row = filtered.iloc[-1]
    return closest_row["Traffic Delay (min)"]

def get_ors_route_time(origin, destination, api_key):
    """Fetch travel time from OpenRouteService API."""
    url = "https://api.openrouteservice.org/v2/directions/driving-car"
    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json"
    }
    body = {
        "coordinates": [
            [origin[1], origin[0]],  # ORS uses [lng, lat]
            [destination[1], destination[0]]
        ]
    }

    try:
        response = requests.post(url, json=body, headers=headers)
        data = response.json()
        print("ORS raw response:", data)

        # Correct parsing of ORS response
        duration_sec = data["routes"][0]["summary"]["duration"]
        travel_time_min = round(duration_sec / 60, 2)
        return travel_time_min
    except Exception as e:
        print("ORS API failed:", e)
        return None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    origin = tuple(data["origin"])
    destination = tuple(data["destination"])

    # Calculate distance
    distance_km = round(geodesic(origin, destination).km, 2)

    # Current time features
    now = datetime.now()
    hour = now.hour
    weekday = now.weekday()

    # Usual time without traffic (assuming avg speed of 40 km/h)
    usual_time_min = round((distance_km / 40) * 60, 2)

    # Get traffic delay from historical data
    traffic_delay = get_closest_traffic_delay(now)

    # Create features for ML prediction
    features = pd.DataFrame([[distance_km, traffic_delay, hour, weekday]],
                            columns=["Distance (km)", "Traffic Delay (min)", "hour", "weekday"])

    # Try real-time prediction using ORS
    live_time_min = get_ors_route_time(origin, destination, ORS_API_KEY)

    if live_time_min:
        predicted_time_min = live_time_min
        method = "OpenRouteService API"
    else:
        predicted_time_min = round(model.predict(features)[0], 2)
        method = "Trained ML Model"

    return jsonify({
        "distance_km": distance_km,
        "usual_time_min": usual_time_min,
        "predicted_time_min": predicted_time_min,
        "delay_min": round(predicted_time_min - usual_time_min, 2),
        "used_traffic_delay": traffic_delay,
        "method_used": method
    })

if __name__ == "__main__":
    app.run(debug=True)
