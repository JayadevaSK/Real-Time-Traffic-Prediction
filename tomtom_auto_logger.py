import requests
import datetime
import pandas as pd
import os
import time

# TomTom API key
api_key = 'MJYlxZGqKieQ4nYvfSSpajAcJvg0lFdP'

# Origin and destination coordinates
origin = "12.97486332096004, 77.60945099380675"
destination = "12.91296413770947, 77.5003964514765"

# CSV file path
csv_file = "tomtom_route_data.csv"
o_df = pd.read_csv(csv_file)

def fetch_and_log_route_data():
    url = f"https://api.tomtom.com/routing/1/calculateRoute/{origin}:{destination}/json?traffic=true&key={api_key}"

    try:
        response = requests.get(url)
        data = response.json()
        print(data)

        if 'routes' in data and data['routes']:
            route = data['routes'][0]
            summary = route['summary']
            travel_time_seconds = summary['travelTimeInSeconds']
            traffic_delay_seconds = summary['trafficDelayInSeconds']
            length_meters = summary['lengthInMeters']
            
            travel_time_minutes = round(travel_time_seconds / 60, 2)
            delay_minutes = round(traffic_delay_seconds / 60, 2)
            distance_km = round(length_meters / 1000, 2)
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            print(f"Logged at {timestamp}")
            print(f"Travel Time: {travel_time_minutes} min | 🚦 Delay: {delay_minutes} min | 📏 Distance: {distance_km} km")

            df = pd.DataFrame([{
                'Timestamp': timestamp,
                'Travel Time (min)': travel_time_minutes,
                'Traffic Delay (min)': delay_minutes,
                'Distance (km)': distance_km
            }])

            file_exists = os.path.exists(csv_file)
            o_df.to_csv(csv_file, mode='a', index=False, header=not file_exists)
        else:
            print("Failed to fetch route data:", data)
    except Exception as e:
        print("Error:", e)

# Loop every 10 minutes
print(" TomTom Auto Logger Started (logs every 10 mins)...")
while True:
    fetch_and_log_route_data()
    time.sleep(100)  # Sleep for 10 minutes