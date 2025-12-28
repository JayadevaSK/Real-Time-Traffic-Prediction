import requests
import datetime
import pandas as pd
import os

# TomTom API key
api_key = 'MJYlxZGqKieQ4nYvfSSpajAcJvg0lFdP'

# Origin and destination coordinates
origin = "12.910884812905014,77.50278776931279"
destination = "12.978136947329906,77.57252092451326"

#the routing URL
url = f"https://api.tomtom.com/routing/1/calculateRoute/{origin}:{destination}/json?traffic=true&key={api_key}"

try:
    response = requests.get(url)
    data = response.json()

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

        print(f"Data logged at {timestamp}")
        print(f"Travel Time: {travel_time_minutes} min")
        print(f"Traffic Delay: {delay_minutes} min")
        print(f"Distance: {distance_km} km")

        # Save to CSV
        df = pd.DataFrame([{
            'Timestamp': timestamp,
            'Travel Time (min)': travel_time_minutes,
            'Traffic Delay (min)': delay_minutes,
            'Distance (km)': distance_km
        }])

        file_exists = os.path.exists('tomtom_route_data.csv')
        df.to_csv('tomtom_route_data.csv', mode='a', index=False, header=not file_exists)

    else:
        print("Failed to get route data:", data)

except Exception as e:
    print("Error fetching data:", e)
