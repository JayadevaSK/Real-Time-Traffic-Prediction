import pandas as pd
import matplotlib.pyplot as plt

# Load the logged data
file = 'tomtom_route_data.csv'

try:
    df = pd.read_csv(file)

    # Convert Timestamp to datetime
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])

    # Plotting travel time and delay
    plt.figure(figsize=(12, 6))
    
    plt.plot(df['Timestamp'], df['Travel Time (min)'], marker='o', label='Travel Time (min)', color='blue')
    plt.plot(df['Timestamp'], df['Traffic Delay (min)'], marker='x', label='Traffic Delay (min)', color='red')
    
    plt.xlabel('Timestamp')
    plt.ylabel('Time (min)')
    plt.title('Real-Time Travel Time & Traffic Delay (TomTom)')
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.tight_layout()
    
    plt.show()

except Exception as e:
    print("Error loading or plotting data:", e)
