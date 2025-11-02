# data_injection.py
import pandas as pd
import random

def add_data(vehicle_age, engine_size, distance_travelled, carbon_emission, data_path='data.csv'):
    df = pd.read_csv(data_path)
    new_row = {
        'vehicle_age': vehicle_age,
        'engine_size': engine_size,
        'distance_travelled': distance_travelled,
        'carbon_emission': carbon_emission
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(data_path, index=False)
    return "New data added successfully!"

def generate_fake_data(n=10, data_path='data.csv'):
    df = pd.read_csv(data_path)
    for _ in range(n):
        vehicle_age = random.randint(1, 15)
        engine_size = round(random.uniform(1.0, 5.0), 2)
        distance_travelled = random.randint(1000, 100000)
        carbon_emission = round(engine_size * vehicle_age * 0.3 + distance_travelled * 0.002, 2)
        df = pd.concat([df, pd.DataFrame([{
            'vehicle_age': vehicle_age,
            'engine_size': engine_size,
            'distance_travelled': distance_travelled,
            'carbon_emission': carbon_emission
        }])], ignore_index=True)
    df.to_csv(data_path, index=False)
    return f"{n} fake data points generated!"
