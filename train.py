# train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import logging

logging.basicConfig(filename='train_log.txt', level=logging.INFO, format='%(asctime)s - %(message)s')

def train_model(data_path='data.csv', model_path='model.pkl'):
    df = pd.read_csv(data_path)
    X = df[['vehicle_age', 'engine_size', 'distance_travelled']]
    y = df['carbon_emission']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    joblib.dump(model, model_path)

    logging.info(f"Model trained - R2: {r2:.4f}, MSE: {mse:.4f}")

    print(f"Model saved to {model_path}, R2: {r2:.4f}, MSE: {mse:.4f}")
    return r2, mse

if __name__ == "__main__":
    train_model()
