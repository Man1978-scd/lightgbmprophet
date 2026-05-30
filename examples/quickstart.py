"""
LightGBMProphet Quickstart Example

Basic usage: train, predict, and evaluate.
"""
import numpy as np
import pandas as pd
from lightgbmprophet import LightGBMProphetModel
from lightgbmprophet.data import TSData


def generate_demo_data():
    """Generate demo time series with daily + weekly patterns."""
    t = pd.date_range('2024-01-01', periods=1000, freq='h')
    hour = t.hour
    weekday = t.weekday

    trend = 50.0 + np.linspace(0, 5, len(t))
    daily_pattern = 10 * (hour >= 8).astype(int) * (hour <= 22).astype(int)
    weekly_pattern = 5 * (weekday < 5).astype(int)
    noise = np.random.default_rng(42).normal(0, 2, len(t))

    value = trend + daily_pattern + weekly_pattern + noise
    return pd.DataFrame({'time': t, 'value': value})


def main():
    print("=== LightGBMProphet Quickstart ===\n")

    # 1. Prepare data
    df = generate_demo_data()
    print(f"Data shape: {df.shape}")
    print(f"Time range: {df['time'].iloc[0]} ~ {df['time'].iloc[-1]}")
    print()

    data = TSData(df, datetime_col='time', value_col='value')
    data.re_name()

    # 2. Split into train / val
    train_data, val_data = data.train_test_split(test_n=48)

    # 3. Initialize model
    model = LightGBMProphetModel(
        lags=12,
        lags_day=3,
        use_prophet=True,
        step_predict=True,
    )

    # 4. Train
    print("Training model...")
    model.fit(train_data, set_in_sample=True)
    print("Training complete!")
    print(f"Feature importance: {model.importance_[:5]}\n")

    # 5. Predict on validation set
    val_pred = model.predict(val_data)
    metrics = model.metrics(val_data.get_value().values, val_pred['y_pre'].values)
    print("Validation Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # 6. Forecast future
    print("\nForecasting next 24 hours...")
    future_data = data.make_future_data(24)
    forecast = model.predict_future(future_data)
    print("\nForecast result:")
    print(forecast.head(10))


if __name__ == '__main__':
    main()
