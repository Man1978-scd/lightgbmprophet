"""
LightGBMProphet Advanced Examples

Covers: quantile prediction, prophet modes, cross validation, inference, grid search.
"""
import numpy as np
import pandas as pd
from lightgbmprophet import LightGBMProphetModel
from lightgbmprophet.data import TSData


def generate_demo_data():
    t = pd.date_range('2024-01-01', periods=1500, freq='h')
    hour = t.hour
    weekday = t.weekday

    trend = 50.0 + np.linspace(0, 8, len(t))
    daily_pattern = 10 * (hour >= 8).astype(int) * (hour <= 22).astype(int)
    weekly_pattern = 5 * (weekday < 5).astype(int)
    noise = np.random.default_rng(42).normal(0, 3, len(t))

    value = trend + daily_pattern + weekly_pattern + noise
    return pd.DataFrame({'time': t, 'value': value})


def example_quantile():
    """Quantile loss for prediction intervals."""
    print("=== Example: Quantile Prediction ===")
    df = generate_demo_data()
    data = TSData(df, datetime_col='time', value_col='value')
    data.re_name()

    model = LightGBMProphetModel(
        lags=12,
        quantile_loss=True,
        use_prophet=True,
    )
    model.fit(data)
    future = data.make_future_data(24)
    result = model.predict_future(future)
    print(result[['time', 'value', 'lower_limit', 'upper_limit']].head())
    print()


def example_prophet_mode():
    """Prophet with custom modes and holidays."""
    print("=== Example: Prophet Modes & Holidays ===")
    df = generate_demo_data()
    data = TSData(df, datetime_col='time', value_col='value')
    data.re_name()

    model = LightGBMProphetModel(
        lags=12,
        use_prophet=True,
        prophet_mode=['weekend', 'month'],
        holidays='CN',
    )
    model.fit(data)
    future = data.make_future_data(24)
    result = model.predict_future(future)
    print(result.head())
    print()


def example_cross_validation():
    """Cross validation evaluation."""
    print("=== Example: Cross Validation ===")
    df = generate_demo_data()
    data = TSData(df, datetime_col='time', value_col='value')
    data.re_name()

    model = LightGBMProphetModel(lags=12)
    model.fit(data)
    cv_result = model.model_cross_evaluate(data, test_n=100, cv=3, easy=True)
    print("Cross Validation Results:")
    print(cv_result)
    print()


def example_inference():
    """Direct inference for future forecasting."""
    print("=== Example: Inference ===")
    df = generate_demo_data()
    data = TSData(df, datetime_col='time', value_col='value')
    data.re_name()

    model = LightGBMProphetModel(lags=12, lags_day=3)
    model.fit(data, set_in_sample=True)
    result = model.inference(data.tail(200), forecast_num=48)
    print(result.head(10))
    print()


if __name__ == '__main__':
    example_quantile()
    example_prophet_mode()
    example_cross_validation()
    example_inference()
