"""Tests for LightGBMProphetModel."""
import numpy as np
import pandas as pd
import pytest

from lightgbmprophet import LightGBMProphetModel
from lightgbmprophet.data import TSData, DataError


@pytest.fixture
def demo_data():
    t = pd.date_range('2024-01-01', periods=500, freq='h')
    hour = t.hour
    weekday = t.weekday
    value = 50 + 10 * (hour >= 8).astype(int) + 5 * (weekday < 5).astype(int) \
            + np.random.default_rng(42).normal(0, 2, 500)
    df = pd.DataFrame({'time': t, 'value': value})
    data = TSData(df, datetime_col='time', value_col='value')
    data.re_name()
    return data


def test_model_init():
    model = LightGBMProphetModel(lags=12, use_prophet=True)
    assert model.lags == 12
    assert model.use_prophet is True
    assert model.step_predict is True
    assert model.model_name == 'LightGBMProphet'


def test_model_fit(demo_data):
    model = LightGBMProphetModel(lags=6, lags_day=1, use_prophet=True)
    model.fit(demo_data)
    assert model.model is not None
    assert model.importance_ is not None


def test_model_predict(demo_data):
    model = LightGBMProphetModel(lags=6, use_prophet=True)
    model.fit(demo_data)
    train_result = model.predict(demo_data)
    assert 'y_pre' in train_result.columns
    assert len(train_result) == len(demo_data)


def test_predict_future(demo_data):
    model = LightGBMProphetModel(lags=6, use_prophet=True)
    model.fit(demo_data, set_in_sample=True)
    future_data = demo_data.make_future_data(24)
    result = model.predict_future(future_data)
    assert 'time' in result.columns
    assert 'value' in result.columns
    assert 'lower_limit' in result.columns
    assert 'upper_limit' in result.columns
    assert len(result) == 24


def test_inference(demo_data):
    model = LightGBMProphetModel(lags=6, use_prophet=True)
    model.fit(demo_data, set_in_sample=True)
    result = model.inference(demo_data.tail(200), forecast_num=24)
    assert 'time' in result.columns
    assert 'value' in result.columns
    assert len(result) == 24


def test_quantile_loss(demo_data):
    model = LightGBMProphetModel(lags=6, quantile_loss=True, use_prophet=True)
    model.fit(demo_data)
    future = demo_data.make_future_data(12)
    result = model.predict_future(future)
    assert 'lower_limit' in result.columns
    assert 'upper_limit' in result.columns


def test_without_prophet(demo_data):
    model = LightGBMProphetModel(lags=6, use_prophet=False)
    model.fit(demo_data)
    assert model.model is not None
    future = demo_data.make_future_data(12)
    result = model.predict_future(future)
    assert len(result) == 12


def test_cross_validation(demo_data):
    model = LightGBMProphetModel(lags=6, use_prophet=True)
    model.fit(demo_data)
    cv_result = model.model_cross_evaluate(demo_data, test_n=50, cv=3, easy=True)
    assert 'mae' in cv_result.columns
    assert 'cv_batch' in cv_result.columns
    assert len(cv_result) == 3


def test_evaluate_last(demo_data):
    model = LightGBMProphetModel(lags=6, use_prophet=True)
    model.fit(demo_data, set_in_sample=True)
    model.evaluate_last(demo_data, test_n=50, set_error=True)
    assert model.error_lower is not None
    assert model.error_upper is not None


def test_grid_search(demo_data):
    model = LightGBMProphetModel(lags=6, use_prophet=True)
    model.fit(demo_data)
    x_train = model.cross_df.drop(['ds', 'y'], axis=1).dropna()
    y_train = model.cross_df['y'].loc[x_train.index]
    best_params = model.grid_search(x_train, y_train)
    assert 'reg_alpha' in best_params
    assert 'reg_lambda' in best_params


def test_prophet_mode(demo_data):
    model = LightGBMProphetModel(lags=6, use_prophet=True, prophet_mode=['weekend', 'month'])
    model.fit(demo_data)
    assert model.prophet is not None
    future = demo_data.make_future_data(12)
    result = model.predict_future(future)
    assert len(result) == 12


def test_holidays(demo_data):
    model = LightGBMProphetModel(lags=6, use_prophet=True, holidays='CN')
    model.fit(demo_data)
    assert model.prophet is not None


def test_wma_stacking(demo_data):
    model = LightGBMProphetModel(lags=6, use_prophet=True, wma_stacking='mean')
    model.fit(demo_data)
    future = demo_data.make_future_data(12)
    result = model.predict_future(future)
    assert len(result) == 12


def test_metrics():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])
    metrics = LightGBMProphetModel.metrics(y_true, y_pred)
    assert 'mae' in metrics
    assert 'mse' in metrics
    assert 'rmse' in metrics
    assert 'smape' in metrics
    assert 'corr' in metrics
    assert metrics['mae'] > 0


def test_tsdata_freq(demo_data):
    assert demo_data.freq == pd.Timedelta(hours=1)


def test_tsdata_make_future(demo_data):
    future = demo_data.make_future_data(24)
    assert len(future) == 24


def test_tsdata_train_test_split(demo_data):
    train, test = demo_data.train_test_split(test_n=48)
    assert len(train) + len(test) == len(demo_data)
    assert len(test) == 48


def test_tsdata_copy(demo_data):
    copy = demo_data.copy()
    assert len(copy) == len(demo_data)
    assert copy.datetime_col == demo_data.datetime_col
    assert copy.value_col == demo_data.value_col


def test_data_error():
    with pytest.raises(DataError):
        raise DataError("test error")
