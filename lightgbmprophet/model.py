from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from prophet import Prophet
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold
from typing import Optional, Union, List
from scipy.stats import pearsonr
from scipy.stats import gaussian_kde
from tqdm import tqdm
from math import log10
import copy
import warnings
import holidays as hld
import calendar
import multiprocessing

from .log import base_logger
from .default_param import DEFAULT_MODEL_PARAM
from .data import TSData, DataError
from .utils import TSFel

CPU_NUM = multiprocessing.cpu_count()

warnings.filterwarnings('ignore')
logger = base_logger()


class _BaseModel(ABC):
    """Base class for time series forecasting models.

    Parameters
    ----------
    model_name : str, default=None
        Name of the model.
    model_params : dict, default=None
        Model parameters.
    interval_width : float, 0-1, default=0.9
        Confidence interval width.
    wma_stacking : str, default=None
        Ensemble strategy: 'mean' for average, 'max' for maximum.
    """

    def __init__(self,
                 model_name: Optional[str] = None,
                 model_params: Optional[dict] = None,
                 interval_width: Optional[float] = 0.9,
                 error_interval: str = 'naive',
                 wma_stacking: Optional[str] = None,
                 **kwargs
                 ):
        if model_params is None:
            model_params = {}
        if model_name in DEFAULT_MODEL_PARAM:
            self.model_params = DEFAULT_MODEL_PARAM[model_name]['params']
            self.set_model_params(model_params)
        else:
            raise ValueError(f'Model name "{model_name}" not found in DEFAULT_MODEL_PARAM.')
        self.model_name = model_name
        self.wma_stacking = wma_stacking
        if interval_width is None:
            interval_width = 0.9
        self.interval_width = interval_width
        self.error_interval = error_interval
        self.error_lower: Optional[float] = None
        self.error_upper: Optional[float] = None
        self.metrics_: Optional[dict] = None
        self.in_sample_predict: Optional[pd.DataFrame] = None
        self.model = None
        self.freq = None
        self.decimal = None
        self.ema_: Optional[dict] = None
        self.ema_predict_ = None

    def set_model_params(self, params: dict):
        for k, v in params.items():
            if k in self.model_params:
                self.model_params[k] = v

    def _predict_result(self, predict: pd.DataFrame, has_quantile=False):
        if not has_quantile:
            predict['lower_limit'] = predict['value'].map(lambda x: x + self.error_lower)
            predict['upper_limit'] = predict['value'].map(lambda x: x + self.error_upper)
        format_str = f'%.{self.decimal + 1}f'
        predict['value'] = predict['value'].map(lambda x: float(format_str % x))
        predict['lower_limit'] = predict['lower_limit'].map(lambda x: float(format_str % x))
        predict['upper_limit'] = predict['upper_limit'].map(lambda x: float(format_str % x))
        return predict[['time', 'value', 'lower_limit', 'upper_limit']].reset_index(drop=True)

    def model_detail_name(self):
        return self.model_name

    def set_naive_error_interval(self):
        if self.in_sample_predict is None:
            raise AttributeError('please set in sample predict')
        in_sample_predict_df = self.in_sample_predict.dropna()
        y = in_sample_predict_df['y']
        y_pre = in_sample_predict_df['y_pre']
        in_sample_metric = self.metrics(y, y_pre)
        self.metrics_ = in_sample_metric
        in_sample_resid = y_pre - y
        if self.error_interval == 'naive':
            if self.interval_width >= 0.95:
                k = 1.96
            elif self.interval_width >= 0.9:
                k = 1.64
            else:
                k = 1.44
            self.error_lower = -k * np.std(in_sample_resid)
            self.error_upper = k * np.std(in_sample_resid)
        else:
            l_p = 100 * (1.0 - self.interval_width) / 2
            u_p = 100 * (1.0 + self.interval_width) / 2
            resid_lower, resid_upper = np.percentile(in_sample_resid, [l_p, u_p])
            self.error_lower = resid_lower
            self.error_upper = resid_upper

    def set_in_sample_predict(self, data: TSData):
        in_sample_predict = self.predict(data)
        self.in_sample_predict = pd.DataFrame({
            'time': in_sample_predict[data.datetime_col].values,
            'y': in_sample_predict[data.value_col].values,
            'y_pre': in_sample_predict['y_pre'].values
        })

    @abstractmethod
    def fit(self, data: Union[TSData], *args, **kwargs):
        self.decimal = data.decimal
        self.freq = data.freq
        if self.wma_stacking:
            if data.end_time - data.start_time > pd.Timedelta(days=5) and self.freq < pd.Timedelta(days=1):
                series_data = data.get_value().to_frame()
                series_data.columns = ['value']
                series_data['time'] = series_data.index
                series_data['freq'] = series_data.index - series_data.index.floor('D')
                series_data = series_data.reset_index(drop=True)
                encoder = {}
                for freq, freq_df in series_data.groupby('freq'):
                    value_list = freq_df['value'].values.tolist()
                    encoder[freq] = value_list
                self.ema_ = encoder
            else:
                self.wma_stacking = None

    @abstractmethod
    def predict(self, data: TSData, *args, **kwargs):
        if self.wma_stacking is not None:
            model_copy = copy.copy(self.ema_)
            p_values = []
            for time_loc in data.get_time().values:
                time_loc_freq = pd.Timestamp(time_loc) - pd.Timestamp(time_loc).floor('D')
                value_list_history = model_copy[time_loc_freq]
                if len(value_list_history) == 1:
                    pre_v = value_list_history[0]
                elif np.std(value_list_history) == 0:
                    pre_v = np.mean(value_list_history)
                else:
                    kde = gaussian_kde(value_list_history)
                    weight = [kde.evaluate(i)[0] for i in value_list_history]
                    n = len(value_list_history)
                    pre_v_list = [value_list_history[i] * weight[i] for i in range(n)]
                    pre_v = sum(pre_v_list) / sum(weight)
                    pre_v += np.random.uniform(-1, 1) * np.std(value_list_history)
                p_values.append(pre_v)
                model_copy[time_loc_freq].append(pre_v)
            self.ema_predict_ = p_values

    def _merge_wma(self, pre_df):
        if self.ema_predict_ is not None:
            pre_df['wma_pre'] = self.ema_predict_
            if self.wma_stacking == 'max':
                pre_df['max_pre'] = pre_df[['y_pre', 'wma_pre']].max(axis=1)
            else:
                pre_df['max_pre'] = pre_df[['y_pre', 'wma_pre']].mean(axis=1)
            pre_df = pre_df.drop(['wma_pre', 'y_pre'], axis=1)
            pre_df = pre_df.rename(columns={'max_pre': 'y_pre'})
        return pre_df

    @abstractmethod
    def predict_future(self, *args, **kwargs):
        if self.model is None:
            raise AttributeError('model is None. Please fit model first by calling fit().')
        if self.error_lower is None:
            raise ValueError('Error interval not set. Call set_error method first.')

    def evaluate_last(self, data: TSData, test_n: Optional[int] = None, set_error=False):
        replace = False
        if test_n is None:
            test_n = min(200, int(len(data) * 0.1))
        if hasattr(self, 'forecast_num'):
            replace = True
        if replace:
            forecast_num_cache = copy.copy(getattr(self, 'forecast_num'))
            self.__setattr__('forecast_num', test_n)
        else:
            forecast_num_cache = None
        train_data, val_data = data.train_test_split(test_n=test_n)
        model = self.fit(train_data, return_model=True, set_in_sample=False)
        val_df = self.predict(val_data, model=model)
        last_metric = self.metrics(val_df[data.value_col], val_df['y_pre'])
        resid = val_df[data.value_col] - val_df['y_pre']
        if set_error:
            if self.error_interval == 'naive':
                self.error_lower = -1.96 * np.std(resid)
                self.error_upper = 1.96 * np.std(resid)
            else:
                l_p = 100 * (1.0 - self.interval_width) / 2
                u_p = 100 * (1.0 + self.interval_width) / 2
                resid_lower, resid_upper = np.percentile(resid, [l_p, u_p])
                self.error_lower = resid_lower
                self.error_upper = resid_upper
        if replace and forecast_num_cache is not None:
            self.__setattr__('forecast_num', forecast_num_cache)
        self.metrics_ = last_metric

    def model_cross_evaluate(self, data: TSData, test_n: int = 100,
                             cv: Optional[int] = 5) -> pd.DataFrame:
        test_all = []
        val_col = data.value_col
        n = 1
        cross_iter = data.cross_split(test_size=test_n, n_splits=cv)
        metrics_info_test = []
        replace = False
        if hasattr(self, 'forecast_num'):
            replace = True
        if replace:
            forecast_num_cache = copy.copy(self.__getattribute__('forecast_num'))
        else:
            forecast_num_cache = None
        for x_train, x_test in cross_iter:
            test_n = len(x_test)
            if replace:
                self.__setattr__('forecast_num', test_n)
            model = self.fit(data=x_train, return_model=True)
            pre_x_test = self.predict(x_test, model=model).reset_index(drop=True)
            test_all.append(pre_x_test)
            y_true_test = x_test.get_value().values
            y_pre_test = pre_x_test['y_pre'].values
            error_metrics_test = self.metrics(y_true_test, y_pre_test)
            metrics_info_test.append(error_metrics_test)
            n += 1
        lower_p = 100 * (1.0 - self.interval_width) / 2
        upper_p = 100 * (1.0 + self.interval_width) / 2
        test_all_df = pd.concat(test_all, axis=0).reset_index(drop=True)
        test_all_df['error'] = test_all_df[val_col] - test_all_df['y_pre']
        error_lower, error_upper = np.percentile(test_all_df['error'].values, [lower_p, upper_p])
        self.error_lower = error_lower
        self.error_upper = error_upper
        metrics_info_test_df = pd.DataFrame(metrics_info_test)
        metrics_info_test_df['cv_batch'] = range(1, cv + 1)
        self.metrics_ = metrics_info_test_df[['mae', 'smape', 'corr', 'rmse', 'mse']].mean().to_dict()
        if replace and forecast_num_cache is not None:
            self.__setattr__('forecast_num', forecast_num_cache)
        return metrics_info_test_df

    @staticmethod
    def metrics(y, y_pre):
        smape = []
        for a, b in zip(y, y_pre):
            if abs(a) + abs(b) == 0:
                smape.append(0.0)
            else:
                r = 2 * abs(a - b) / (abs(a) + abs(b))
                smape.append(r)
        mae = mean_absolute_error(y, y_pre)
        mse = mean_squared_error(y, y_pre)
        corr = pearsonr(y, y_pre)[0]
        value = {'mae': mae, 'corr': corr, 'mse': mse, 'rmse': np.sqrt(mse), 'smape': np.mean(smape)}
        return value


class LightGBMProphetModel(_BaseModel):
    """LightGBM + Prophet hybrid forecasting model.

    This model combines Prophet's time series decomposition (trend, seasonality)
    with LightGBM's gradient boosting for feature-based regression. It generates
    rich time series features including:

    - Prophet trend/seasonality components
    - Lag features
    - Rolling window statistics (mean, min, max, std)
    - Exponentially weighted moving averages
    - Time-based features (hour, weekday, month position, holidays, etc.)
    - TSFel statistical features (peak, trough, skew, kurtosis, etc.)

    Parameters
    ----------
    lags : int, default=12
        Number of lag features to create.
    lags_day : int, default=0
        Number of day-based lag features.
    rolling : list, optional
        Rolling window sizes. Default: [5, 10, lags] (or [5, 10, 20, 30, 40] if lags_day > 0).
    ewma : list, optional
        Exponentially weighted moving average alpha values. Default: [0.1, 0.3, 0.5, 0.7, 0.9].
    step_predict : bool, default=True
        Whether to use step-by-step prediction with recursive lag updating.
        Set to False for long prediction horizons to avoid error accumulation.
    use_prophet : bool, default=True
        Whether to use Prophet for trend/seasonality decomposition.
    include_expanding : bool, default=False
        Whether to include expanding window historical statistics.
    ts_fel : bool, default=True
        Whether to include TSFel statistical features.
    quantile_loss : bool, default=False
        Whether to use quantile loss for prediction intervals.
    prophet_mode : List[str], optional
        Prophet mode: 'month' for month-start/end patterns, 'weekend' for workday patterns.
    holidays : str, optional
        Country code for holidays (e.g., 'CN' for China holidays).
    """

    def __init__(self, lags: int = 12, lags_day: int = 0, rolling: Optional[list] = None,
                 ewma: Optional[list] = None, step_predict: bool = True, use_prophet: bool = True,
                 include_expanding: bool = False, ts_fel=True, quantile_loss=False,
                 prophet_mode: Optional[List[str]] = None, holidays: Optional[str] = None, **kwargs):
        super().__init__(model_name='LightGBMProphet', **kwargs)
        self.lags = lags
        self.lags_day = lags_day
        self.include_expanding = include_expanding
        if self.lags_day > 0:
            rolling_default = [5, 10, 20, 30, 40]
        else:
            rolling_default = [5, 10, lags]
        if rolling is None:
            self.rolling = rolling_default
        else:
            self.rolling = rolling
        if ewma is None:
            ewma = [0.1, 0.3, 0.5, 0.7, 0.9]
        self.ewma = ewma
        self.step_predict = step_predict
        self.ts_fel = ts_fel
        self.use_prophet = use_prophet
        self.quantile_loss = quantile_loss
        self.q_alpha = {'lower': 0.05, 'upper': 0.95}
        self.prophet_mode = prophet_mode
        self.holidays = holidays
        if not self.use_prophet:
            self.step_predict = True
        # set during fit
        self.train_df = None
        self.cross_df = None
        self.prophet: Optional[Prophet] = None
        self.prophet_feature_ = None
        self.base_feature_: dict = {}
        self.gbm_params = {
            'boosting_type': 'gbdt',
            'learning_rate': 0.05,
            'max_depth': 10,
            'num_leaves': 30,
            'bagging_fraction': 0.9,
            'feature_fraction': 0.6,
            'bagging_freq': 3,
            'metric': 'rmse',
            'num_iterations': 400,
            'num_threads': CPU_NUM // 3,
        }
        self.kwargs = kwargs
        self.importance_ = None
        self.Number = None

    def _fit_prophet(self, train_data: pd.DataFrame):
        train_data = train_data.copy()
        if self.prophet_mode:
            m = Prophet(daily_seasonality=False, interval_width=self.interval_width)
            for mode in self.prophet_mode:
                if mode == 'weekend':
                    train_data['no_weekend'] = train_data['ds'].map(
                        lambda x: True if x.weekday() + 1 <= 5 else False)
                    train_data['weekend'] = ~train_data['ds'].map(
                        lambda x: True if x.weekday() + 1 <= 5 else False)
                    train_data['weekend_label'] = train_data['no_weekend'].map(int)
                    m.add_seasonality(name='weekly_work', period=1, fourier_order=3,
                                      condition_name='no_weekend', prior_scale=15)
                    m.add_seasonality(name='weekly_no_work', period=1, fourier_order=3,
                                      condition_name='weekend', prior_scale=15)
                    m.add_regressor('weekend_label')
                if mode == 'month':
                    train_data['prophet_month_label'] = train_data['ds'].map(self.month_label)
                    train_data['monthly_label_0'] = train_data['prophet_month_label'].map(lambda x: x == 0)
                    train_data['monthly_label_1'] = train_data['prophet_month_label'].map(lambda x: x == 1)
                    train_data['monthly_label_2'] = train_data['prophet_month_label'].map(lambda x: x == 2)
                    m.add_seasonality(name='monthly_0', period=1, fourier_order=3,
                                      condition_name='monthly_label_0')
                    m.add_seasonality(name='monthly_1', period=1, fourier_order=3,
                                      condition_name='monthly_label_1')
                    m.add_seasonality(name='monthly_2', period=1, fourier_order=3,
                                      condition_name='monthly_label_2')
                    m.add_regressor('prophet_month_label')
        else:
            m = Prophet(
                growth='linear',
                changepoint_prior_scale=0.05,
                seasonality_prior_scale=5,
                seasonality_mode='additive',
                interval_width=self.interval_width,
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=False
            )
        if self.holidays:
            m.add_country_holidays(self.holidays)
        m.fit(train_data)
        self.prophet = m

    def _predict_prophet(self, test_data: pd.DataFrame):
        no_need_cols = ['multiplicative_terms', 'multiplicative_terms_lower', 'multiplicative_terms_upper']
        if self.prophet_mode:
            for mode in self.prophet_mode:
                if mode == 'weekend':
                    test_data['no_weekend'] = test_data['ds'].map(
                        lambda x: True if x.weekday() + 1 <= 5 else False)
                    test_data['weekend'] = ~test_data['ds'].map(
                        lambda x: True if x.weekday() + 1 <= 5 else False)
                    test_data['weekend_label'] = test_data['no_weekend'].map(int)
                if mode == 'month':
                    test_data['prophet_month_label'] = test_data['ds'].map(self.month_label)
                    test_data['monthly_label_0'] = test_data['prophet_month_label'].map(lambda x: x == 0)
                    test_data['monthly_label_1'] = test_data['prophet_month_label'].map(lambda x: x == 1)
                    test_data['monthly_label_2'] = test_data['prophet_month_label'].map(lambda x: x == 2)
        predict_result = self.prophet.predict(test_data.drop(['y'], axis=1))
        df_train_1 = predict_result.drop(no_need_cols, axis=1)
        fea_col = list(df_train_1.columns)
        fea_col.remove('ds')
        self.prophet_feature_ = fea_col
        return df_train_1

    def _lag_ma_feature(self, df: pd.DataFrame):
        df = df.copy().reset_index(drop=True)
        for lag in range(self.lags):
            lag += 1
            df[f'lag_{lag}'] = df['y'].shift(lag)
        lag_cols = [f'lag_{lag + 1}' for lag in range(self.lags)]

        if self.ts_fel:
            df['lag_rows'] = df[lag_cols].values.tolist()
            df['min'] = df['lag_rows'].map(TSFel.min)
            df['max'] = df['lag_rows'].map(TSFel.max)
            df['mean'] = df['lag_rows'].map(TSFel.mean)
            df['std'] = df['lag_rows'].map(TSFel.std)
            df['median'] = df['lag_rows'].map(TSFel.median)
            df['curve'] = df['lag_rows'].map(TSFel.curve)
            df['peak'] = df['lag_rows'].map(lambda x: TSFel.peak_trough(x)[0])
            df['trough'] = df['lag_rows'].map(lambda x: TSFel.peak_trough(x)[1])
            df['skew'] = df['lag_rows'].map(TSFel.skew)
            df['kurtosis'] = df['lag_rows'].map(TSFel.kurtosis)
            df['mean_diff'] = df['lag_rows'].map(TSFel.mean_diff)
            df['distance'] = df['lag_rows'].map(TSFel.distance)
            df['sum_abs_diff'] = df['lag_rows'].map(TSFel.sum_abs_diff)
            df = df.drop('lag_rows', axis=1)

        for n in self.rolling:
            df[f'roll_{n}_mean'] = df['y'].shift(1).rolling(n).std()
            df[f'roll_{n}_mean'] = df['y'].shift(1).rolling(n).min()
            df[f'roll_{n}_mean'] = df['y'].shift(1).rolling(n).max()
            df[f'roll_{n}_mean'] = df['y'].shift(1).rolling(n).mean()

        for m in self.ewma:
            df[f'ewma_{m}'] = df['y'].shift(1).ewm(alpha=m).mean()

        freq = df['ds'][1] - df['ds'][0]
        lag_days_cols = []
        if self.lags_day > 0:
            for day in range(self.lags_day):
                j = int(pd.Timedelta(days=day + 1) / freq)
                df[f'lag_day_{j}'] = df['y'].shift(j)
                lag_days_cols.append(f'lag_day_{j}')
        if self.ts_fel:
            if len(lag_days_cols) > 1:
                df['lag_rows'] = df[lag_days_cols].values.tolist()
                df['min1'] = df['lag_rows'].map(TSFel.min)
                df['max1'] = df['lag_rows'].map(TSFel.max)
                df['mean1'] = df['lag_rows'].map(TSFel.mean)
                df['std1'] = df['lag_rows'].map(TSFel.std)
                df['median1'] = df['lag_rows'].map(TSFel.median)
                df['mean_diff1'] = df['lag_rows'].map(TSFel.mean_diff)
                df = df.drop('lag_rows', axis=1)
        df = df.drop('y', axis=1)
        return df

    def _fit_history(self, train_data: TSData):
        self.freq_history = train_data.freq_history()

    def _predict_history(self, data: TSData):
        if not self.freq_history:
            return None
        df = data.df.drop(data.value_col, axis=1)

        def _map_value(type_, time_loc):
            if type_ == 'hour':
                return time_loc.hour
            if type_ == 'day':
                return time_loc - time_loc.floor('D')
            elif type_ == 'week':
                return time_loc - time_loc.to_period('W').to_timestamp()
            else:
                return time_loc - time_loc.to_period('M').to_timestamp()

        for k, v in self.freq_history.items():
            if k in ['hour', 'day']:
                df[f'{k}_feature_map_min'] = df[data.datetime_col].map(
                    lambda t_loc: v[_map_value(k, t_loc)][0])
                df[f'{k}_feature_map_max'] = df[data.datetime_col].map(
                    lambda t_loc: v[_map_value(k, t_loc)][1])
                df[f'{k}_feature_map_mean'] = df[data.datetime_col].map(
                    lambda t_loc: v[_map_value(k, t_loc)][2])
                df[f'{k}_feature_map_std'] = df[data.datetime_col].map(
                    lambda t_loc: v[_map_value(k, t_loc)][3])
            else:
                continue
        cols = list(df.columns)
        for col in cols:
            if col != 'ds':
                df[col] = df[col].astype(float)
            if 'hour' in col:
                df[col] = df[col].astype('category')
        return df.reset_index(drop=True)

    def _check_type(self, df: pd.DataFrame):
        cols = list(df.columns)
        if 'ds' in cols:
            cols.remove('ds')
        for col in cols:
            if self.base_feature_.get(col, False):
                df[col] = df[col].astype('category')
            else:
                df[col] = df[col].astype(float)
        return df

    def _merge_feature(self, feature_data: list):
        n = len(feature_data)
        if n < 1:
            raise ValueError('Feature data is empty')
        elif n == 1:
            train_df = feature_data[0]
        else:
            train_df = pd.merge(feature_data[0], feature_data[1], on='ds', how='inner')
            for i in range(n - 2):
                train_df = pd.merge(train_df, feature_data[i + 2], on='ds', how='inner')
        return train_df

    def fit(self, data: TSData, drop_na=True, return_model=False, set_in_sample=False):
        """Train the LightGBMProphet model.

        Parameters
        ----------
        data : TSData
            Training time series data.
        drop_na : bool, default=True
            Whether to drop rows with NaN values.
        return_model : bool, default=False
            Whether to return the trained model object.
        set_in_sample : bool, default=False
            Whether to compute in-sample prediction errors.
        """
        super().fit(data)
        if 'ds' not in data.df.columns:
            data.re_name()
        d_max = data.get_value().max()
        d_min = data.get_value().min()
        d_log_max = max(int(log10(d_max + 1)), 1)
        d_log_min = max(int(log10(d_min + 1)), 1)
        if d_log_max / d_log_min >= 4:
            logger.info('Large value range detected, setting reg_sqrt=True')
            self.gbm_params['reg_sqrt'] = True
        date_range = data.end_time - data.start_time
        if date_range <= pd.Timedelta(days=15):
            if self.lags_day > 1:
                self.lags_day = 1

        feature_data = []
        if self.use_prophet:
            self._fit_prophet(data.df)
            df_train_1 = self._predict_prophet(data.df)
            feature_data.append(df_train_1)
            del df_train_1

        df_train_2 = self._base_features(data).drop('y', axis=1).reset_index(drop=True)
        feature_data.append(df_train_2)
        del df_train_2

        if self.include_expanding:
            self._fit_history(data)
            df_train_4 = self._predict_history(data)
            if df_train_4 is not None:
                feature_data.append(df_train_4)
                del df_train_4

        train_df = self._merge_feature(feature_data)
        train_df['y'] = data.get_value().values

        if self.step_predict:
            self.train_df = train_df.copy(deep=True)
            lag_df = self._lag_ma_feature(train_df[['ds', 'y']])
            new_df = pd.merge(train_df, lag_df, on='ds', how='inner')
        else:
            new_df = train_df
        del train_df

        new_df = self._check_type(new_df)
        self.cross_df = new_df
        self.Number = new_df.shape[0]

        if drop_na:
            new_df = new_df.dropna()
        self.Number -= new_df.shape[0]

        x_train = new_df.drop(['ds', 'y'], axis=1)
        y_train = new_df['y']
        max_bin = min(250, int(2 ** np.log10(x_train.shape[0]) + (x_train.shape[0] / 100)))

        if self.quantile_loss:
            model = []
            alpha_list = [self.q_alpha['lower'], 0.5, self.q_alpha['upper']]
            for alpha in alpha_list:
                if alpha == 0.5:
                    self.gbm_params['objective'] = 'regression'
                else:
                    self.gbm_params['objective'] = 'quantile'
                    self.gbm_params['alpha'] = alpha
                gbm = LGBMRegressor(max_bin=max_bin, **self.gbm_params, random_seed=12)
                gbm.fit(x_train, y_train)
                model.append(gbm)
        else:
            model = LGBMRegressor(max_bin=max_bin, **self.gbm_params, random_seed=12)
            model.fit(x_train, y_train)

        if isinstance(model, list):
            fea_importance = []
            for m in model:
                m_importance = [(i, j) for i, j in zip(m.feature_name_, m.feature_importances_)]
                m_importance.sort(key=lambda x: x[1], reverse=True)
                fea_importance.append(m_importance)
        else:
            fea_importance = [(i, j) for i, j in zip(model.feature_name_, model.feature_importances_)]
            fea_importance.sort(key=lambda x: x[1], reverse=True)
        self.importance_ = fea_importance

        if set_in_sample:
            if isinstance(model, list):
                y_pre = model[1].predict(x_train)
            else:
                y_pre = model.predict(x_train)
            self.in_sample_predict = pd.DataFrame({
                'time': new_df['ds'].values,
                'y': y_train.values,
                'y_pre': y_pre
            })
            self.set_naive_error_interval()

        if return_model:
            return model
        self.model = model

    def model_cross_evaluate(self, *args, test_n: int = 100,
                             cv: Optional[int] = 5, easy=True) -> pd.DataFrame:
        if not easy:
            return super().model_cross_evaluate(data=args[0], test_n=test_n, cv=cv)
        df_train = self.cross_df.dropna().reset_index(drop=True)
        kv = KFold(n_splits=cv)
        test_all = []
        metrics_info_test = []
        i = 0
        for train_index, test_index in kv.split(df_train):
            train, test = df_train.iloc[train_index], df_train.iloc[test_index]
            train_x = train.drop(['y', 'ds'], axis=1)
            train_y = train['y']
            test_x = test.drop(['y', 'ds'], axis=1)
            test_y = test['y']
            gbm_params = copy.copy(self.gbm_params)
            if 'gamma' in gbm_params:
                gbm_params.pop('gamma')
                gbm_params['objective'] = 'regression'
            model = LGBMRegressor(**gbm_params, random_seed=12)
            model.fit(train_x, train_y)
            pre_x_test = model.predict(test_x)
            pre_x_test_df = pd.DataFrame({
                'ds': test['ds'].values, 'y': test_y.values, 'y_pre': pre_x_test
            })
            test_all.append(pre_x_test_df)
            error_metrics_test = self.metrics(test_y.values, pre_x_test)
            metrics_info_test.append(error_metrics_test)
            i += 1
        lower_p = 100 * (1.0 - self.interval_width) / 2
        upper_p = 100 * (1.0 + self.interval_width) / 2
        test_all_df = pd.concat(test_all, axis=0).reset_index(drop=True)
        test_all_df['error'] = test_all_df['y'] - test_all_df['y_pre']
        error_lower, error_upper = np.percentile(test_all_df['error'].values, [lower_p, upper_p])
        self.error_lower = error_lower
        self.error_upper = error_upper
        metrics_info_test_df = pd.DataFrame(metrics_info_test)
        metrics_info_test_df['cv_batch'] = range(1, cv + 1)
        self.metrics_ = metrics_info_test_df[['mae', 'smape', 'corr', 'rmse', 'mse']].mean().to_dict()
        del self.cross_df
        return metrics_info_test_df

    def _predict(self, test_data: TSData, test_df, model):
        test_df['y'] = None
        test_result = test_data.df.copy()
        if self.step_predict:
            all_df = pd.concat([self.train_df, test_df], axis=0)
            all_df = self._check_type(all_df).reset_index(drop=True)
            tail_number = int(1.2 * self.Number)
            train_num = tail_number
            all_df = all_df.iloc[-(tail_number + len(test_df)):, :].reset_index(drop=True)
            cache_cols = list(all_df.columns)
            for i in tqdm(range(len(test_df)), desc='Predict Num'):
                lag_df_i = self._lag_ma_feature(all_df[['ds', 'y']])
                all_df = pd.merge(all_df, lag_df_i, on='ds', how='inner')
                i_x_df = all_df.drop(['ds', 'y'], axis=1)
                dim = i_x_df.shape[1]
                i_x = i_x_df.iloc[train_num + i, :].values.reshape(1, dim)
                pre_i = model.predict(i_x)
                all_df['y'][train_num + i] = pre_i[0]
                all_df = all_df[cache_cols]
            test_result['y_pre'] = all_df['y'][-len(test_df):].values
        else:
            test_df = test_df.drop(['ds', 'y'], axis=1)
            test_df = self._check_type(test_df)
            pre_test = model.predict(test_df)
            test_result['y_pre'] = pre_test
        return test_result

    def predict(self, test_data: TSData, *args, model=None):
        """Make predictions on test data.

        Parameters
        ----------
        test_data : TSData
            Test time series data.
        model : LGBMRegressor, optional
            Trained model. Uses self.model if not provided.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: ds, y, y_pre (and lower_limit/upper_limit if quantile_loss).
        """
        super().predict(test_data)
        if model is None:
            model = self.model
        test_feature = []
        if self.use_prophet:
            df_test1 = self._predict_prophet(test_data=test_data.df)
            test_feature.append(df_test1)
            del df_test1
        df_test2 = self._base_features(test_data).drop('y', axis=1).reset_index(drop=True)
        test_feature.append(df_test2)
        del df_test2
        if self.include_expanding:
            df_test4 = self._predict_history(test_data)
            if df_test4 is not None:
                test_feature.append(df_test4)
                del df_test4

        test_df = self._merge_feature(test_feature)

        if self.quantile_loss:
            m_lower = model[0]
            m = model[1]
            m_upper = model[2]
            test_result = self._predict(test_data, test_df, m)
            test_result_lower = self._predict(test_data, test_df, m_lower)
            test_result_upper = self._predict(test_data, test_df, m_upper)
            test_result['lower_limit'] = test_result_lower['y_pre'].values
            test_result['upper_limit'] = test_result_upper['y_pre'].values
            if self.wma_stacking:
                test_result['error_lower'] = test_result['y_pre_lower'] - test_result['y_pre']
                test_result['error_upper'] = test_result['y_pre_upper'] - test_result['y_pre']
                test_result = self._merge_wma(test_result)
                test_result['lower_limit'] = test_result['error_lower'] + test_result['y_pre']
                test_result['upper_limit'] = test_result['error_upper'] + test_result['y_pre']
                test_result = test_result.drop(['error_lower', 'error_upper'], axis=1)
            return test_result
        else:
            test_result = self._predict(test_data, test_df, model)
            return self._merge_wma(test_result)

    def inference(self, in_data: TSData, forecast_num=20):
        """Run inference to forecast future values.

        Parameters
        ----------
        in_data : TSData
            Input time series data.
        forecast_num : int, default=20
            Number of future points to forecast.

        Returns
        -------
        pd.DataFrame
            Forecast with time, value, lower_limit, upper_limit columns.
        """
        if len(in_data) < self.Number:
            raise DataError(f'Insufficient data: need at least {self.Number}, got {len(in_data)}')

        test_data = in_data.make_future_data(forecast_num)
        in_df = in_data.df.copy()
        inference_df = test_data.df.copy()
        all_df = pd.concat([in_df, inference_df], axis=0).reset_index(drop=True)
        in_data.df = all_df

        feature = []
        if self.use_prophet:
            df_test1 = self._predict_prophet(test_data=all_df)
            feature.append(df_test1)
            del df_test1
        df_test2 = self._base_features(in_data).drop('y', axis=1).reset_index(drop=True)
        feature.append(df_test2)
        del df_test2
        if self.include_expanding:
            df_test4 = self._predict_history(in_data)
            if df_test4 is not None:
                feature.append(df_test4)
                del df_test4

        all_feature_df = self._merge_feature(feature)
        all_feature_df['y'] = in_data.get_value().values
        test_result = test_data.df.copy()

        if self.step_predict:
            all_feature_df = self._check_type(all_feature_df).reset_index(drop=True)
            cache_cols = list(all_feature_df.columns)
            in_num = len(in_df)
            for i in tqdm(range(forecast_num), desc='Inference Num'):
                lag_df_i = self._lag_ma_feature(all_feature_df[['ds', 'y']])
                all_feature_df = pd.merge(all_feature_df, lag_df_i, on='ds', how='inner')
                i_x_df = all_feature_df.drop(['ds', 'y'], axis=1)
                dim = i_x_df.shape[1]
                i_x = i_x_df.iloc[in_num + i, :].values.reshape(1, dim)
                pre_i = self.model.predict(i_x)
                all_feature_df['y'][in_num + i] = pre_i[0]
                all_feature_df = all_feature_df[cache_cols]
            test_result['y_pre'] = all_feature_df['y'][-forecast_num:].values
        else:
            test_df = all_feature_df.drop(['ds', 'y'], axis=1).iloc[-forecast_num:, :]
            test_df = self._check_type(test_df)
            pre_test = self.model.predict(test_df)
            test_result['y_pre'] = pre_test

        test_result.rename(columns={'ds': 'time', 'y_pre': 'value'}, inplace=True)
        test_result = self._merge_wma(test_result)
        return self._predict_result(test_result)

    @staticmethod
    def month_label(ds):
        ds = pd.Timestamp(ds)
        _year = ds.year
        _month = ds.month
        m_last_day = pd.Timestamp(year=_year, month=_month, day=calendar.monthrange(_year, _month)[1])
        m_first_day = pd.Timestamp(year=_year, month=_month, day=1)
        if m_last_day - ds <= pd.Timedelta(days=0):
            return 0  # end of month
        if ds - m_first_day <= pd.Timedelta(days=0):
            return 1  # start of month
        return 2

    def _base_features(self, data: TSData):
        year = pd.Timestamp(data.get_index().values[0]).year
        hc = hld.China(years=year)
        df2 = data.df.copy(deep=True)

        def __ds_feature(ds):
            ds_year = ds.year
            ds_month = ds.month
            ds_hour = ds.hour
            ds_minute = ds.minute
            ds_week = ds.week
            ds_weekday = ds.weekday() + 1
            m_last_day = pd.Timestamp(year=ds_year, month=ds_month,
                                      day=calendar.monthrange(ds_year, ds_month)[1])
            m_first_day = pd.Timestamp(year=ds_year, month=ds_month, day=1)
            ds_month_label = 2
            if m_last_day - ds <= pd.Timedelta(days=0):
                ds_month_label = 0
            if ds - m_first_day <= pd.Timedelta(days=0):
                ds_month_label = 1
            near_first_days = (ds - m_first_day).days
            near_last_days = (m_last_day - ds).days
            near_weekend_days = (ds_weekday - 6 + ds_weekday - 7) / 2
            if 11 >= ds_hour >= 8:
                ds_hour_label = 1
            elif 13 >= ds_hour >= 12:
                ds_hour_label = 2
            elif 18 >= ds_hour >= 14:
                ds_hour_label = 3
            elif 22 >= ds_hour >= 19:
                ds_hour_label = 4
            else:
                ds_hour_label = 5
            is_weekend = 1 if ds_weekday > 5 else 0
            is_holiday = 1 if ds.strftime('%Y-%m-%d') in hc else 0
            return [ds_hour, ds_minute, ds_week, ds_weekday, ds_month_label, ds_hour_label,
                    near_first_days, near_last_days, near_weekend_days, is_weekend, is_holiday]

        if not hasattr(self, 'freq_encoder'):
            self.freq_encoder = data.freq_encoder()
        freq = data.freq
        ds_features = ['ds_hour', 'ds_minute', 'ds_week', 'ds_weekday', 'ds_month_label',
                       'ds_hour_label', 'near_first_days', 'near_last_days', 'near_weekend_days',
                       'is_weekend', 'is_holiday']
        category_features = ['ds_month_label', 'ds_hour_label', 'is_weekend', 'is_holiday']

        df2[ds_features] = df2.apply(lambda x: __ds_feature(x['ds']), axis=1, result_type="expand")
        if freq >= pd.Timedelta(hours=1):
            df2.drop('ds_minute', axis=1, inplace=True)
            ds_features.remove('ds_minute')
        if freq >= pd.Timedelta(days=1):
            df2.drop(['ds_hour', 'ds_hour_label'], axis=1, inplace=True)
            ds_features.remove('ds_hour')
            ds_features.remove('ds_hour_label')
            category_features.remove('ds_hour_label')
        for f in ds_features:
            if f in category_features:
                self.base_feature_[f] = True
            else:
                self.base_feature_[f] = False
        return df2

    def predict_future(self, forecast_data: TSData):
        future_df = self.predict(forecast_data)
        future_df.rename(columns={'ds': 'time', 'y_pre': 'value'}, inplace=True)
        return self._predict_result(future_df, has_quantile=self.quantile_loss)

    def model_self_evaluate(self, *args, **kwargs):
        pass

    def grid_search(self, train_x, train_y):
        param = {
            'reg_alpha': [0, 0.01, 0.1, 1, 10],
            'reg_lambda': [0, 0.01, 0.1, 1, 10]
        }
        gc = GridSearchCV(LGBMRegressor(learning_rate=0.05, n_estimators=400), param_grid=param,
                          scoring='neg_mean_absolute_error', cv=5, n_jobs=-1)
        gc.fit(train_x, train_y)
        logger.info(f'LightGBM best params: {gc.best_params_}, best_score: {gc.best_score_}')
        return gc.best_params_
