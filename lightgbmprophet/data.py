import pandas as pd
import numpy as np
from copy import copy
from typing import Optional, Generator


class DataError(Exception):
    def __init__(self, msg):
        self.msg = msg


class TSData(object):
    """Time Series Data container for LightGBMProphet.

    Parameters
    ----------
    df : pd.DataFrame
        Time series data with at least two columns: time and value.
    datetime_col : str, default='time'
        Column name for timestamps.
    value_col : str, default='value'
        Column name for the target value.
    """

    def __init__(self, df: pd.DataFrame, datetime_col='time',
                 value_col: str = 'value'):
        self.df = df
        self.datetime_col = datetime_col
        self.value_col = value_col
        if datetime_col not in ['time', 'ds'] or value_col not in ['value', 'y']:
            self.df = self.df.rename(columns={self.datetime_col: 'time', self.value_col: 'value'})
            self.datetime_col = 'time'
            self.value_col = 'value'
        self.decimal: int = 3
        self.nan_ratio = None

    def copy(self):
        df = self.df.copy(deep=True)
        c_self = copy(self)
        c_self.df = df
        return c_self

    def get_value(self):
        return self.df[self.value_col]

    def get_time(self) -> pd.Series:
        return self.df[self.datetime_col]

    def get_index(self):
        return self.df.index

    @property
    def start_time(self):
        return self.get_time()[0]

    @property
    def end_time(self):
        return self.get_time()[-1]

    def __len__(self):
        return len(self.df)

    def tail(self, n):
        tail_df = self.df.tail(n)
        obj = self.copy()
        obj.df = tail_df
        return obj

    @property
    def freq(self):
        return self.df[self.datetime_col].iloc[1] - self.df[self.datetime_col].iloc[0]

    def re_name(self):
        self.df.rename(columns={self.datetime_col: 'ds', self.value_col: 'y'}, inplace=True)
        self.datetime_col = 'ds'
        self.value_col = 'y'

    def make_future_data(self, forecast_num):
        end = self.get_index()[-1]
        future_date = pd.date_range(start=end, freq=self.freq, periods=forecast_num + 1,
                                    inclusive='right')
        future_df = pd.DataFrame({self.datetime_col: future_date, self.value_col: None})
        future_df.index = future_df[self.datetime_col]
        future_df.index.name = 'time_t'
        obj = self.copy()
        obj.df = future_df
        return obj

    def train_test_split(self, test_n: int):
        train_df, test_df = self.df.iloc[:-test_n, :], self.df.iloc[-test_n:, :]
        train_data = self.copy()
        test_data = self.copy()
        train_data.df = train_df
        test_data.df = test_df
        return train_data, test_data

    def cross_split(self, test_size: Optional[int] = None, n_splits: int = 5) -> Generator:
        if test_size is None:
            test_size = self.default_seasonal_period()
        n = len(self)
        for i in reversed(range(n_splits)):
            n_train = n - (i + 1) * test_size
            x_train, x_test = self.df.iloc[:n_train], self.df.iloc[n_train: n_train + test_size, :]
            assert x_train.shape[0] / x_test.shape[0] >= 3
            x_train_t = self.copy()
            x_train_t.df = x_train
            x_test_t = self.copy()
            x_test_t.df = x_test
            yield x_train_t, x_test_t

    def default_seasonal_period(self):
        if self.end_time - self.start_time < pd.Timedelta(days=3):
            return None
        freq_seconds = pd.Timedelta(self.freq).total_seconds()
        if freq_seconds >= 24 * 3600:
            periods = int((pd.Timedelta(30, 'D')) / self.freq)
        elif freq_seconds >= 3600:
            periods = int((pd.Timedelta(7, 'D')) / self.freq)
        else:
            periods = int((pd.Timedelta(1, 'D')) / self.freq)
        return periods

    def freq_encoder(self):
        if pd.Timedelta(minutes=5) <= self.freq < pd.Timedelta(hours=1):
            n = int(pd.Timedelta(days=1) / self.freq)
            encoder = {}
            for i in range(n):
                key = self.freq + (i - 1) * self.freq
                encoder[key] = i
            return encoder
        return {}

    def monthly_features(self, series=None, how='max'):
        freq = self.freq
        if series is None:
            series = self.get_value()

        def _convert_month(series_data, output_days):
            points_in_day = pd.Timedelta(days=1) // freq
            input_days = (series_data.index[-1] - series_data.index[0] + freq) // pd.Timedelta(days=1)
            ret = pd.Series(index=np.arange(points_in_day * output_days) * freq, dtype=np.float64)
            for i in range(points_in_day):
                ret[np.arange(i, points_in_day * output_days, points_in_day) * freq] = \
                    np.interp(x=np.arange(0, 1 + 1e-8, 1 / (output_days - 1)),
                              xp=np.arange(0, 1 + 1e-8, 1 / (input_days - 1)),
                              fp=series_data[np.arange(i, points_in_day * input_days, points_in_day) * freq])
            return ret

        month_lengths = [28, 29, 30, 31]
        freq = series.index[1] - series.index[0]
        df = pd.DataFrame({'value': series})
        beginning_month = df.index[0].to_period('M')
        end_month = df.index[-1].to_period('M')
        df = df.reindex(
            pd.date_range(start=beginning_month.to_timestamp(how='start'),
                          end=end_month.to_timestamp(how='end'),
                          freq=freq))
        df['month'] = df.index.to_period('M').to_timestamp()
        features = {month_length: [] for month_length in month_lengths}
        for month, monthly_data in df.groupby('month'):
            monthly_data.index -= monthly_data.month
            for month_length in month_lengths:
                features[month_length].append(_convert_month(monthly_data.value, month_length))
        for month_length in month_lengths:
            if how == 'max':
                month_feature = np.nanmax(features[month_length], axis=0)
            else:
                month_feature = np.nanmean(features[month_length], axis=0)
            features[month_length] = pd.DataFrame({
                'time_in_month': features[month_length][0].index,
                'month_length': month_length,
                'month_feature': month_feature
            })
        features = pd.concat([features[month_length] for month_length in month_lengths])
        return features

    def freq_history(self):
        use_day, use_week, use_month, use_hour = True, True, True, True
        time_range = self.get_index()[-1] - self.get_index()[0]
        if self.freq >= pd.Timedelta(hours=1):
            use_hour = False
        if time_range < pd.Timedelta(days=31) or self.freq >= pd.Timedelta(days=31):
            use_month = False
        if time_range < pd.Timedelta(days=7) or self.freq >= pd.Timedelta(days=7):
            use_week = False
        if time_range < pd.Timedelta(days=1) or self.freq >= pd.Timedelta(days=1):
            use_day = False
        history = {}
        series_data = self.get_value().to_frame()
        series_data.columns = ['value']
        if use_hour:
            series_data['hour'] = series_data.index.hour
            hour_dict = {}
            for k, v in series_data[['hour', 'value']].groupby('hour'):
                q1, q3 = np.percentile(v['value'], [25, 75])
                upper = q3 + 1.2 * (q3 - q1)
                lower = q3 - 1.2 * (q3 - q1)
                mean_value = v['value'].mean()
                std_value = np.std(v['value'])
                hour_dict[k] = upper, lower, mean_value, std_value
            history['hour'] = hour_dict
        if use_day:
            series_data['time_in_day'] = series_data.index - series_data.index.floor('D')
            day_dict = {}
            for k, v in series_data[['time_in_day', 'value']].groupby('time_in_day'):
                min_value, max_value = np.percentile(v['value'], [5, 95])
                mean_value = v['value'].mean()
                std_value = np.std(v['value'])
                day_dict[k] = min_value, max_value, mean_value, std_value
            history['day'] = day_dict
        if use_week:
            series_data['time_in_week'] = series_data.index - series_data.index.to_period('W').to_timestamp()
            week_features = series_data[['value', 'time_in_week']].groupby('time_in_week').mean().rename(
                {'value': 'week_feature'}, axis=1).reset_index(drop=False)
            week_dict = {}
            for k, v in week_features[['time_in_week', 'week_feature']].values:
                week_dict[k] = v
            history['week'] = week_dict
        if use_month:
            series_data['month_length'] = series_data.index.days_in_month
            series_data['time_in_month'] = series_data.index - series_data.index.to_period('M').to_timestamp()
            month_features = self.monthly_features().drop('month_length', axis=1)
            month_features = month_features.dropna().drop_duplicates()
            month_dict = {}
            for k, v in month_features[['time_in_month', 'month_feature']].values:
                month_dict[k] = v
            history['month'] = month_dict
        return history
