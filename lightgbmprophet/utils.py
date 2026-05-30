import numpy as np
from scipy import stats


class TSFel(object):
    """Time Series Feature Extraction utilities for LightGBMProphet."""

    @staticmethod
    def peak_trough(value_list):
        peak_num = 0
        trough_num = 0
        for idx in range(1, len(value_list) - 1):
            if value_list[idx - 1] < value_list[idx] > value_list[idx + 1]:
                peak_num += 1
            if value_list[idx - 1] > value_list[idx] < value_list[idx + 1]:
                trough_num += 1
        return peak_num, trough_num

    @staticmethod
    def curve(value_list):
        x = 2 * np.sum(np.abs(value_list)) - (value_list[-1] + value_list[0])
        return np.sum(0.5 * 1 * np.abs(x))

    @staticmethod
    def min(value_list):
        return np.min(value_list)

    @staticmethod
    def max(value_list):
        return np.max(value_list)

    @staticmethod
    def median(value_list):
        return np.median(value_list)

    @staticmethod
    def mean(value_list):
        return np.mean(value_list)

    @staticmethod
    def std(value_list):
        return np.std(value_list)

    @staticmethod
    def skew(value_list):
        return stats.skew(value_list)

    @staticmethod
    def kurtosis(value_list):
        return stats.kurtosis(value_list)

    @staticmethod
    def mean_diff(value_list):
        return np.mean(np.diff(value_list))

    @staticmethod
    def sum_abs_diff(value_list):
        return np.sum(np.abs(np.diff(value_list)))

    @staticmethod
    def distance(value_list):
        diff_sig = np.diff(value_list).astype(float)
        return np.sum([np.sqrt(1 + diff_sig ** 2)])
