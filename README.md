# lightgbmprophet

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**LightGBMProphet** 是一个"Prophet 分解 + LightGBM 回归"混合架构的时间序列预测模型。

---

## 模型原理

### 核心思想

时间序列预测的难点在于同时捕捉**全局趋势**、**周期性模式**和**局部波动**。单一模型往往难以兼顾：

- **Prophet** 擅长分解趋势、季节性和节假日效应，但对复杂特征交互和非线性关系建模能力有限
- **LightGBM** 擅长高维特征回归和复杂模式学习，但缺乏对时间序列结构的先验理解

LightGBMProphet 的融合策略是：**用 Prophet 做时间结构分解，将分解结果作为特征输入 LightGBM，再叠加上百维手工时序特征，让 GBDT 模型自动学习最优组合**。

![LightGBMProphet 模型架构](model.png)

### 流程详解

#### 1. Prophet 分解路径

将原始时间序列 `(ds, y)` 输入 Prophet 模型，分解出以下分量作为特征：

| 分量 | 说明 |
|------|------|
| `trend` | 全局趋势（线性分段 + 变点检测） |
| `weekly / daily` | 周期性季节分量 |
| `yearly / holidays` | 年度季节 + 节假日效应 |
| `extra_regressors` | 自定义回归项（工作日标记、月位置等） |
| `seasonal_components` | 各季节分量的独立值（additive_terms, weekly_... 等） |

这些分量不是直接用于预测，而是作为 **LightGBM 的输入特征**，让 GBDT 学习如何组合它们。

#### 2. 特征工程路径

并行提取四类特征：

- **时间特征**：小时、分钟、星期几、月位置（月初/月末标签）、距月初天数、距月末天数、距周末天数、是否工作日、是否节假日
- **滞后特征**：`lag_1` ~ `lag_N`（最近 N 个历史值），以及天级别的远程滞后 `lag_day_1` ~ `lag_day_M`
- **滚动统计**：对每个滚动窗口大小 `n ∈ rolling`，计算 shift(1) 后的 rolling mean / min / max / std
- **EWMA 特征**：对每个衰减因子 `α ∈ ewma`，计算 shift(1) 后的指数加权移动平均
- **TSFel 统计**：对滞后窗口内的值向量提取统计量：min、max、mean、std、median、skew、kurtosis、peak/trough 计数、curve 面积、mean_diff、sum_abs_diff、distance（一阶差分后的路径长度）

#### 3. 特征融合

所有特征按 `ds`（时间戳）做 inner join 合并，形成 100~300 维的特征矩阵。类别特征被标记为 `category` dtype 以利用 LightGBM 的原生类别支持。

#### 4. LightGBM 预测

- **默认模式**：`LGBMRegressor(objective='rmse', num_iterations=400, learning_rate=0.05)`
- **逐步预测**（`step_predict=True`）：每预测一步，将结果回填到"y"列，重新计算滞后特征后预测下一步，解决多步预测中的特征漂移问题
- **分位数模式**（`quantile_loss=True`）：训练三个模型（α=0.05, 0.5, 0.95），直接输出预测区间，无需假设误差分布
- **特征重要性**：训练完成后输出特征重要性排序，可用于特征选择和模型解释

#### 5. 置信区间

两种区间估计方式：

| 方式 | 方法 |
|------|------|
| `naive`（默认） | 假设残差服从正态分布，`error = ±k·σ`（k 由 interval_width 确定） |
| `percentile` | 使用残差的百分位数，`[P_lower, P_upper]` |
| `quantile` | 直接通过分位数回归模型输出区间，无需残差假设 |

### 融合优势

这种"Prophet 分解 + LightGBM 回归"的架构带来了几个关键优势：

1. **结构先验 + 数据驱动**：Prophet 提供了时间序列的先验结构理解，LightGBM 在此基础上学习复杂非线性组合
2. **自动特征交互**：LightGBM 的树模型天然支持特征交互（如"是否节假日 × 滞后值"、"星期几 × 小时"等），无需手动构造交叉特征
3. **鲁棒性**：即使 Prophet 分解出现偏差，LightGBM 可以通过调整权重来补偿；反之亦然
4. **可解释性**：通过 Prophet 分量理解趋势和季节模式，通过 LightGBM 特征重要性理解局部驱动因素
5. **灵活扩展**：可以自由增减 Prophet 的季节模式、调整 LightGBM 的超参数、增加新的手工特征

---

## 特性

- **Prophet + LightGBM 混合架构**：利用 Prophet 进行时间序列分解，LightGBM 进行特征回归
- **丰富的特征工程**：自动生成滞后特征、滚动窗口统计、EWMA、时间特征（小时、星期、月位置、节假日等）
- **逐步预测模式**：支持递归式逐步预测，处理长期依赖
- **分位数预测**：支持分位数损失函数，直接输出预测区间
- **Prophet 模式**：支持工作日/非工作日、月初/月末等自定义季节模式
- **节假日支持**：内置多国节假日特征（中国、美国等）
- **交叉验证**：内置时间序列交叉验证和评估
- **特征重要性**：输出 LightGBM 特征重要性排序，辅助模型解释

## 安装

```bash
pip install lightgbmprophet
```

### 从源码安装

```bash
git clone https://github.com/emilywang/lightgbmprophet.git
cd lightgbmprophet
pip install -e .
```

## 快速开始

```python
import pandas as pd
from lightgbmprophet import LightGBMProphetModel
from lightgbmprophet.data import TSData

# 准备时间序列数据
df = pd.DataFrame({
    'time': pd.date_range('2024-01-01', periods=500, freq='h'),
    'value': 50 + 10 * (pd.date_range('2024-01-01', periods=500, freq='h').hour % 24 >= 8).astype(int)
             + 5 * (pd.date_range('2024-01-01', periods=500, freq='h').weekday < 5).astype(int)
             + np.random.normal(0, 3, 500)
})

# 封装为 TSData
data = TSData(df, datetime_col='time', value_col='value')
data.re_name()  # 重命名为 Prophet 兼容格式 (ds, y)

# 初始化模型
model = LightGBMProphetModel(
    lags=12,
    lags_day=3,
    use_prophet=True,
    step_predict=True,
)

# 训练模型
model.fit(data, set_in_sample=True)

# 预测未来 24 个时间点
future_data = data.make_future_data(24)
result = model.predict_future(future_data)

print(result[['time', 'value', 'lower_limit', 'upper_limit']])
```

## 详细示例

### 1. 基础预测

```python
# 训练集/验证集划分
train_data, val_data = data.train_test_split(test_n=50)

# 训练
model.fit(train_data)

# 验证集预测
val_pred = model.predict(val_data)

# 评估
metrics = model.metrics(val_data.get_value().values, val_pred['y_pre'].values)
print(metrics)
```

### 2. 使用分位数预测

```python
model = LightGBMProphetModel(
    lags=24,
    quantile_loss=True,
    use_prophet=True,
)
model.fit(data, set_in_sample=True)
```

### 3. 自定义 Prophet 模式

```python
model = LightGBMProphetModel(
    lags=12,
    prophet_mode=['weekend', 'month'],
    holidays='CN',  # 中国节假日
)
```

### 4. 交叉验证

```python
model = LightGBMProphetModel()
model.fit(data)  # 先训练
cv_result = model.model_cross_evaluate(data, test_n=100, cv=3)
print(cv_result)
```

### 5. 直接推理

```python
# 使用最后一段数据推理未来 48 个点
result = model.inference(data.tail(200), forecast_num=48)
print(result)
```

## 参数说明

### LightGBMProphetModel 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `lags` | int | 12 | 滞后阶数 |
| `lags_day` | int | 0 | 天级别的滞后阶数 |
| `rolling` | list | - | 滚动窗口大小列表 |
| `ewma` | list | [0.1,0.3,0.5,0.7,0.9] | EWMA 衰减因子 |
| `step_predict` | bool | True | 是否使用逐步预测 |
| `use_prophet` | bool | True | 是否使用 Prophet 分解 |
| `include_expanding` | bool | False | 是否包含扩展统计特征 |
| `ts_fel` | bool | True | 是否包含 TSFel 统计特征 |
| `quantile_loss` | bool | False | 是否使用分位数损失 |
| `prophet_mode` | list | None | Prophet 模式选项: 'weekend', 'month' |
| `holidays` | str | None | 国家代码（如 'CN'、'US'） |
| `wma_stacking` | str | None | WMA 集成方式: 'mean' 或 'max' |

### LightGBM 参数

可通过 `gbm_params` 属性调整：

```python
model = LightGBMProphetModel()
model.gbm_params.update({
    'learning_rate': 0.1,
    'num_iterations': 1000,
    'num_leaves': 31,
    'max_depth': -1,
})
```

## 项目结构

```
lightgbmprophet/
├── lightgbmprophet/
│   ├── __init__.py
│   ├── model.py        # 核心模型
│   ├── data.py         # 时序数据容器
│   ├── utils.py        # 特征提取工具
│   ├── log.py          # 日志
│   └── default_param.py # 默认参数
├── examples/
│   ├── quickstart.py
│   └── advanced.py
├── tests/
│   └── test_model.py
├── README.md
├── setup.py
├── requirements.txt
└── LICENSE
```

## License

MIT
