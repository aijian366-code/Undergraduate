# 黄金价格实时分析系统 (Gold Realtime Analysis System)

> 端到端的黄金价格分析与预测仪表盘：**采集 → 清洗 → 特征 → 分析 → 预测 → 预警 → 决策**全链路。
> 基于 Streamlit + PyTorch + XGBoost + ARIMA，支持 yfinance 实时数据与本地 CSV 历史回放双模式。

---

## 一、功能概览

| 模块 | 功能 |
|---|---|
| 数据采集 | yfinance 实时拉取 (`GC=F` 黄金期货, `DX-Y.NYB` 美元指数, `CL=F` 原油, `^TNX` 美债, `^VIX` 恐慌指数) + 本地 CSV 历史回放 |
| 数据清洗 | 去重 / 缺失填充 / IQR 异常检测 / 缩尾 / 交易日对齐 |
| 特征工程 | MA / EMA / RSI / MACD / 布林带 / ATR / 对数收益率 / 滚动波动率 / 日内振幅 |
| 实时监控 | K 线 + 均线 + 布林带 + 峰谷识别 + 成交量 + MACD + RSI 仪表盘 |
| 关联分析 | 多因子相关矩阵 + 滚动相关系数 + 散点回归 |
| 价格预测 | ARIMA / SARIMA、XGBoost (log return)、LSTM (PyTorch, log return) 三模型对比 |
| 模型评估 | walk-forward 回测，输出 MAE / RMSE / MAPE / 方向准确率 |
| 风险预警 | RSI 超买超卖 / 布林带突破 / 振幅过大 / 波动率高位 / MACD 反转 5 类规则 |
| 决策辅助 | BUY/HOLD/SELL 信号 + 置信度 + 止损止盈位 + ATR 风控 + MA 双均线策略回测 |

---

## 二、目录结构

```
gold_realtime_system/
├── data/
│   ├── raw/XAU_1d_data.csv        # 原始日线数据 (Date;Open;High;Low;Close;Volume)
│   ├── processed/                  # 清洗 & 特征矩阵
│   └── cache/                      # yfinance 缓存
├── src/
│   ├── config.py                   # 全局配置 (路径、超参、阈值)
│   ├── utils/                      # 日志、通用指标
│   ├── data_collection/            # CSV 加载、yfinance、回放
│   ├── data_processing/            # 清洗、特征工程
│   ├── analysis/                   # 波动率、关联、峰谷
│   ├── models/                     # ARIMA / XGBoost / LSTM / 评估器
│   ├── alerts/                     # 风险预警引擎
│   └── decision/                   # 信号生成 + 简易回测
├── pages/                          # Streamlit 多页应用
│   ├── 1_Realtime_Monitor.py       # 实时监控
│   ├── 2_Correlation_Analysis.py   # 关联分析
│   ├── 3_Forecast.py               # 价格预测
│   ├── 4_Risk_Alerts.py            # 风险预警
│   └── 5_Trading_Signals.py        # 交易决策
├── scripts/
│   ├── prepare_data.py             # 一次性数据准备
│   └── train_models.py             # 离线训练 ARIMA + XGBoost + LSTM
├── models_saved/                   # 训练后的模型权重
├── logs/                           # 系统日志
├── app.py                          # Streamlit 主入口
├── requirements.txt
└── README.md
```

---

## 三、快速开始

### 1. 环境
- **Python 3.9+** (已在 Python 3.9.13 验证)
- Windows / macOS / Linux 均可
- 需联网拉取 `yfinance` 实时数据；如纯离线，使用「历史回放」模式

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

如 PyPI 不通，使用国内镜像：

```bash
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

> 注：`pmdarima` 为可选项；若安装失败，ARIMA 会自动回退到 statsmodels grid search。

### 3. 数据准备

```bash
python scripts/prepare_data.py
```

输出：
- `data/processed/xau_processed.csv` — 清洗后 OHLCV
- `data/processed/xau_features.csv` — 特征矩阵 (24 列)

### 4. 模型训练 (可选；首次启动仪表盘会自动训练)

```bash
python scripts/train_models.py
```

输出：
- `models_saved/arima.pkl`、`models_saved/xgboost.pkl`、`models_saved/lstm.pt`
- `models_saved/metrics_compare.csv` — 三模型评估对比
- `models_saved/predictions_test.csv` — 测试集预测序列

### 5. 启动仪表盘

```bash
streamlit run app.py
```

浏览器打开 `http://localhost:8501`，从左侧导航进入各功能页。

---

## 四、关键设计

### 1. 实时性
- **回放模拟器** (`src/data_collection/replay_simulator.py`)：将历史 CSV 按时序"快放"，配合 `streamlit-autorefresh` 实现可控的"实时流"，断网也能演示。
- **yfinance 拉取**：内置 30s TTL 缓存避免限频，失败自动回退本地 CSV。
- **风险预警**：每次 K 线推进 (~5s) 在毫秒级评估 5 条规则，主仪表盘端到端延迟 < 1s。

### 2. 模型设计要点
- **ARIMA**：`pmdarima.auto_arima` 自动定阶；不可用时降级 grid search
- **XGBoost** / **LSTM** 均预测**对数收益率**而非绝对价格，避免树/网络无法外推训练范围之外的价格 (黄金价格趋势性强，2004 ~ 380 USD → 2025 ~ 3400 USD)。
- **walk-forward 评估**：每 5 ~ 10 步重训一次，模拟真实在线学习。

### 3. 风险预警规则
| 规则 | 触发条件 | 严重程度 |
|---|---|---|
| RSI_OVERBOUGHT/OVERSOLD | RSI(14) >= 70 或 <= 30 | WARN |
| BB_BREAK_UP/DOWN | 收盘突破布林带上下轨 | HIGH |
| HIGH_AMPLITUDE | 日内振幅 > 2% | HIGH |
| VOL_HIGH_REGIME | 年化波动率 >= 历史 95 分位 | HIGH/CRITICAL |
| MACD_REVERSAL | MACD 柱由负转正/正转负 | INFO |

### 4. 信号策略
综合评分：
```
score = 0.30·MA_cross + 0.25·MACD + 0.15·RSI + 0.30·Model_pred
```
按风险偏好 (`conservative` / `balanced` / `aggressive`) 调整阈值与 ATR 倍数。

---

## 五、数据来源

- **本地数据**：`data/raw/XAU_1d_data.csv` — 黄金日线 OHLCV (5391 行, 2004-06-11 ~ 2025-06-06)，原 Kaggle 数据集
- **实时数据**：[Yahoo Finance](https://finance.yahoo.com/) via `yfinance` Python 库
  - `GC=F` 黄金期货
  - `DX-Y.NYB` 美元指数 (DXY)
  - `CL=F` WTI 原油
  - `^TNX` 10 年期美债收益率
  - `^VIX` 波动率指数

---

## 六、使用建议

### 论文 / 报告写作
1. **数据展示**：进入「实时监控」截屏 K 线 + 技术指标
2. **关联分析**：截屏滚动相关系数曲线 + 相关矩阵热力图
3. **预测对比**：截屏「价格预测」页面的指标表 + 测试集曲线
4. **风险预警**：手动调整侧栏阈值，触发不同规则截屏告警卡片
5. **决策示例**：分别选择三种风险偏好截屏对比结果

### 拓展方向
- 补充新闻情绪因子 (NLP)
- 接入 Tushare / Wind 等更高频数据源
- 引入 Transformer / N-BEATS 等更强预测模型
- 增加交易回测的滑点与冲击成本
- 部署到云端 (Streamlit Cloud / Docker)

---

## 七、运行与排错

| 现象 | 解决 |
|---|---|
| `pip install scipy` 403 | 切换到 `https://mirrors.aliyun.com/pypi/simple/` |
| yfinance 拉取失败 | 自动回退到本地 CSV，不影响演示 |
| LSTM 训练慢 | `src/config.py` 中调小 `LSTM_CFG.epochs` (默认 30) |
| ARIMA 拟合警告 | 已配置 `warnings.filterwarnings("ignore")`，不影响结果 |

> **风险提示**：本系统仅作课程/科研演示用途，输出的交易信号不构成投资建议。
