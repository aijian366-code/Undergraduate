"""模型评估器：walk-forward + 多模型对比。"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src.utils.metrics import all_metrics


def walk_forward_evaluate(model_factory,
                          series: pd.Series,
                          n_test: int = 30,
                          step: int = 1) -> dict:
    """
    walk-forward：用前 n-n_test 训练，每步预测 1 步并滚动加入。
    model_factory: 无参 callable, 每次调用返回新模型实例
    """
    series = series.astype(float).dropna()
    if len(series) <= n_test + 10:
        raise ValueError("样本不足以做 walk-forward")

    train = series.iloc[:-n_test].copy()
    test = series.iloc[-n_test:].copy()
    preds = []

    model = model_factory()
    model.fit(train)
    for i, (_, true_v) in enumerate(test.items()):
        p = float(np.asarray(model.predict(1))[0])
        preds.append(p)
        # 重训成本高的模型可改为 partial-update；此处简化为每 5 步重训
        if (i + 1) % 5 == 0 and i + 1 < n_test:
            new_train = pd.concat([train, test.iloc[: i + 1]])
            try:
                model = model_factory().fit(new_train)
            except Exception:
                pass
    y_true = test.values
    y_pred = np.asarray(preds)
    metrics = all_metrics(y_true, y_pred)
    return {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "test_index": test.index,
    }


def compare_models(results: Dict[str, dict]) -> pd.DataFrame:
    """汇总指标到 DataFrame，便于展示对比。"""
    rows = []
    for name, r in results.items():
        m = r["metrics"]
        rows.append({"model": name, **m})
    return pd.DataFrame(rows).set_index("model").round(4)
