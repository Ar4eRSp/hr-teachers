"""SHAP для бинарного CatBoost. Для сотрудников в интерфейс передаются только агрегаты."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

import metrics as mt


def shap_values(model, meta, frame):
    """Вклады и база в логарифме шансов ухода для готовых строк или сценариев."""
    from catboost import Pool

    features = meta['features']
    pool = Pool(frame[features], cat_features=meta['categorical_features'])
    values = model.get_feature_importance(pool, type='ShapValues')
    if values.shape != (len(frame), len(features) + 1) or not np.isfinite(values).all():
        raise ValueError('Некорректные SHAP-вклады')
    raw = model.predict(pool, prediction_type='RawFormulaVal')
    if not np.allclose(values.sum(axis=1), raw, rtol=0, atol=1e-10):
        raise ValueError('База и SHAP-вклады не восстанавливают выход CatBoost')
    # В бинарном CatBoost raw относится ко второму классу в classes_.
    if meta['classes'].index(meta['positive_class']) == 0:
        values = -values
    return pd.DataFrame(values[:, :-1], columns=features, index=frame.index), values[:, -1]


@dataclass
class Explanations:
    year: int
    version: str
    contributions: pd.DataFrame
    importance: pd.Series

    def group_mean(self, part):
        """В пределах года применения ключ сотрудника уникален даже после смены индекса."""
        ids = part.loc[mt.probabilities(part).notna(), 'id']
        if len(ids) < mt.MIN_GROUP or not part['year'].eq(self.year).all() or not ids.is_unique:
            return None
        positions = self.contributions.index.get_indexer(ids)
        if (positions < 0).any():
            return None
        return self.contributions.iloc[positions].mean()


def checked_shap(model, meta, frame):
    """Проверка соответствия SHAP и вероятности класса ухода без привязки к сотрудникам."""
    values, base = shap_values(model, meta, frame)
    log_odds = base + values.sum(axis=1).to_numpy()
    if not np.allclose(1 / (1 + np.exp(-log_odds)), frame['prob_leave'], rtol=0, atol=1e-10):
        raise ValueError('SHAP не соответствует вероятностям ухода')
    return values, base


def explain_forecast(model, meta, frame):
    """Один раз для всех прогнозов года, до применения фильтров Dash."""
    values, _ = checked_shap(model, meta, frame)
    values.index = pd.Index(frame['id'])
    years = ' и '.join(map(str, meta['training_years']))
    version = f"CatBoost · версия {model.get_metadata()['model_guid'][:8]} · обучение за {years}"
    return Explanations(meta['forecast_year'], version, values, values.abs().mean())
