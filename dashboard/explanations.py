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
    # CatBoost объясняет второй класс. Если уход стоит первым, меняем знак и базы, и вкладов.
    if meta['classes'][0] == meta['positive_class']:
        values = -values
    # Последний столбец CatBoost — базовая оценка, остальные соответствуют признакам.
    contributions = pd.DataFrame(values[:, :-1], columns=features, index=frame.index)
    base = values[:, -1]
    return contributions, base


def checked_shap(model, meta, frame):
    """Сумма вкладов с базой даёт логарифм шансов. Сигмоида возвращает вероятность ухода."""
    contributions, base = shap_values(model, meta, frame)
    log_odds = base + contributions.sum(axis=1).to_numpy()
    probability = 1 / (1 + np.exp(-log_odds))
    if not np.allclose(probability, frame['prob_leave'], rtol=0, atol=1e-10):
        raise ValueError('SHAP не соответствует вероятностям ухода')
    return contributions


@dataclass
class Explanations:
    year: int
    version: str
    contributions: pd.DataFrame
    importance: pd.Series

    def group_mean(self, part):
        """Фильтры задают список id. Усредняем готовые вклады со знаком, без повторного прогноза."""
        ids = part.loc[mt.probabilities(part).notna(), 'id']
        if len(ids) < mt.MIN_GROUP or not part['year'].eq(self.year).all():
            return None
        if not ids.is_unique or not ids.isin(self.contributions.index).all():
            return None
        return self.contributions.loc[ids].mean()


def explain_forecast(model, meta, frame):
    """Один раз для всех прогнозов года, до применения фильтров Dash."""
    values = checked_shap(model, meta, frame)
    values.index = frame['id']
    importance = values.abs().mean()
    years = ' и '.join(map(str, meta['training_years']))
    version = f"CatBoost · версия {model.get_metadata()['model_guid'][:8]} · обучение за {years}"
    return Explanations(meta['forecast_year'], version, values, importance)
