"""Загрузка витрины и общей бинарной модели для сводок и условного профиля."""
from dataclasses import dataclass
from pathlib import Path
import json
import logging

import numpy as np
import pandas as pd

from explanations import explain_forecast

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
MODEL_DIR = ROOT / 'models'


def load_data():
    return pd.read_parquet(DATA_DIR / 'teachers.parquet')


def _validate_model(model, meta):
    """Проверить задачу, хронологию и соответствие сохранённого CatBoost описанию."""
    if (meta['schema_version'] != 1 or meta['task'] != 'binary_leave'
            or meta['target'] != 'target' or meta['positive_class'] != 1):
        raise ValueError('Ожидается бинарная модель с target=1 для ухода')
    features = meta['features']
    categorical = set(meta['categorical_features'])
    forbidden = {'id', 'year', 'target', 'is_out_next_year', 'mobility_status',
                 'movement_type', 'next_school', 'school_num_next',
                 'prob_leave', 'prob_move', 'prob_stay', 'prob_remain', 'risk_level'}
    if not features or len(features) != len(set(features)):
        raise ValueError('Некорректный список признаков')
    if forbidden.intersection(features) or not categorical.issubset(features):
        raise ValueError('Некорректный состав признаков')

    forecast_year = meta['forecast_year']
    training_years = meta['training_years']
    if type(forecast_year) is not int or not training_years:
        raise ValueError('Не указаны годы обучения или год прогноза')
    if any(type(year) is not int or year >= forecast_year for year in training_years):
        raise ValueError('Годы обучения должны предшествовать году прогноза')

    classes = list(model.classes_)
    if classes not in ([0, 1], [1, 0]) or classes != meta['classes']:
        raise ValueError('Классы модели должны совпадать с метаданными: 0 и 1')
    if model.feature_names_ != features:
        raise ValueError('Порядок признаков не совпадает с моделью')
    if {features[i] for i in model.get_cat_feature_indices()} != categorical:
        raise ValueError('Категориальные признаки не совпадают с моделью')


@dataclass(frozen=True)
class BinaryModel:
    model: object
    meta: dict

    def probabilities(self, frame):
        """Вероятности присутствия и ухода в этом порядке, независимо от порядка классов."""
        # В витрине и в форме уже есть все 18 признаков. Порядок столбцов задаёт модель.
        X = frame[self.meta['features']]
        if X[self.meta['categorical_features']].isna().any().any():
            raise ValueError('Пропуск в категориальном признаке')
        proba = np.asarray(self.model.predict_proba(X), dtype=float)
        if proba.shape != (len(X), 2) or not np.isfinite(proba).all():
            raise ValueError('Некорректные вероятности модели')
        if (proba < 0).any() or (proba > 1).any():
            raise ValueError('Вероятности вне диапазона от 0 до 1')
        if not np.allclose(proba.sum(axis=1), 1, atol=1e-7):
            raise ValueError('Сумма вероятностей двух классов должна равняться единице')
        classes = self.meta['classes']
        return proba[:, classes.index(0)], proba[:, classes.index(1)]


def _prepare_forecast(df, model_dir, *, explain):
    """При любой ошибке модели оставляем аналитику доступной без прогноза."""
    result = df.assign(prob_leave=np.nan)
    model_dir = Path(model_dir)
    model_path = model_dir / 'catboost_churn.cbm'
    metadata_path = model_dir / 'metadata.json'
    if not model_path.is_file() or not metadata_path.is_file():
        return result, 'Прогноз недоступен: не найден файл модели или её описания.', None, None
    try:
        from catboost import CatBoostClassifier

        meta = json.loads(metadata_path.read_text(encoding='utf-8'))
        model = CatBoostClassifier().load_model(str(model_path), format='cbm')
        _validate_model(model, meta)
        if df.duplicated(['id', 'year']).any():
            raise ValueError('Нужен уникальный ключ id, year')
        mask = df['year'] == meta['forecast_year']
        forecast = df.loc[mask]
        if forecast.empty:
            return result, 'Прогноз недоступен: в витрине нет года применения модели.', None, None
        if 'target' in forecast and forecast['target'].notna().any():
            raise ValueError('Для года применения уже известны исходы')
        predictor = BinaryModel(model, meta)
        _, leave = predictor.probabilities(forecast)
        result.loc[mask, 'prob_leave'] = leave
    except Exception:
        logging.getLogger(__name__).exception('Не удалось загрузить или применить бинарную модель')
        return result, 'Прогноз недоступен: модель не удалось применить к текущим данным.', None, None

    explanations = None
    if explain:
        try:
            explanations = explain_forecast(model, meta, forecast.assign(prob_leave=leave))
        except Exception:
            logging.getLogger(__name__).exception('Не удалось объяснить прогноз с помощью SHAP')
    return result, None, explanations, predictor


def _load_forecast(df, model_dir, *, explain):
    """Независимая сверка файлов без замены модели запущенного приложения."""
    result, status, explanations, _ = _prepare_forecast(df, model_dir, explain=explain)
    return result, status, explanations


def load_predictions(df, model_dir=MODEL_DIR):
    """Сверка вероятностей без расчёта объяснений."""
    result, status, _, _ = _prepare_forecast(df, model_dir, explain=False)
    return result, status


DF, MODEL_STATUS, SHAP, PREDICTOR = _prepare_forecast(load_data(), MODEL_DIR, explain=True)
YEARS = sorted(int(y) for y in DF['year'].unique())
SCHOOL_INFO = (DF[['school_num', 'district', 'school_staff_complete']]
               .drop_duplicates('school_num').sort_values('school_num'))
DISTRICTS = sorted(DF['district'].dropna().unique())
POSITIONS = sorted(DF['main_position_cat'].unique())
SUBJECTS = sorted(s for s in DF['speciality'].dropna().unique() if s != 'не указано')
