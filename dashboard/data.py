"""Загрузка готовой витрины и применение сохранённой модели без подготовки признаков."""
from pathlib import Path
import json
import logging

import numpy as np
import pandas as pd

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
    features, cats = meta['features'], meta['categorical_features']
    forbidden = {'id', 'year', 'target', 'is_out_next_year', 'mobility_status',
                 'movement_type', 'next_school', 'school_num_next',
                 'prob_leave', 'prob_move', 'prob_stay', 'prob_remain', 'risk_level'}
    if (not features or len(features) != len(set(features))
            or forbidden.intersection(features) or not set(cats) <= set(features)):
        raise ValueError('Некорректный список признаков')
    year, years = meta['forecast_year'], meta['training_years']
    if type(year) is not int or not years or not all(type(y) is int and y < year for y in years):
        raise ValueError('Годы обучения должны предшествовать году прогноза')
    classes = list(model.classes_)
    if len(classes) != 2 or set(classes) != {0, 1} or classes != meta['classes']:
        raise ValueError('Классы модели должны совпадать с метаданными: 0 и 1')
    if model.feature_names_ != features:
        raise ValueError('Порядок признаков не совпадает с моделью')
    if {features[i] for i in model.get_cat_feature_indices()} != set(cats):
        raise ValueError('Категориальные признаки не совпадают с моделью')


def load_predictions(df, model_dir=MODEL_DIR):
    """При любой ошибке модели оставляем аналитику доступной без прогноза."""
    result = df.assign(prob_leave=np.nan)
    model_path = Path(model_dir) / 'catboost_churn.cbm'
    metadata_path = Path(model_dir) / 'metadata.json'
    if not model_path.is_file() or not metadata_path.is_file():
        return result, 'Прогноз недоступен: не найден файл модели или её описания.'
    try:
        from catboost import CatBoostClassifier

        meta = json.loads(metadata_path.read_text(encoding='utf-8'))
        model = CatBoostClassifier().load_model(str(model_path), format='cbm')
        _validate_model(model, meta)
        if df.duplicated(['id', 'year']).any():
            raise ValueError('Нужен уникальный ключ id, year')
        mask = df['year'].eq(meta['forecast_year'])
        if not mask.any():
            return result, 'Прогноз недоступен: в витрине нет года применения модели.'
        if 'target' in df and df.loc[mask, 'target'].notna().any():
            raise ValueError('Для года применения уже известны исходы')
        X = df.loc[mask, meta['features']]
        if X[meta['categorical_features']].isna().any().any():
            raise ValueError('Нужно исправить категориальные пропуски в исходной витрине')
        proba = np.asarray(model.predict_proba(X), dtype=float)
        if (proba.shape != (len(X), 2) or not np.isfinite(proba).all()
                or (proba < 0).any() or (proba > 1).any()
                or not np.allclose(proba.sum(axis=1), 1, atol=1e-7)):
            raise ValueError('Некорректные вероятности модели')
        result.loc[mask, 'prob_leave'] = proba[:, meta['classes'].index(1)]
        return result, None
    except Exception:
        logging.getLogger(__name__).exception('Не удалось загрузить или применить бинарную модель')
        return result, 'Прогноз недоступен: модель не удалось применить к текущим данным.'


DF, MODEL_STATUS = load_predictions(load_data())
YEARS = sorted(int(y) for y in DF['year'].unique())
SCHOOL_INFO = (DF[['school_num', 'district', 'school_staff_complete']]
               .drop_duplicates('school_num').sort_values('school_num'))
DISTRICTS = sorted(DF['district'].dropna().unique())
POSITIONS = sorted(DF['main_position_cat'].unique())
SUBJECTS = sorted(s for s in DF['speciality'].dropna().unique() if s != 'не указано')
