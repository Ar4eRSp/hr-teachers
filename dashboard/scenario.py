"""Проверка и оценка одного условного профиля без выбора сотрудника."""
import logging

import pandas as pd

import data
import explanations
import metrics as mt


PED = 'experience_age_pedagogic_clean'
OTHER = 'experience_age_other_clean'
DEFAULTS = {
    'age': 29, PED: 4, OTHER: 0, 'n_subjects': 2, 'n_parallels': 5,
    'min_parallel': 5, 'max_parallel': 9, 'sex': 0, 'class_manager': 1,
    'edu_higher': 1, 'edu_pedagogical': 1, 'pk_recent': 0, 'pk_this_year': 0,
    'retraining': 0, 'main_position_cat': 'учитель', 'academic_degree_cat': 'не_найдено',
    'category_qual_cat': 'не_найдено', 'district': 'Восточный округ',
}
LABELS = {
    'district': 'Округ', 'main_position_cat': 'Основная должность', 'sex': 'Пол',
    'age': 'Возраст, лет', PED: 'Педагогический стаж, лет', OTHER: 'Прочий стаж, лет',
    'category_qual_cat': 'Квалификационная категория', 'edu_higher': 'Высшее образование',
    'edu_pedagogical': 'Высшее педагогическое образование',
    'n_subjects': 'Число предметов', 'n_parallels': 'Число параллелей',
    'min_parallel': 'Младшая параллель', 'max_parallel': 'Старшая параллель',
    'pk_recent': 'Повышение квалификации или ДПО за три года',
    'pk_this_year': 'Запись об обучении за год среза', 'retraining': 'Профпереподготовка',
    'academic_degree_cat': 'Учёная степень', 'class_manager': 'Классное руководство',
}
OPTIONS = {
    'district': {name: name for name in data.DISTRICTS},
    'main_position_cat': {name: name.capitalize() for name in data.POSITIONS},
    'category_qual_cat': mt.CAT_LABELS,
    'academic_degree_cat': {'не_найдено': 'Нет сведений', 'кандидат': 'Кандидат наук',
                            'доктор': 'Доктор наук'},
    'sex': {0: 'Женский', 1: 'Мужской'},
}
YES_NO = {0: 'Нет', 1: 'Да'}
# Границы формы по всей витрине. Сумма стажей проверяется отдельно, как в ноутбуке.
AGE_MIN, AGE_MAX = int(data.DF.age.min()), int(data.DF.age.max())
LIMITS = {
    'age': (AGE_MIN, AGE_MAX), PED: (0, AGE_MAX - 14), OTHER: (0, AGE_MAX - 14),
    'n_subjects': (1, int(data.DF.n_subjects.max())), 'n_parallels': (1, 11),
    'min_parallel': (1, 11), 'max_parallel': (1, 11),
}


class InvalidProfile(ValueError):
    """Ошибка в заполнении формы."""


def profile(settings):
    """Проверяем поля одной формы и согласованность связанных ответов."""
    if settings.keys() != DEFAULTS.keys():
        raise InvalidProfile('Проверьте набор параметров профиля.')
    row = settings.copy()
    # Как и в витрине, два стажа могут быть неизвестны только одновременно.
    unknown_experience = row[PED] is None and row[OTHER] is None
    for key, value in row.items():
        if unknown_experience and key in (PED, OTHER):
            continue
        if key in LIMITS:
            low, high = LIMITS[key]
            if type(value) is not int or not low <= value <= high:
                raise InvalidProfile(f'Укажите целое число от {low} до {high} для поля «{LABELS[key]}».')
        elif type(value) is not type(DEFAULTS[key]) or value not in OPTIONS.get(key, YES_NO):
            raise InvalidProfile(f'Выберите значение из списка для поля «{LABELS[key]}».')

    max_experience = row['age'] - 14
    if not unknown_experience and row[PED] + row[OTHER] > max_experience:
        raise InvalidProfile(f'Для этого возраста сумма стажей не должна превышать {max_experience} лет.')
    for key in (PED, OTHER):
        row[key] = float('nan') if unknown_experience else float(row[key])

    count = row['n_parallels']
    span = row['max_parallel'] - row['min_parallel'] + 1
    if span < 1:
        raise InvalidProfile('Номер младшей параллели не может превышать номер старшей.')
    if count == 1 and span != 1:
        raise InvalidProfile('При одной параллели укажите одинаковые младшую и старшую параллели.')
    if count > span:
        raise InvalidProfile(f'В указанных границах число параллелей не может превышать {span}.')
    if row['edu_pedagogical'] and not row['edu_higher']:
        raise InvalidProfile('Для высшего педагогического образования укажите наличие высшего образования.')
    if row['pk_this_year'] and not row['pk_recent']:
        raise InvalidProfile('Запись за год среза входит в обучение за три года. Отметьте оба поля.')
    return row


def predict(predictor, settings):
    """В прогноз и SHAP передаётся одна и та же строка в порядке из метаданных."""
    row = profile(settings)
    meta = predictor.meta
    features = meta['features']
    if set(row) != set(features):
        raise ValueError('Признаки профиля не соответствуют модели')
    frame = pd.DataFrame([row], columns=features)
    frame['prob_remain'], frame['prob_leave'] = predictor.probabilities(frame)
    frame = mt.add_risk(frame)
    try:
        values = explanations.checked_shap(predictor.model, meta, frame)
    except Exception:
        logging.getLogger(__name__).exception('Не удалось объяснить условный прогноз')
        values = None
    return frame, values
