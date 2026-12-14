"""Фильтры: верхняя панель (год, округ, школа), боковые доп. фильтры и их применение к данным."""
import pandas as pd
from dash import html, dcc

from data import DF, YEARS, DISTRICTS, POSITIONS, SCHOOL_INFO, SUBJECTS
from metrics import CAT_LABELS, subject_label

ROLES = {
    'city': 'Городской уровень',
    'district': 'Окружной уровень',
    'director': 'Директор школы',
}

AGE_RANGE = (int(DF['age'].min()), int(DF['age'].max()))
EXP_RANGE = (0, int(DF['experience_age_pedagogic_clean'].max()))

ALL = 'all'
YES_NO = [{'label': 'Все', 'value': ALL}, {'label': 'Да', 'value': 1}, {'label': 'Нет', 'value': 0}]

# id фильтра → значение по умолчанию (по нему же считаются "активные" фильтры и сброс)
EXTRA_DEFAULTS = {
    'f-position': [],
    'f-subject': [],
    'f-sex': ALL,
    'f-age': list(AGE_RANGE),
    'f-exp': list(EXP_RANGE),
    'f-category': [],
    'f-degree': ALL,
    'f-edu-ped': ALL,
    'f-edu-match': ALL,
    'f-pk': ALL,
    'f-pp': ALL,
    'f-class': ALL,
    'f-staff': ['complete'],
}
EXTRA_IDS = list(EXTRA_DEFAULTS)

MULTI_COLUMNS = {
    'f-position': 'main_position_cat',
    'f-subject': 'speciality',
    'f-category': 'category_qual_cat',
}
BINARY_COLUMNS = {
    'f-sex': 'sex',
    'f-edu-ped': 'edu_pedagogical',
    'f-edu-match': 'edu_speciality_match',
    'f-pk': 'pk_recent',
    'f-pp': 'retraining',
    'f-class': 'class_manager',
}


def apply_filters(df: pd.DataFrame, values: dict, school: int | None = None) -> pd.DataFrame:
    """Все условия действуют и на город сравнения. Полнота не исключает выбранную школу."""
    selected = EXTRA_DEFAULTS | {key: value for key, value in values.items() if value is not None}
    mask = df['age'].between(*selected['f-age'])
    for fid, column in MULTI_COLUMNS.items():
        if selected[fid]:
            mask &= df[column].isin(selected[fid])
    for fid, column in BINARY_COLUMNS.items():
        if selected[fid] != ALL:
            mask &= df[column] == int(selected[fid])
    if selected['f-degree'] != ALL:
        has_degree = df['academic_degree_cat'] != 'не_найдено'
        mask &= has_degree == int(selected['f-degree'])
    # При полном диапазоне стаж может быть неизвестен.
    if tuple(selected['f-exp']) != EXP_RANGE:
        mask &= df['experience_age_pedagogic_clean'].between(*selected['f-exp'])
    if 'complete' in selected['f-staff']:
        mask &= (df['school_staff_complete'] == 1) | (df['school_num'] == school)
    return df[mask]


def active_count(values: dict) -> int:
    return sum(1 for k, d in EXTRA_DEFAULTS.items()
               if values.get(k) is not None and values.get(k) != d and k != 'f-staff')


def school_options(district: str | None) -> list[dict]:
    schools = SCHOOL_INFO
    if district:
        schools = schools[schools['district'] == district]
    return [{'label': f'Школа № {number}' + ('' if complete else ' · неполные данные'),
             'value': int(number)}
            for number, complete in zip(schools['school_num'], schools['school_staff_complete'])]


def _multi(fid, values):
    options = [{'label': subject_label(value), 'value': value} for value in values]
    return dcc.Dropdown(id=fid, options=options, value=EXTRA_DEFAULTS[fid], multi=True, placeholder='Все')


def _slider(fid):
    low, high = EXTRA_DEFAULTS[fid]
    return dcc.RangeSlider(id=fid, min=low, max=high, step=1, value=[low, high],
                           marks=None, tooltip={'placement': 'bottom', 'always_visible': False})


def _field(label, control):
    return html.Div([html.Label(label, className='field-label'), control], className='field')


def _radio(fid, options=YES_NO):
    return dcc.RadioItems(id=fid, options=options, value=EXTRA_DEFAULTS[fid],
                          className='segmented', inline=True)


def _group(title, children, open_=False):
    return html.Details([html.Summary(title)] + children, open=open_, className='filter-group')


def top_bar():
    return html.Div([
        _field('Год', dcc.Dropdown(id='f-year', options=YEARS, value=YEARS[-1],
                                   clearable=False, className='dd dd-year')),
        _field('Округ', dcc.Dropdown(id='f-district', options=DISTRICTS, value=None,
                                     placeholder='Все округа', className='dd')),
        _field('Школа', dcc.Dropdown(id='f-school', options=school_options(None), value=None,
                                     placeholder='Все школы', className='dd')),
        html.Div(id='active-chips', className='chips'),
        html.Div([
            html.Button('Сбросить', id='btn-reset', className='btn'),
            html.Button('Выгрузить CSV', id='btn-csv', className='btn btn-primary'),
            dcc.Download(id='download-csv'),
        ], className='bar-actions'),
    ], className='filter-bar')


def sidebar():
    return html.Aside([
        html.Div([html.Span('Дополнительные фильтры'),
                  html.Span(id='filters-badge', className='badge')], className='sidebar-title'),
        _group('Должность и предмет', [
            _field('Основная должность', _multi('f-position', POSITIONS)),
            _field('Предмет', _multi('f-subject', SUBJECTS)),
        ], open_=True),
        _group('Демография', [
            _field('Пол', _radio('f-sex', [{'label': 'Все', 'value': ALL},
                                           {'label': 'Ж', 'value': 0}, {'label': 'М', 'value': 1}])),
            _field('Возраст', _slider('f-age')),
        ], open_=True),
        _group('Опыт и квалификация', [
            _field('Педагогический стаж, лет', _slider('f-exp')),
            _field('Квалификационная категория', dcc.Dropdown(
                id='f-category', options=[{'label': v, 'value': k} for k, v in CAT_LABELS.items()],
                value=EXTRA_DEFAULTS['f-category'], multi=True, placeholder='Все')),
            _field('Учёная степень', _radio('f-degree')),
        ]),
        _group('Образование', [
            _field('Высшее педагогическое', _radio('f-edu-ped')),
            _field('Специализация = предмет', _radio('f-edu-match')),
        ]),
        _group('Профразвитие', [
            _field('ПК за последние 3 года', _radio('f-pk')),
            _field('Профпереподготовка', _radio('f-pp')),
        ]),
        _group('Нагрузка и роли', [
            _field('Классное руководство', _radio('f-class')),
        ]),
        _group('Качество данных', [
            dcc.Checklist(id='f-staff', value=EXTRA_DEFAULTS['f-staff'], className='check',
                          options=[{'label': ' Только условно полные выгрузки школ', 'value': 'complete'}]),
            html.P('Полнота оценена по соотношению учеников и педагогов. '
                   'Выбранная школа сохраняется в сравнении. Все показатели учитывают фильтры.',
                   className='hint'),
        ]),
    ], className='sidebar')
