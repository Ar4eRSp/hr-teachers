"""Фильтры: верхняя панель (год, округ, школа), боковые доп. фильтры и их применение к данным."""
import pandas as pd
from dash import html, dcc

from data import DF, YEARS, DISTRICTS, POSITIONS, SCHOOL_INFO, SUBJECTS
from metrics import CAT_LABELS, RISK_ORDER, MOVED, LEFT, risk_levels, subject_label

ROLES = {
    'city': 'Городской уровень',
    'district': 'Окружной уровень',
    'director': 'Директор школы',
    'teacher': 'Учитель',
    'university': 'Представитель вуза',
}

ALL = 'all'
YES_NO = [{'label': 'Все', 'value': ALL}, {'label': 'Да', 'value': 1}, {'label': 'Нет', 'value': 0}]

OUTCOMES = {'остался': 'Остались', MOVED: 'Перешли', LEFT: 'Ушли из системы'}
RANGES = {
    'f-age': 'age', 'f-exp': 'experience_age_pedagogic_clean',
    'f-exp-all': 'experience_age_all_clean', 'f-hours': 'pk_hours_3y',
    'f-parallels': 'n_parallels', 'f-subjects': 'n_subjects',
}

# Порядок полей общий для обработчиков Dash, подписей и сброса.
EXTRA_DEFAULTS = {
    'f-position': [],
    'f-subject': [],
    'f-sex': ALL,
    **{fid: [int(DF[col].min()), int(DF[col].max())] for fid, col in RANGES.items()},
    'f-category': [],
    'f-degree': ALL,
    'f-edu-ped': ALL,
    'f-edu-match': ALL,
    'f-pk': ALL,
    'f-pp': ALL,
    'f-class': ALL,
    'f-staff': ['complete'],
    'f-higher': ALL,
    'f-pk-year': ALL,
    'f-min-parallel': [],
    'f-max-parallel': [],
    'f-status': [],
    'f-risk': [],
    'f-search': [],
}
EXTRA_IDS = list(EXTRA_DEFAULTS)

MULTI_COLUMNS = {
    'f-position': 'main_position_cat',
    'f-subject': 'speciality',
    'f-category': 'category_qual_cat',
    'f-min-parallel': 'min_parallel',
    'f-max-parallel': 'max_parallel',
}
BINARY_COLUMNS = {
    'f-sex': 'sex',
    'f-higher': 'edu_higher',
    'f-pk-year': 'pk_this_year',
    'f-edu-ped': 'edu_pedagogical',
    'f-edu-match': 'edu_speciality_match',
    'f-pk': 'pk_recent',
    'f-pp': 'retraining',
    'f-class': 'class_manager',
}


def apply_filters(df: pd.DataFrame, values: dict, school: int | None = None) -> pd.DataFrame:
    """Все условия действуют и на город сравнения. Полнота не исключает выбранную школу."""
    selected = EXTRA_DEFAULTS.copy()
    for key, value in values.items():
        if value is not None:
            selected[key] = value
    mask = pd.Series(True, index=df.index)
    # На полном диапазоне сохраняем строки с неизвестным стажем.
    for fid, column in RANGES.items():
        if list(selected[fid]) != EXTRA_DEFAULTS[fid]:
            mask &= df[column].between(*selected[fid])
    for fid, column in MULTI_COLUMNS.items():
        if selected[fid]:
            mask &= df[column].isin(selected[fid])
    for fid, column in BINARY_COLUMNS.items():
        value = selected[fid]
        if value == 'unknown':
            mask &= df[column].isna()
        elif value != ALL:
            mask &= df[column] == int(value)
    if selected['f-degree'] != ALL:
        has_degree = df['academic_degree_cat'] != 'не_найдено'
        mask &= has_degree == int(selected['f-degree'])
    if 'complete' in selected['f-staff']:
        mask &= (df['school_staff_complete'] == 1) | (df['school_num'] == school)
    return filter_outcomes(df[mask], selected['f-status'], selected['f-risk'])


def filter_outcomes(df, statuses, levels):
    if statuses:
        df = df[df['movement_type'].isin(statuses)]
    if levels:
        df = df[risk_levels(df).isin(levels)]
    return df


def active_count(values: dict) -> int:
    return sum(1 for k, d in EXTRA_DEFAULTS.items()
               if values.get(k) is not None and values.get(k) != d)


def school_options(district: str | None, year=None) -> list[dict]:
    schools = SCHOOL_INFO
    if year is not None:
        complete = (DF.loc[DF['year'] == year, ['school_num', 'school_staff_complete']]
                    .drop_duplicates('school_num').set_index('school_num')['school_staff_complete'])
        schools = schools.assign(school_staff_complete=schools['school_num'].map(complete))
    if district:
        schools = schools[schools['district'] == district]
    options = []
    for school in schools.itertuples():
        label = f'Школа № {school.school_num}'
        if pd.isna(school.school_staff_complete):
            label += ' (нет данных)'
        elif not school.school_staff_complete:
            label += ' (неполные данные)'
        options.append({'label': label, 'value': int(school.school_num)})
    return options


def _dropdown(**props):
    return dcc.Dropdown(labels={
        'select_all': 'Выбрать все', 'deselect_all': 'Снять выбор',
        'selected_count': 'Выбрано {num_selected}', 'search': 'Поиск',
        'clear_search': 'Очистить поиск', 'clear_selection': 'Снять выбор',
        'no_options_found': 'Нет совпадений',
    }, **props)


def _multi(fid, values):
    options = [{'label': subject_label(str(value)), 'value': value} for value in values]
    return _dropdown(id=fid, options=options, value=EXTRA_DEFAULTS[fid], multi=True, placeholder='Все')


def _slider(fid):
    low, high = EXTRA_DEFAULTS[fid]
    return dcc.RangeSlider(id=fid, min=low, max=high, step=1, value=[low, high],
                           marks=None, tooltip={'placement': 'bottom', 'always_visible': False})


def _field(label, control):
    return html.Div([html.Label(label, className='field-label', htmlFor=control.id), control],
                    className='field', id=control.id + '-field')


def _radio(fid, options=YES_NO):
    return dcc.RadioItems(id=fid, options=options, value=EXTRA_DEFAULTS[fid],
                          className='segmented', inline=True)


def _group(title, children, open_=False):
    return html.Details([html.Summary(title)] + children, open=open_, className='filter-group')


def top_bar():
    return html.Div([
        _field('Год', _dropdown(id='f-year', options=YEARS, value=YEARS[-1],
                                clearable=False)),
        _field('Округ', _dropdown(id='f-district', options=DISTRICTS, value=None,
                                  placeholder='Все округа')),
        _field('Округа для сравнения', _multi('f-search', DISTRICTS)),
        _field('Школа', _dropdown(id='f-school', options=school_options(None), value=None,
                                  placeholder='Все школы')),
        _field('Фактический исход', _dropdown(
            id='f-status', multi=True, value=[], placeholder='Все исходы',
            options=[{'value': k, 'label': v} for k, v in OUTCOMES.items()])),
        _field('Риск ухода из системы', _multi('f-risk', RISK_ORDER)),
        html.Div(id='active-chips', className='chips'),
        html.Div([
            html.Button(['Доп. фильтры', html.Span(id='filters-badge', className='badge')],
                        id='toggle-filters', className='btn btn-filters', n_clicks=0,
                        **{'aria-controls': 'sidebar', 'aria-expanded': 'true'}),
            html.Button('Сбросить', id='btn-reset', className='btn'),
            html.Button('Выгрузить CSV', id='btn-csv', className='btn btn-primary'),
            dcc.Download(id='download-csv'),
        ], className='bar-actions'),
    ], className='filter-bar')


def sidebar():
    return html.Aside([
        html.Div('Дополнительные фильтры', className='sidebar-title'),
        _group('Должность и направление', [
            _field('Основная должность', _multi('f-position', POSITIONS)),
            _field('Направление деятельности', _multi('f-subject', [*SUBJECTS, 'не указано'])),
            html.P('В выборке разные должности. Точный перечень предметов недоступен.', className='hint'),
        ], open_=True),
        _group('Демография', [
            _field('Пол', _radio('f-sex', [{'label': 'Все', 'value': ALL},
                                           {'label': 'Ж', 'value': 0}, {'label': 'М', 'value': 1}])),
            _field('Возраст', _slider('f-age')),
        ], open_=True),
        _group('Опыт и квалификация', [
            _field('Педагогический стаж, лет', _slider('f-exp')),
            _field('Общий стаж, лет', _slider('f-exp-all')),
            _field('Квалификационная категория', _dropdown(
                id='f-category', options=[{'label': v, 'value': k} for k, v in CAT_LABELS.items()],
                value=EXTRA_DEFAULTS['f-category'], multi=True, placeholder='Все')),
            _field('Есть запись о степени', _radio('f-degree')),
        ]),
        _group('Образование', [
            _field('Запись о высшем образовании', _radio('f-higher')),
            _field('Высшее педагогическое по записи', _radio('f-edu-ped')),
            _field('Образование соответствует направлению', _radio(
                'f-edu-match', YES_NO + [{'label': 'Н/д', 'value': 'unknown'}])),
            html.P('Совпадение оценено приближённо. Н/д — сравнение невозможно.', className='hint'),
        ]),
        _group('Профразвитие', [
            _field('Есть запись ПК/ДПО за период', _radio('f-pk')),
            _field('Запись ПК-ПП в году среза', _radio('f-pk-year')),
            _field('Часы ПК-ПП за период', _slider('f-hours')),
            html.P(id='hours-hint', className='hint'),
            _field('Профпереподготовка', _radio('f-pp')),
        ]),
        _group('Нагрузка и роли', [
            _field('Классное руководство', _radio('f-class')),
            _field('Число предметов', _slider('f-subjects')),
            _field('Число параллелей', _slider('f-parallels')),
            _field('Младшая параллель', _multi('f-min-parallel', range(1, 12))),
            _field('Старшая параллель', _multi('f-max-parallel', range(1, 12))),
            html.P('Между границами возможны пропуски. Сведений о предпрофессиональных классах нет.',
                   className='hint'),
        ]),
        _group(html.Span(id='outcome-title'), [
            html.P(id='outcome-hint', className='hint'),
        ]),
        _group('Качество данных', [
            dcc.Checklist(id='f-staff', value=EXTRA_DEFAULTS['f-staff'], className='check',
                          options=[{'label': ' Только условно полные выгрузки школ', 'value': 'complete'}]),
            html.P('Полнота оценена по соотношению учеников и педагогов. '
                   'Выбранная школа сохраняется в сравнении. «Нет» у флага обучения означает отсутствие отметки в выгрузке.',
                   className='hint'),
        ]),
    ], className='sidebar', id='sidebar', hidden=False)


LABELS = {
    'f-position': 'Должность', 'f-subject': 'Направление', 'f-sex': 'Пол',
    'f-age': 'Возраст', 'f-exp': 'Пед. стаж', 'f-exp-all': 'Общий стаж',
    'f-category': 'Категория', 'f-degree': 'Запись о степени',
    'f-edu-ped': 'Высшее пед.', 'f-edu-match': 'Совпадение', 'f-higher': 'Высшее',
    'f-pk': 'ПК/ДПО', 'f-pp': 'Переподготовка', 'f-pk-year': 'ПК-ПП в году',
    'f-class': 'Классное руководство', 'f-hours': 'Часы ПК-ПП',
    'f-subjects': 'Число предметов', 'f-parallels': 'Число параллелей',
    'f-min-parallel': 'Младшая', 'f-max-parallel': 'Старшая',
    'f-status': 'Исход', 'f-risk': 'Риск', 'f-search': 'Сравнение',
}


def active_labels(values):
    labels = []
    for fid, value in values.items():
        if value is None or value == EXTRA_DEFAULTS[fid] or fid == 'f-staff':
            continue
        if fid in RANGES:
            label = '–'.join(map(str, value))
        elif isinstance(value, list):
            names = CAT_LABELS if fid == 'f-category' else OUTCOMES
            label = ', '.join(names.get(v, subject_label(str(v))) for v in value)
        elif fid == 'f-sex':
            label = 'М' if value else 'Ж'
        else:
            label = {0: 'нет', 1: 'да', 'unknown': 'н/д'}[value]
        labels.append(f'{LABELS[fid]} — {label}')
    labels.append('Условно полные + выбранная школа' if values.get('f-staff') else 'Все выгрузки')
    return labels
