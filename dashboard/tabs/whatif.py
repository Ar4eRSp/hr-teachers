"""Калькулятор для одного условного профиля без выбора сотрудника."""
import logging
from urllib.parse import quote

from dash import dcc, html

import charts as ch
import components as cm
import data
import metrics as mt
import scenario as sc


def _field(key):
    props = dict(id='wi-' + key, value=sc.DEFAULTS[key])
    if key in sc.LIMITS:
        low, high = sc.LIMITS[key]
        control = dcc.Input(**props, type='number', step=1, placeholder=f'{low}–{high}')
    elif key in sc.OPTIONS and key != 'sex':
        control = dcc.Dropdown(**props, options=sc.OPTIONS[key], searchable=False, clearable=False)
    else:
        choices = [{'value': v, 'label': name} for v, name in sc.OPTIONS.get(key, sc.YES_NO).items()]
        control = dcc.RadioItems(**props, options=choices, className='segmented', inline=True)
    return html.Div([html.Label(sc.LABELS[key], htmlFor=props['id']), control], className='wi-field')


def _group(title, *keys, hint=None):
    return html.Section([
        html.Div(title, className='card-title'),
        *[_field(key) for key in keys],
        html.Div(hint, className='hint') if hint else None,
    ], className='card wi-group')


def unavailable(year):
    if data.MODEL_STATUS or data.PREDICTOR is None:
        return data.MODEL_STATUS or 'Модель недоступна. Расчёт невозможен.'
    forecast_year = data.PREDICTOR.meta['forecast_year']
    if year != forecast_year:
        return f'Для расчёта условного профиля выберите {forecast_year} год в верхней панели.'


def render(year):
    if message := unavailable(year):
        return [cm.note(message)]
    form = html.Div([
        _group('Общая информация', 'district', 'main_position_cat', 'sex'),
        _group('Возраст и стаж', 'age', sc.PED, sc.OTHER,
               hint='Если стаж неизвестен, очистите оба поля стажа.'),
        _group('Образование и квалификация', 'category_qual_cat', 'edu_higher', 'edu_pedagogical'),
        _group('Преподавательская нагрузка', 'n_subjects', 'n_parallels', 'min_parallel', 'max_parallel',
               hint='Между параллелями возможны пропуски.'),
        _group('Профессиональное развитие', 'pk_recent', 'pk_this_year', 'retraining',
               hint=f'Период обучения {year - 2}–{year}. Год среза — {year}.'),
        _group('Дополнительные параметры', 'academic_degree_cat', 'class_manager',
               hint='Отсутствие записи об образовании или обучении не исключает его прохождения.'),
    ], className='wi-form')
    return [html.Div([
        html.Div([
            html.Div([
                html.Strong(f'Калькулятор риска ухода · {year} → {year + 1}'),
                html.Div('Условный профиль. Оценка обновляется при изменении параметров.',
                         className='hint'),
            ]),
            html.Div([
                html.Button('Сбросить параметры', id='wi-reset', className='btn', n_clicks=0),
                html.Div(id='wi-save'),
            ], className='bar-actions'),
        ], className='wi-bar'),
        html.Div([
            form,
            html.Div([
                html.Div(id='wi-result', **{'aria-live': 'polite'}),
                cm.explanation('Ограничения прогноза', cm.caption(
                    'Учебный расчёт на условном профиле. Модель не оценивает эффективность кадровых мер. '
                    'Прогноз не устанавливает причинно-следственных связей и не предназначен '
                    'для решений о конкретном сотруднике.')),
            ], className='wi-output'),
        ], className='wi-body'),
    ], className='whatif')]


def _estimate(row):
    leave = 100 * row.prob_leave
    level = row.risk_level
    return html.Div([
        html.Div([
            html.Div('Вероятность ухода', className='card-title'),
            html.Span(level + ' риск', className='wi-level',
                      style={'background': ch.RISK_COLORS[level],
                             'color': 'white' if level == 'Высокий' else ch.INK}),
        ], className='wi-line'),
        html.Div([
            html.Div([html.Div('Уход из системы'), html.Strong(cm.fmt(leave, 2, '%'))]),
            html.Div([html.Div('Присутствие в системе'),
                      html.Strong(cm.fmt(100 * row.prob_remain, 2, '%'))]),
        ], className='wi-line wi-probabilities'),
        html.Div(html.Div(style={'width': f'{leave}%'}), className='wi-strip'),
        html.Div('Уход означает отсутствие в следующем годовом срезе. '
                 'Присутствие включает переход в другую школу.', className='hint'),
        html.Div(f'Средний риск начинается с {mt.RISK_MID:.0%}, высокий — с {mt.RISK_HIGH:.0%}.',
                 className='hint'),
    ], className='card wi-estimate')


def _explanation(values):
    if values is None:
        return cm.note('Объяснение SHAP недоступно. Показаны только модельные вероятности.')
    contributions = values.iloc[0].rename_axis('factor').reset_index(name='contribution')
    graph = cm.graph(ch.fig_shap_explanation(contributions, profile=True), height=246, gid='wi-shap')
    graph.children.append(html.Div(
        'Плюс повышает оценку ухода относительно базы модели, минус понижает. '
        'SHAP объясняет ответ модели. Вклады не измеряются в процентных пунктах.', className='hint'))
    return graph


def result(year, settings):
    if message := unavailable(year):
        return cm.note(message), None
    try:
        frame, values = sc.predict(data.PREDICTOR, settings)
    except sc.InvalidProfile as error:
        return cm.note(str(error)), None
    except Exception:
        logging.getLogger(__name__).exception('Ошибка расчёта условного профиля')
        return cm.note('Не удалось рассчитать прогноз. Попробуйте сбросить параметры.'), None

    table = frame.assign(forecast_year=year, profile='Условный профиль')
    csv = '\ufeff' + table.to_csv(index=False, sep=';')
    download = html.A('Скачать прогноз · CSV', className='btn btn-primary',
                      href='data:text/csv;charset=utf-8,' + quote(csv), download=f'whatif_{year}.csv')
    return [_estimate(frame.iloc[0]), _explanation(values)], download
