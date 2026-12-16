"""Графики Plotly для текущей выборки и групп сравнения."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import metrics as mt
from metrics import CAT_LABELS, MIN_GROUP, MOVE_ORDER, RISK_ORDER, add_risk, subject_label, with_movement
from tabs import Selection

FONT       = '"Segoe UI", Arial, sans-serif'
CARD_BG    = '#ffffff'
INK        = '#20242b'
MUTED      = '#596372'

BLUE_DARK  = '#1b2b45'
BLUE_MAIN  = '#2e5da9'
BLUE_LIGHT = '#809fce'
BLUE_PALE  = '#dce5f1'
ORANGE     = '#c76016'
ORANGE_LT  = '#efb37f'

AGE_ORDER  = ['до 25', '25–34', '35–44', '45–54', '55–64', '65+']

CAT_COLORS = [BLUE_DARK, BLUE_MAIN, BLUE_LIGHT, BLUE_PALE]

MOVE_LABELS = {mt.MOVED: 'Перешли в другую школу', mt.LEFT: 'Ушли из системы'}
MOVE_COLORS = [BLUE_MAIN, ORANGE]

RISK_COLORS = {'Высокий': '#b34b0c', 'Средний': ORANGE_LT, 'Низкий': BLUE_PALE}
TABLE_COLS = ['Группа', 'Педагогов', 'P(останутся в системе)', 'P(уйдут из системы)']


def _as_selection(df, year, school_num=None, district=None) -> Selection:
    """Вкладки передают готовый срез. Отдельный график можно построить по витрине и году."""
    if isinstance(df, Selection):
        return df
    if year is None:
        raise ValueError('Укажите год для графика по витрине')
    return Selection(df, year, district, school_num)


def _empty_fig(title: str, msg: str = 'Нет данных для выбранных фильтров') -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, xref='paper', yref='paper',
                       x=0.5, y=0.5, font=dict(size=14, color=MUTED))
    fig = _style(fig, title)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _style(fig: go.Figure, title: str, subtitle: str | None = None,
           legend: bool = False, horizontal: bool = False) -> go.Figure:
    """Приводит фигуру к единому карточному виду."""
    top = 80 if legend or subtitle else 56
    if legend and subtitle:
        top = 96
    heading = f'<b>{title}</b>'
    if subtitle:
        heading += f'<br><span style="font-size:12px;color:{MUTED}">{subtitle}</span>'

    fig.update_layout(
        template='plotly_white', paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
        font=dict(family=FONT, color=INK, size=13),
        separators=', ', hoverlabel=dict(font=dict(family=FONT, size=13)),
        title=dict(text=heading,
                   x=0, xanchor='left', y=1, yref='container', yanchor='top',
                   pad=dict(t=6), font=dict(family=FONT, size=15, color=INK)),
        margin=dict(l=4, r=12, t=top, b=4),
        bargap=0.36, bargroupgap=0.04,
        showlegend=legend,
        # легенда - в верхнем поле под заголовком, не поверх столбцов
        legend=dict(orientation='h', x=0, xref='container', y=1, yanchor='bottom',
                    bgcolor='rgba(0,0,0,0)', font=dict(size=11)),
        # дашборд рисует заголовок в HTML-шапке карточки (components.graph)
        meta=dict(title=title, subtitle=subtitle, legend=legend),
    )

    axis = dict(showgrid=False, zeroline=False, showline=False, ticks='', automargin=True,
                ticklabelstandoff=7, tickfont=dict(size=12, color=INK))
    hidden = dict(visible=False, showgrid=False, zeroline=False)
    if horizontal:
        fig.update_yaxes(autorange='reversed', **axis)
        fig.update_xaxes(**hidden)
    else:
        fig.update_xaxes(**axis)
        fig.update_yaxes(**hidden)
    return fig


def _right_labels(fig, labels, texts):
    """Подписи вне полос остаются читаемыми при узком сегменте или близкой метке."""
    for label, text in zip(labels, texts):
        fig.add_annotation(xref='paper', x=1, xanchor='left', xshift=8, y=label,
                           text=text, showarrow=False, font=dict(size=12, color=INK))


def _stacked_bars(labels, series, title, subtitle, *, right_values, city_share=None):
    """Горизонтальные столбцы из нескольких долей в процентах."""
    fig = go.Figure()
    for name, values, color in series:
        fig.add_trace(go.Bar(
            name=name, y=labels, x=values.round(1), orientation='h',
            marker=dict(color=color, cornerradius=2),
            hovertemplate='%{y}<br>' + name + ': %{value:.1f}%<extra></extra>'))
    _right_labels(fig, labels, [f'<b>{v:.1f}%</b>'.replace('.', ',') for v in right_values])
    fig.update_layout(barmode='stack', hovermode='y')
    _short_labels(fig, labels)
    if city_share is not None:
        fig.add_vline(x=city_share, line_width=1.5, line_color=INK)
        subtitle += f' {city_share:.1f}%'.replace('.', ',')
    fig = _style(fig, title, subtitle, legend=True, horizontal=True)
    fig.update_layout(margin=dict(r=62), bargap=max(0.45, 1 - 0.15 * len(labels)))
    return fig


def _short_labels(fig, labels):
    """Ограничиваем только подписи оси, сохраняя полные названия в подсказках."""
    ticks = []
    for label in labels:
        name, sep, n = label.partition(' · N=')
        ticks.append((name[:23] + '…' if len(name) > 25 else name) + sep + n)
    fig.update_yaxes(tickvals=labels, ticktext=ticks)


def _outflow_stack(df, year, district, top_n, title, subtitle, by='school_num'):
    city = with_movement(df)
    city = city[city['year'] == year]
    part = city[city['district'] == district] if district else city
    if part.empty:
        return _empty_fig(title)
    counts = mt.mobility_counts(part, by)
    if counts.empty:
        return _empty_fig(title, f'Исходы за {year} год ещё неизвестны')
    shares = mt.mobility_shares(counts[counts['n'] >= MIN_GROUP])
    if shares.empty:
        return _empty_fig(title, f'Нет групп от {MIN_GROUP} педагогов')
    outflow = shares.sum(axis=1).sort_values(ascending=False)
    if top_n is not None:
        outflow = outflow.head(top_n)
    shares = shares.loc[outflow.index]
    if by == 'district':
        totals = mt.mobility_kpis(city)
        labels = [*shares.index, '<b>Москва</b>']
        shares.loc['Москва'] = [totals['moved'], totals['left']]
        outflow.loc['Москва'] = totals['moved'] + totals['left']
        city_share = None
    else:
        labels = [f'Школа № {school} · N={counts.at[school, "n"]}' for school in shares.index]
        city_share = mt.pct(city['movement_type'].dropna().isin(MOVE_ORDER))

    series = [(MOVE_LABELS[mt.MOVED], shares['moved'], BLUE_MAIN),
              (MOVE_LABELS[mt.LEFT], shares['left'], ORANGE)]
    return _stacked_bars(labels, series, title, subtitle, right_values=outflow, city_share=city_share)


def fig_mobility_actual(df, year: int = 2024, district: str | None = None,
                        top_n: int = 10) -> go.Figure:
    return _outflow_stack(df, year, district, top_n,
                          f'Фактическая мобильность за {year}',
                          'Доля педагогов, перешедших или ушедших из системы')


def fig_schools_outflow(df, year: int, district: str | None, top_n: int = 10) -> go.Figure:
    where = 'округа' if district else 'Москвы'
    return _outflow_stack(df, year, district, top_n,
                          f'Школы {where} с наибольшим оттоком',
                          f'{district or "Москва"} · перешли + ушли за {year}, % · '
                          f'школы от {MIN_GROUP} педагогов · метка — среднее по Москве')


def fig_mobility_by_district(df, year: int) -> go.Figure:
    return _outflow_stack(df, year, None, None,
                          f'Фактическая мобильность за {year} год',
                          'Отток по округам · перешли + ушли, %', by='district')


def _distribution(values, order):
    return values.value_counts(normalize=True).reindex(order, fill_value=0) * 100


def fig_age_moscow(df, year=None, district=None, school_num=None) -> go.Figure:
    sel = _as_selection(df, year, school_num, district)
    if sel.unit.empty:
        return _empty_fig('Возрастная структура')
    vc = _distribution(sel.unit['age_group'], AGE_ORDER)
    where = sel.unit_name
    fig = go.Figure(go.Bar(x=AGE_ORDER, y=vc.round(1), marker=dict(color=BLUE_MAIN, cornerradius=3),
                           text=[f'{v:.1f}%'.replace('.', ',') for v in vc], textposition='outside',
                           cliponaxis=False, outsidetextfont=dict(color=INK),
                           hovertemplate='%{x}: %{y:.1f}%<extra>' + where + '</extra>'))
    mean_age = f'{sel.unit_staff["age_mean"]:.1f}'.replace('.', ',')
    return _style(fig, 'Возрастная структура',
                  f'{where} · доля педагогов, % · средний возраст {mean_age}'
                  f' · медиана {sel.unit_staff["age_median"]:.0f}')


def fig_teachers_by_subject(df, year=None, school_num=None, top_n=15, district=None) -> go.Figure:
    part = _as_selection(df, year, school_num, district).unit
    part = part[part['speciality'] != 'не указано']
    cnt = part['speciality'].value_counts()
    cnt = cnt[cnt >= MIN_GROUP].head(top_n)
    if cnt.empty:
        return _empty_fig('Сотрудники по направлениям', 'Нет известных направлений с группами от 5 человек')
    fig = go.Figure(go.Bar(y=[subject_label(s) for s in cnt.index], x=cnt.values, orientation='h',
                           marker=dict(color=BLUE_LIGHT, cornerradius=3),
                           text=[f'{v:,}'.replace(',', ' ') for v in cnt.values],
                           textposition='outside', cliponaxis=False,
                           outsidetextfont=dict(color=INK),
                           hovertemplate='%{y}: %{x} педагогов<extra></extra>'))
    _short_labels(fig, fig.data[0].y)
    fig = _style(fig, 'Сотрудники по направлениям', f'Число уникальных педагогов, топ-{top_n}',
                 horizontal=True)
    fig.update_layout(margin=dict(r=44))
    return fig


def fig_gaps_vs_moscow(df, year=None, school_num=None, district=None) -> go.Figure:
    sel = _as_selection(df, year, school_num, district)
    title = 'Отклонения от среднего по городу'
    if not sel.comparison_label:
        return _empty_fig(title, 'Выберите округ или школу')
    if sel.unit.empty:
        return _empty_fig(title)
    unit, city = sel.unit_staff, sel.city_staff
    gaps = {
        ('ПК за последние 3 года' if sel.year == 2024 else 'ПК/ДПО в окне'): unit['pk_recent'] - city['pk_recent'],
        'Высшая категория': unit['cat_high'] - city['cat_high'],
        'Доля педагогов 55+': mt.pct(sel.unit['age'] >= 55) - mt.pct(sel.city['age'] >= 55),
        'Учёная степень': unit['degree'] - city['degree'],
    }
    labels = sorted(gaps, key=lambda name: abs(gaps[name]), reverse=True)
    devs = [gaps[name] for name in labels]
    texts = [f'{v:+.1f}'.replace('-', '−').replace('.', ',') + ' п.п.' for v in devs]
    # длина полосы - модуль отклонения, знак - в подписи (как в макете)
    fig = go.Figure(go.Bar(y=labels, x=[round(abs(v), 1) for v in devs], orientation='h',
                           marker=dict(color=ORANGE, cornerradius=2),
                           text=texts, textposition='outside', cliponaxis=False,
                           outsidetextfont=dict(color=INK),
                           hovertemplate='%{y}: %{text}<extra></extra>'))
    fig = _style(fig, title, 'Разность, п.п. · знак не означает оценку качества',
                 horizontal=True)
    fig.update_layout(margin=dict(r=70))
    return fig


EXP_BINS = [-1, 3, 10, 20, 30, np.inf]
EXP_ORDER = ['до 3 лет', '4–10', '11–20', '21–30', '31+']


def _compare_distributions(sel, title, subtitle, column, order, bins=None):
    if sel.unit.empty:
        return _empty_fig(title)
    groups = [(sel.comparison_label or 'Москва', sel.unit, BLUE_MAIN)]
    if sel.comparison_label:
        groups.append(('Москва', sel.city, BLUE_PALE))
    fig = go.Figure()
    for name, part, color in groups:
        values = part[column]
        if bins is not None:
            values = pd.cut(values, bins, labels=order)
        if not values.notna().any():
            return _empty_fig(title, 'Нет достоверных значений для этой группы')
        shares = _distribution(values, order)
        fig.add_trace(go.Bar(name=name, x=order, y=shares.round(1),
                             marker=dict(color=color, cornerradius=3),
                             hovertemplate=name + ' · %{x}: %{value:.1f}%<extra></extra>'))
    fig.update_layout(barmode='group')
    return _style(fig, title, subtitle, legend=True)


def fig_age_school_vs_moscow(df, year=None, school_num=None, district=None) -> go.Figure:
    sel = _as_selection(df, year, school_num, district)
    return _compare_distributions(sel, 'Возрастная структура', 'Доля педагогов, %',
                                  'age_group', AGE_ORDER)


def fig_experience_vs_moscow(df, year=None, school_num=None, district=None) -> go.Figure:
    sel = _as_selection(df, year, school_num, district)
    return _compare_distributions(sel, 'Педагогический стаж', 'Доля педагогов с известным стажем, %',
                                  'experience_age_pedagogic_clean', EXP_ORDER, EXP_BINS)


def fig_qualification_categories(df, year=None, school_num=None, district=None) -> go.Figure:
    sel = _as_selection(df, year, school_num, district)
    if sel.unit.empty:
        return _empty_fig('Квалификационные категории')
    rows = []
    if sel.school is not None:
        rows.append(('Школа', sel.unit))
    if sel.comparison_district:
        rows.append((sel.comparison_district, sel.district_rows))
    rows.append(('Москва', sel.city))
    fig = go.Figure()
    for (category, label), col in zip(CAT_LABELS.items(), CAT_COLORS):
        vals = [mt.pct(sub['category_qual_cat'] == category) for _, sub in rows]
        fig.add_trace(go.Bar(
            name=label, y=[n for n, _ in rows], x=[round(v, 1) for v in vals],
            orientation='h', marker=dict(color=col, cornerradius=2),
            text=[f'{v:.0f}' for v in vals], textposition='inside', textangle=0,
            insidetextfont=dict(color=INK if col == BLUE_PALE else 'white'),
            hovertemplate='%{y} · ' + label + ': %{value:.1f}%<extra></extra>'))
    fig.update_layout(barmode='stack', uniformtext=dict(minsize=12, mode='hide'))
    return _style(fig, 'Квалификационные категории', 'Структура, % от педагогов',
                  legend=True, horizontal=True)


EDU_METRICS = [
    ('Высшее педагогическое', 'edu_pedagogical', 'pct'),
    ('Совпадение профиля', 'edu_speciality_match', 'pct'),
    ('Переподготовка (ПП)', 'retraining', 'pct'),
    ('Часы ПК-ПП, ср.', 'pk_hours_3y', 'mean'),
    ('Высшее образование', 'edu_higher', 'pct'),
]


def _education_value(values, how):
    if values.count() < MIN_GROUP:
        return np.nan
    return mt.pct(values) if how == 'pct' else values.mean()


def fig_education_profdev(df, year=None, school_num=None, district=None) -> go.Figure:
    sel = _as_selection(df, year, school_num, district)
    label = sel.comparison_label or 'Москва'
    title = 'Образование и профразвитие'
    if sel.unit.empty:
        return _empty_fig(title)
    labels, values, city_values, texts = [], [], [], []
    for name, column, how in EDU_METRICS:
        if column not in sel.city:
            continue
        value = _education_value(sel.unit[column], how)
        city = _education_value(sel.city[column], how) if sel.comparison_label else value
        labels.append(name if pd.notna(value) else f'{name} (н/д)')
        values.append(round(value, 1) if pd.notna(value) else None)
        city_values.append(round(city, 1) if pd.notna(city) else None)
        text = f'{value:.0f}' if pd.notna(value) else 'н/д'
        if sel.comparison_label and pd.notna(city):
            text += f'  ·  Москва {city:.0f}'
        texts.append(text)
    if not any(value is not None for value in values):
        return _empty_fig(title)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labels, x=values, orientation='h', name=label,
                         marker=dict(color=BLUE_LIGHT, cornerradius=3),
                         text=texts, textposition='none',
                         hovertemplate='%{y}: %{text}<extra></extra>'))
    if label != 'Москва':
        fig.add_trace(go.Scatter(y=labels, x=city_values, mode='markers',
                                 name='Москва',
                                 marker=dict(symbol='line-ns', size=18, color=INK,
                                             line=dict(width=2.5, color=INK)),
                                 hovertemplate='%{y}: %{x:.0f}<extra>Москва</extra>'))
    _right_labels(fig, labels, texts)
    subtitle = ('Москва · доли в %, обучение в часах' if label == 'Москва'
                else f'{label} и Москва (метка) · доли в %, обучение в часах')
    fig = _style(fig, title, subtitle, horizontal=True)
    fig.update_layout(margin=dict(r=112 if label != 'Москва' else 40))
    return fig


def _dynamics_shares(part):
    counts = mt.mobility_counts(part, 'year')
    shares = mt.mobility_shares(counts[counts['n'] >= MIN_GROUP])
    shares.columns = MOVE_ORDER
    return shares


def fig_dynamics_years(df, district: str | None = None,
                       school_num: int | None = None) -> go.Figure:
    city = with_movement(df)
    if school_num is not None:
        part = city[city['school_num'] == school_num]
        unit = f'Школа № {school_num}'
    elif district:
        part, unit = city[city['district'] == district], district
    else:
        part, unit = city, None
    shares = _dynamics_shares(part)
    if shares.empty:
        return _empty_fig('Динамика по годам')
    series = [(unit or 'Москва', shares, MOVE_COLORS)]
    if unit:
        series.append(('Москва', _dynamics_shares(city), [BLUE_LIGHT, ORANGE_LT]))

    fig = go.Figure()
    for name, share, colors in series:
        years = share.index.astype(str).tolist()
        for m, col in zip(MOVE_ORDER, colors):
            fig.add_trace(go.Bar(name=MOVE_LABELS[m], x=years, y=share[m].round(1), offsetgroup=name,
                                 legendgroup=m, showlegend=name == series[0][0],
                                 marker=dict(color=col, cornerradius=3),
                                 texttemplate='%{value:.1f}%', textposition='inside', textangle=0,
                                 insidetextfont=dict(color=INK if col in (BLUE_LIGHT, ORANGE_LT) else 'white'),
                                 outsidetextfont=dict(color=INK),
                                 hovertemplate=name + ' · ' + MOVE_LABELS[m] +
                                               ': %{value:.1f}%<extra></extra>'))
    fig.update_layout(barmode='stack', uniformtext=dict(minsize=12, mode='hide'))
    fig.update_xaxes(type='category')
    subtitle = f'{unit} и Москва (светлее), %' if unit else 'Доля педагогов, % · Москва'
    return _style(fig, 'Динамика по годам', subtitle, legend=True)


HEAT_BINS   = [10, 15, 20]
HEAT_LABELS = ['< 10%', '10–15%', '15–20%', '20%+']
HEAT_COLORS = ['#eef2f7', '#a9bfdf', ORANGE_LT, RISK_COLORS['Высокий']]


def fig_mobility_heatmap(df, year=None, school_num=None, district=None, top_n=8,
                         min_n=MIN_GROUP) -> go.Figure:
    title = 'Отток по направлениям и возрастным группам'
    if not isinstance(df, Selection):
        df = with_movement(df)
    sel = _as_selection(df, year, school_num, district)
    year = sel.year
    if sel.unit.empty:
        return _empty_fig(title)
    known = sel.unit.dropna(subset=['movement_type'])
    if known.empty:
        return _empty_fig(title, f'Исходы за {year} год ещё неизвестны')
    known = known[known['speciality'] != 'не указано']
    if known.empty:
        return _empty_fig(title, 'Направление не указано. Точных предметов нет.')
    subjects = known['speciality'].value_counts().head(top_n).index
    rows = known[known['speciality'].isin(subjects)]
    outflow = rows['movement_type'].isin(MOVE_ORDER)
    groups = outflow.groupby([rows['speciality'], rows['age_group']], observed=False).agg(['mean', 'size'])
    share = (groups['mean'] * 100).unstack().reindex(index=subjects, columns=AGE_ORDER)
    counts = groups['size'].unstack().reindex_like(share)
    visible = counts >= min_n
    share = share.where(visible)

    # В каждой ячейке цвет задаётся интервалом, а текст — фактической долей.
    z = np.digitize(share, HEAT_BINS).astype(float)
    z[share.isna()] = np.nan
    text = np.where(share.isna(), 'н/д', share.round(0).astype('Int64').astype(str) + '%')
    k = len(HEAT_COLORS)
    scale = []
    for i, color in enumerate(HEAT_COLORS):
        scale.extend([[i / k, color], [(i + 1) / k, color]])
    fig = go.Figure(go.Heatmap(
        z=z, x=AGE_ORDER, y=[subject_label(s) for s in subjects], text=text, texttemplate='%{text}',
        customdata=counts.where(visible).values, zmin=-0.5, zmax=k - 0.5, colorscale=scale, xgap=3, ygap=3,
        showscale=False, hoverongaps=False,
        hovertemplate='%{y} · %{x}: %{text}<br>педагогов: %{customdata}<extra></extra>'))
    for lbl, col in zip(HEAT_LABELS, HEAT_COLORS):   # легенда цветов
        fig.add_trace(go.Bar(x=[None], y=[None], name=lbl, marker=dict(color=col)))
    fig = _style(fig, title, f'Доля перешедших и ушедших за {year}, % · '
                             f'ячейки меньше {min_n} человек скрыты',
                 legend=True, horizontal=True)
    fig.update_xaxes(visible=True, side='top', showgrid=False, zeroline=False, ticks='')
    _short_labels(fig, fig.data[0].y)
    return fig


NO_FORECAST = 'Нет прогноза для выбранного года и группы'
NO_GROUPS = f'Нет групп от {MIN_GROUP} педагогов'


def fig_risk_by_school(df, year=None, district=None, top_n=10) -> go.Figure:
    sel = _as_selection(df, year, district=district)
    title = 'Риск по школам · ' + (sel.comparison_district or 'Москва')
    if sel.district_rows.empty:
        return _empty_fig(title)
    return fig_risk_distribution(sel.district_rows, 'school_num', title, top_n)


def fig_risk_distribution(part, by, title, top_n=10):
    rows = part[part[by] != 'не указано'] if by == 'speciality' else part
    shares = mt.risk_shares(rows, by).head(top_n)
    if shares.empty:
        message = NO_GROUPS if mt.probabilities(part).notna().any() else NO_FORECAST
        return _empty_fig(title, message)
    prefix = 'Школа № ' if by == 'school_num' else ''
    labels = [f'{prefix}{subject_label(str(key))} · N={n}' for key, n in shares['n'].items()]
    series = [(name, shares[name], RISK_COLORS[name]) for name in RISK_ORDER]
    return _stacked_bars(labels, series, title,
                         f'Справа — доля высокого риска · до {top_n} групп от {MIN_GROUP} человек с прогнозом',
                         right_values=shares['Высокий'])


def fig_forecast_by_subject(df, year=None, school_num=None, top_n=12) -> go.Figure:
    title = 'Прогноз ухода по направлениям'
    sel = _as_selection(df, year, school_num)
    groups = sel.subject_risk.head(top_n)
    if groups.empty:
        if sel.unit.empty:
            return _empty_fig(title)
        return _empty_fig(title, NO_GROUPS if mt.probabilities(sel.unit).notna().any() else NO_FORECAST)
    labels = [f'{subject_label(row.Index)} · N={row.n}' for row in groups.itertuples()]
    leave = groups['leave'] * 100
    series = [('Останутся в системе', 100 - leave, BLUE_MAIN),
              ('Уйдут из системы', leave, ORANGE)]
    return _stacked_bars(labels, series, title,
                         f'Справа — средний риск ухода · до {top_n} направлений от {MIN_GROUP} человек с прогнозом',
                         right_values=leave)


FEATURE_LABELS = {
    'age': 'Возраст',
    'experience_age_pedagogic_clean': 'Педагогический стаж',
    'experience_age_other_clean': 'Прочий стаж',
    'n_subjects': 'Число предметов',
    'n_parallels': 'Число параллелей',
    'min_parallel': 'Младшая параллель',
    'max_parallel': 'Старшая параллель',
    'sex': 'Пол',
    'class_manager': 'Классное руководство',
    'edu_higher': 'Высшее образование',
    'edu_pedagogical': 'Высшее пед. образование',
    'pk_recent': 'ПК/ДПО за три года',
    'pk_this_year': 'Запись об обучении за год',
    'retraining': 'Профпереподготовка',
    'main_position_cat': 'Группа должностей',
    'academic_degree_cat': 'Учёная степень',
    'category_qual_cat': 'Квалификационная категория',
    'district': 'Округ',
}


def fig_shap_importance(shap_df: pd.DataFrame | None, top_n=8, scope='') -> go.Figure:
    title = 'Какие признаки важны для модели'
    if shap_df is None or shap_df.empty:
        return _empty_fig(title, 'Глобальная важность SHAP недоступна')
    top = shap_df.nlargest(top_n, 'mean_abs_shap')
    fig = go.Figure(go.Bar(y=top['feature'].replace(FEATURE_LABELS), x=top['mean_abs_shap'], orientation='h',
                           marker=dict(color=BLUE_MAIN, cornerradius=3),
                           text=[f'{v:.3f}'.replace('.', ',') for v in top['mean_abs_shap']],
                           textposition='outside', cliponaxis=False, outsidetextfont=dict(color=INK),
                           hovertemplate='%{y}<br>Среднее |SHAP| · %{text}'
                                         '<br>Длина показывает силу вклада без знака<extra></extra>'))
    fig.update_xaxes(range=[0, top['mean_abs_shap'].max() * 1.25])
    return _style(fig, title, f'{scope}Первые {len(top)} по среднему |SHAP|', horizontal=True)


def agg_risk_groups(df, year=None, school_num=None, top_n=8) -> pd.DataFrame:
    groups = _as_selection(df, year, school_num).subject_risk.head(top_n)
    rows = [[subject_label(row.Index), row.n, f'{1 - row.leave:.0%}', f'{row.leave:.0%}']
            for row in groups.itertuples()]
    return pd.DataFrame(rows, columns=TABLE_COLS)


def fig_risk_groups_table(groups_df: pd.DataFrame, empty_message=NO_FORECAST) -> go.Figure:
    if groups_df is None or groups_df.empty:
        return _empty_fig('Группы педагогов с наибольшим риском', empty_message)
    align = ['left', 'right', 'right', 'right']
    fig = go.Figure(go.Table(
        header=dict(values=list(groups_df.columns), fill=dict(color=BLUE_DARK),
                    font=dict(color='white', family=FONT, size=12),
                    align=align, height=30),
        cells=dict(values=[groups_df[c].tolist() for c in groups_df.columns],
                   align=align, fill=dict(color=CARD_BG),
                   font=dict(family=FONT, size=12, color=INK), height=28)))
    return _style(fig, 'Группы педагогов с наибольшим риском',
                  'Группы по направлениям · средние оценки')


def fig_shap_explanation(contrib_df: pd.DataFrame | None, scope='', *, profile=False) -> go.Figure:
    title = 'Что повлияло на оценку модели' if profile else 'Как признаки меняют оценку риска ухода в группе'
    if contrib_df is None or contrib_df.empty:
        return _empty_fig(title, 'Объяснение SHAP недоступно' if profile else 'Объяснение SHAP для группы недоступно')
    positive = contrib_df[contrib_df['contribution'] > 0].nlargest(4, 'contribution')
    negative = contrib_df[contrib_df['contribution'] < 0].nsmallest(4, 'contribution')
    top = pd.concat([positive, negative])
    if top.empty:
        return _empty_fig(title, 'Все вклады равны нулю' if profile else 'Средние вклады всех признаков равны нулю')
    colors, labels, hints = [], [], []
    for value in top['contribution']:
        colors.append(ORANGE if value > 0 else BLUE_MAIN)
        hints.append('Повышает оценку риска' if value > 0 else 'Снижает оценку риска')
        # Малый ненулевой вклад не должен выглядеть как ноль после округления.
        label = f'{value:+.3f}' if abs(value) >= 0.001 else f'{value:+.2g}'
        labels.append(label.replace('.', ','))
    subtitle = ('SHAP · вклад в логарифм шансов ухода' if profile
                else f'{scope}Среднее SHAP со знаком · до 4 в каждую сторону')
    measure = 'SHAP' if profile else 'Среднее SHAP'
    fig = go.Figure(go.Bar(
        y=top['factor'].replace(FEATURE_LABELS), x=top['contribution'], orientation='h',
        marker=dict(color=colors, cornerradius=3),
        text=labels, textposition='outside',
        cliponaxis=False, outsidetextfont=dict(color=INK),
        customdata=hints,
        hovertemplate='%{y}<br>' + measure + ' · %{text}<br>%{customdata}<extra></extra>'))
    limit = top['contribution'].abs().max() * 1.65
    fig.update_xaxes(range=[-limit, limit])
    fig.add_vline(x=0, line_width=1, line_color=INK)
    return _style(fig, title, subtitle, horizontal=True)


def fig_district_load(part):
    title = 'Среднее число учеников на сотрудника по округам'
    schools = mt.load_by_school(part)
    groups = schools.groupby('district')['students_per_teacher'].agg(['mean', 'size'])
    if groups.empty:
        return _empty_fig(title, 'Нет школ с известной нагрузкой и группой от 5 человек')
    groups = groups.sort_values('mean', ascending=False)
    labels = [f'{r.Index} · школ {r.size}' for r in groups.itertuples()]
    fig = go.Figure(go.Bar(y=labels, x=groups['mean'].round(1), orientation='h',
                           marker_color=BLUE_LIGHT, texttemplate='%{x:.1f}', textposition='outside',
                           cliponaxis=False))
    fig = _style(fig, title, 'Школы с известным отношением и группой от 5 человек', horizontal=True)
    fig.update_layout(margin=dict(r=38))
    return fig
