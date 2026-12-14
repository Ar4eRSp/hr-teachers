"""Переиспользуемые элементы разметки: карточки, KPI, плитки округов, таблица."""
import pandas as pd
from dash import html, dcc, dash_table

import charts as ch
import metrics as mt

TILE_COLORS = ['#dfe8f2', '#a9c1df', '#f0b98d', '#b5490f']
TILE_TEXT = [ch.INK, ch.INK, ch.INK, 'white']
TILE_LEGEND = ['ниже на 1,5+ п.п.', 'немного ниже', 'выше среднего', 'выше на 2,5+ п.п.']


def fmt(v, digits=1, suffix='') -> str:
    if pd.isna(v):
        return '—'
    s = f'{v:,.{digits}f}'.replace(',', ' ').replace('.', ',')
    return s + suffix


def _legend(fig):
    """Легенда в HTML: Plotly переносит длинные русские подписи по одной в строку."""
    items, seen = [], set()
    for t in fig.data:
        color = getattr(getattr(t, 'marker', None), 'color', None)
        if not t.name or t.showlegend is False or not isinstance(color, str) or t.name in seen:
            continue
        seen.add(t.name)
        items.append(html.Span([html.Span(className='swatch', style={'background': color}),
                                t.name], className='legend-item'))
    return html.Div(items, className='legend') if items else None


def grid(*cells):
    """Строка сетки. Каждая пара задаёт ширину в колонках из 12 и содержимое."""
    return html.Div([html.Div(child, className=f'span-{width}') for width, child in cells],
                    className='grid')


def graph(fig, height=360, gid=None):
    """Высота карточки включает HTML-заголовок, подзаголовок и легенду."""
    meta = fig.layout.meta or {}
    header = []
    if meta.get('title'):
        header.append(html.Div(meta['title'], className='card-title'))
        height -= 24
        fig.update_layout(title=None, showlegend=False, margin=dict(t=8))
    if meta.get('subtitle'):
        header.append(html.Div(meta['subtitle'], className='card-sub'))
        height -= 20
    legend = _legend(fig) if meta.get('legend') else None
    if legend:
        header.append(legend)
        height -= 24
    props = {'id': gid} if gid else {}
    plot = dcc.Graph(figure=fig, config={'displayModeBar': False},
                     responsive=True, style={'height': f'{height}px'}, **props)
    return html.Div([*header, plot], className='card')


def kpi(title, value, sub=None, accent=None, compare=None):
    """KPI-карточка. compare - список пар (подпись, значение) справа."""
    body = [html.Div(title, className='kpi-title'),
            html.Div(value, className='kpi-value' + (f' kpi-{accent}' if accent else ''))]
    if sub:
        body.append(html.Div(sub, className='kpi-sub'))
    children = [html.Div(body, className='kpi-main')]
    if compare:
        children.append(html.Div([html.Div([html.Span(label + ' '), html.B(value)])
                                  for label, value in compare], className='kpi-compare'))
    return html.Div(children, className='card kpi' + (' kpi-wide' if compare else ''))


def kpi_row(cards, cols=None):
    return html.Div(cards, className='kpi-row',
                    style={'gridTemplateColumns': f'repeat({cols or len(cards)}, minmax(0, 1fr))'})


def note(text):
    return html.Div(text, className='note')


def district_tiles(df: pd.DataFrame, year: int, selected: str | None, actual_year=None):
    table, city, name = mt.district_tiles(df, year, actual_year)
    if table.empty:
        return note('Нет данных для сравнения округов')
    tiles = []
    for r in table.itertuples():
        lvl = mt.tile_level(r.delta)
        tiles.append(html.Button(
            [html.Div(r.district, className='tile-name'), html.Div(fmt(r.value, 1, '%'))],
            id={'type': 'district-tile', 'index': r.district}, n_clicks=0,
            className='tile' + (' tile-selected' if r.district == selected else ''),
            style={'background': TILE_COLORS[lvl], 'color': TILE_TEXT[lvl]},
            title=f'{r.district}: {fmt(r.value, 1, "%")} · N={r.n} ({fmt(r.delta, 1, " п.п.")} к Москве)'))
    legend = html.Div(
        [html.Div('Относительно Москвы', className='legend-title')] +
        [html.Div([html.Span(className='swatch', style={'background': c}), t])
         for c, t in zip(TILE_COLORS, TILE_LEGEND)] +
        [html.Div('Клик по округу — фильтр по округу на всех вкладках', className='hint')],
        className='tile-legend')
    return html.Div([
        html.Div(name, className='card-title'),
        html.Div(f'Доля педагогов · среднее по Москве {fmt(city, 1, "%")}', className='card-sub'),
        html.Div([html.Div(tiles, className='tiles'), legend], className='tiles-wrap'),
    ], className='card')


def data_table(df: pd.DataFrame, title, subtitle, tid, empty='Нет групп от 5 человек для этих условий'):
    return html.Div([
        html.Div(title, className='card-title'),
        html.Div(subtitle, className='card-sub'),
        dash_table.DataTable(
            id=tid, data=df.to_dict('records'),
            columns=[{'name': c, 'id': c, 'type': 'numeric' if pd.api.types.is_numeric_dtype(df[c])
                      else 'text'} for c in df.columns],
            sort_action='native', page_size=12,
            style_as_list_view=True,
            style_table={'overflowX': 'auto'},
            style_header={'fontWeight': 600, 'backgroundColor': 'transparent',
                          'whiteSpace': 'normal', 'height': 'auto',
                          'borderBottom': f'1px solid {ch.INK}', 'color': ch.MUTED},
            style_cell={'fontFamily': ch.FONT, 'fontSize': 13, 'padding': '8px 10px',
                        'backgroundColor': 'transparent', 'color': ch.INK,
                        'border': 'none', 'borderBottom': '1px solid #e6e3de'},
            style_cell_conditional=[{'if': {'column_id': df.columns[0]}, 'textAlign': 'left'}],
        ) if len(df) else html.Div(empty, className='empty'),
    ], className='card')


def empty_group(part, year):
    if part.empty:
        return note(f'Нет наблюдений за {year} год. Измените год, школу или условия отбора.')
    return note(f'За {year} год в группе меньше {mt.MIN_GROUP} человек. Показатели скрыты.')


def selection_note(part, base):
    return note(f'Отобрано {fmt(len(part), 0)} из {fmt(len(base), 0)} '
                f'({fmt(100 * len(part) / len(base), 1, "%")}). '
                'База включает всех с известным исходом или прогнозом при остальных выбранных условиях.')


def selected_groups(sel, by, title):
    part, base = sel.unit, sel.reference.unit
    names = {'school_num': 'Школа №', 'speciality': 'Направление', 'district': 'Округ'}
    table = mt.outcome_table(part, base, by)
    if by == 'speciality':
        table = table[table[by] != 'не указано'].copy()
        table[by] = table[by].map(mt.subject_label)
    return data_table(table.rename(columns=names).round(2), title,
                      f'{sel.unit_name} · {sel.year} · от {mt.MIN_GROUP} выбранных сотрудников',
                      'selected-' + by)
