"""Переиспользуемые элементы разметки: карточки, KPI, плитки округов, таблица."""
import pandas as pd
from dash import html, dcc, dash_table

import charts as ch
import metrics as mt

TILE_COLORS = [ch.BLUE_PALE, '#a9bfdf', ch.ORANGE_LT, ch.RISK_COLORS['Высокий']]
TILE_TEXT = [ch.INK, ch.INK, ch.INK, 'white']
TILE_LEGEND = ['ниже на 1,5+ п.п.', 'немного ниже', 'выше среднего', 'выше на 2,5+ п.п.']


def fmt(v, digits=1, suffix='') -> str:
    if pd.isna(v):
        return '—'
    s = f'{v:,.{digits}f}'.replace(',', ' ').replace('.', ',')
    return s + suffix


def _legend(fig):
    """Легенда в HTML: Plotly переносит длинные русские подписи по одной в строку."""
    items = []
    seen = set()
    for trace in fig.data:
        if not trace.name or trace.name in seen or trace.showlegend is False:
            continue
        marker = getattr(trace, 'marker', None)
        if marker is None or not isinstance(marker.color, str):
            continue
        seen.add(trace.name)
        swatch = html.Span(className='swatch', style={'background': marker.color})
        items.append(html.Span([swatch, trace.name], className='legend-item'))
    return html.Div(items, className='legend') if items else None


def grid(*cells):
    """Строка сетки. Каждая пара задаёт ширину в колонках из 12 и содержимое."""
    return html.Div([html.Div(child, className=f'span-{width}') for width, child in cells],
                    className='grid')


def graph(fig, height=292, gid=None):
    """Высота карточки включает HTML-заголовок, подзаголовок и легенду."""
    meta = fig.layout.meta or {}
    header = []
    if meta.get('title'):
        header.append(html.Div(meta['title'], className='card-title'))
        height -= 22
        fig.update_layout(title=None, showlegend=False, margin=dict(t=8))
    if meta.get('subtitle'):
        header.append(html.Div(meta['subtitle'], className='card-sub'))
        height -= 21
    legend = _legend(fig) if meta.get('legend') else None
    if legend:
        header.append(legend)
        height -= 22
    props = {'id': gid} if gid else {}
    plot = dcc.Graph(figure=fig, config={'displayModeBar': False},
                     responsive=True, style={'height': f'{height}px'}, **props)
    return html.Div([*header, plot], className='card chart')


def kpi(title, value, sub=None, accent=None, compare=None, benchmark=None):
    """KPI-карточка. compare - список пар (подпись, значение) справа."""
    body = [html.Div(title, className='kpi-title'),
            html.Div(value, className='kpi-value' + (f' kpi-{accent}' if accent else ''))]
    if benchmark and all(pd.notna(v) for v in benchmark):
        school, city = benchmark
        # Ширина полосы и засечка в пределах одной карточки.
        scale = (max(school, city) or 1) * 1.25
        body.append(html.Div([
            html.Div(style={'width': f'{school / scale:.2%}'}),
            html.Span(style={'left': f'{city / scale:.2%}'}),
        ], className='benchmark'))
    if sub:
        body.append(html.Div(sub, className='kpi-sub'))
    children = [html.Div(body, className='kpi-main')]
    if compare:
        children.append(html.Div([html.Div([html.Span(label + ' '), html.B(value)])
                                  for label, value in compare], className='kpi-compare'))
    return html.Div(children, className='card kpi')


def kpi_row(cards, cols=None, extra_class=''):
    return html.Div(cards, className=f'kpi-row {extra_class}'.strip(),
                    style={'--columns': cols or len(cards)})


def note(text):
    return html.Div(text, className='note')


def caption(text):
    return html.Div(text, className='caption')


def explanation(label, *children):
    return html.Details([html.Summary(label), *children], className='explanation')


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
    entries = [html.Div('Относительно Москвы', className='legend-title')]
    for color, label in zip(TILE_COLORS, TILE_LEGEND):
        swatch = html.Span(className='swatch', style={'background': color})
        entries.append(html.Div([swatch, label]))
    entries.append(html.Div('Выберите округ, чтобы применить фильтр на всех вкладках сводок.', className='hint'))
    legend = html.Div(entries, className='tile-legend')
    return html.Div([
        html.Div(name, className='card-title'),
        html.Div(f'Доля педагогов · среднее по Москве {fmt(city, 1, "%")}', className='card-sub'),
        html.Div([html.Div(tiles, className='tiles'), legend], className='tiles-wrap'),
    ], className='card district-card')


def data_table(df: pd.DataFrame, title, subtitle, tid, empty='Нет групп от 5 человек для этих условий',
               highlight_own=False):
    header = [html.Div(title, className='card-title'), html.Div(subtitle, className='card-sub')]
    if df.empty:
        return html.Div([*header, html.Div(empty, className='empty')], className='card table-card')

    columns = []
    for name in df.columns:
        column = {'name': name, 'id': name, 'type': 'text'}
        if pd.api.types.is_numeric_dtype(df[name]):
            column['type'] = 'numeric'
            column['format'] = {'locale': {'decimal': ','}, 'specifier': '', 'nully': '—'}
        columns.append(column)

    left_aligned = [name for name in df if name in (df.columns[0], 'Округ')]
    table = dash_table.DataTable(
        id=tid, data=df.to_dict('records'), columns=columns,
        sort_action='native', page_size=12,
        style_as_list_view=True,
        style_table={'overflowX': 'auto'},
        style_header={'fontWeight': 600, 'fontSize': 12, 'backgroundColor': 'transparent',
                      'whiteSpace': 'normal', 'height': 'auto',
                      'borderBottom': '1px solid var(--stroke)', 'color': ch.MUTED},
        style_cell={'fontFamily': ch.FONT, 'fontSize': 13, 'padding': '6px 8px',
                    'whiteSpace': 'normal', 'height': 'auto', 'color': ch.INK,
                    'border': 'none', 'borderBottom': '1px solid var(--line)'},
        style_cell_conditional=[{'if': {'column_id': c}, 'textAlign': 'left'} for c in left_aligned],
        style_data_conditional=[{
            'if': {'filter_query': '{Школа №} contains "(моя)"'},
            'backgroundColor': '#e8eef8', 'fontWeight': 600,
        }] if highlight_own else [],
    )
    return html.Div([*header, table], className='card table-card')


def empty_group(part, year):
    if part.empty:
        return note(f'Нет наблюдений за {year} год. Измените год, школу или условия отбора.')
    return note(f'За {year} год в группе меньше {mt.MIN_GROUP} человек. Показатели скрыты.')


def selection_note(part, base):
    return caption(f'Отобрано {fmt(len(part), 0)} из {fmt(len(base), 0)} '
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
                      f'{sel.unit_name} · {sel.year} · число и доля показаны при отборе от {mt.MIN_GROUP} сотрудников',
                      'selected-' + by)
