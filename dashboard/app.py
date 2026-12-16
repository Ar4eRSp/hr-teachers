from dash import Dash, html, dcc, Input, Output, State, ALL, ctx, no_update

import components as cm
import filters as flt
import metrics as mt
import scenario
from data import DF, DISTRICTS, SCHOOL_INFO, YEARS
from tabs import Selection, overview, staff, mobility, forecast, whatif, schools

TABS = {
    'overview': ('Обзор', overview),
    'staff': ('Кадровый состав', staff),
    'mobility': ('Мобильность', mobility),
    'forecast': ('Прогноз', forecast),
    'whatif': ('What-if', whatif),
}
ROLE_TABS = {
    'city': tuple(TABS),
    'district': ('mobility', 'staff', 'forecast', 'overview', 'whatif'),
    'director': ('staff', 'mobility', 'forecast', 'whatif'),
    'teacher': ('schools', 'load'),
    'university': ('schools', 'staff', 'mobility'),
}
EXTRA_INPUTS = [Input(fid, 'value') for fid in flt.EXTRA_IDS]

# Для директора и учителя по умолчанию выбрана самая крупная школа последнего года.
DEFAULT_SCHOOL = int(DF[DF['year'] == YEARS[-1]]['school_num'].value_counts().index[0])
SCHOOL_DISTRICT = SCHOOL_INFO.set_index('school_num')['district'].to_dict()

app = Dash(__name__, title='СППР · Кадровая динамика', suppress_callback_exceptions=True)


def role_tabs(role):
    labels = {key: title for key, (title, _) in TABS.items()}
    labels['schools'] = 'Сравнение школ' if role == 'teacher' else 'Школы и образование'
    labels['load'] = 'Обзор по городу'
    return [dcc.Tab(label=labels[key], value=key, className='nav-tab',
                    selected_className='nav-tab--selected') for key in ROLE_TABS[role]]


app.layout = html.Div([
    html.Header([
        html.Div('СППР · Кадровая динамика', className='brand'),
        dcc.Tabs(id='tabs', value='overview', children=role_tabs('city')),
        html.Div([
            html.Span('демо', className='tag', title='Роль выбирается вручную, без авторизации'),
            html.Span('Роль'),
            dcc.Dropdown(id='f-role', value='city', clearable=False, searchable=False,
                         options=[{'label': v, 'value': k} for k, v in flt.ROLES.items()]),
        ], className='header-right'),
    ], className='header'),
    flt.top_bar(),
    html.Div([
        flt.sidebar(),
        dcc.Loading(html.Main(id='content', className='content'), type='dot',
                    color='var(--blue)', parent_className='content-wrap', delay_show=300),
    ], className='body'),
], className='app')


@app.callback(
    Output('tabs', 'children'), Output('tabs', 'value'),
    Output('f-search-field', 'hidden'), Output('f-district-field', 'hidden'),
    Output('f-risk-field', 'hidden'), Output('outcome-title', 'children'), Input('f-role', 'value'),
)
def change_role(role):
    tabs = ROLE_TABS[role]
    teacher = role == 'teacher'
    has_forecast = 'forecast' in tabs
    title = 'Мобильность и риск' if has_forecast else 'Мобильность'
    return role_tabs(role), tabs[0], not teacher, teacher, not has_forecast, title


@app.callback(
    Output('sidebar', 'hidden'), Output('toggle-filters', 'aria-expanded'),
    Input('tabs', 'value'), Input('toggle-filters', 'n_clicks'), State('sidebar', 'hidden'),
)
def show_sidebar(tab, _, hidden):
    # На обзоре панель открыта сразу. Сворачивание сохраняет все значения.
    opened = hidden if ctx.triggered_id == 'toggle-filters' else tab == 'overview'
    return not opened, str(opened).lower()


# Округ и школа: роль, ручной выбор, клик по плитке округа, сброс
@app.callback(
    Output('f-district', 'value'), Output('f-district', 'disabled'),
    Output('f-district', 'clearable'),
    Output('f-school', 'value'), Output('f-school', 'options'), Output('f-school', 'clearable'),
    Input('f-role', 'value'), Input('f-district', 'value'), Input('f-school', 'value'),
    Input({'type': 'district-tile', 'index': ALL}, 'n_clicks'), Input('btn-reset', 'n_clicks'),
    Input('f-year', 'value'),
)
def sync_unit(role, district, school, _tiles, _reset, year):
    trigger = ctx.triggered_id
    if trigger in ('btn-reset', 'f-role'):
        district, school = None, None
    elif isinstance(trigger, dict):
        # При появлении плиток Dash тоже вызывает обработчик, хотя клика ещё не было.
        clicks = {tile['id']['index']: tile.get('value') for tile in ctx.inputs_list[3]}
        if not clicks.get(trigger['index']) or role == 'director':
            return (no_update,) * 6
        district, school = trigger['index'], None
    elif trigger == 'f-district' and SCHOOL_DISTRICT.get(school) != district:
        school = None
    elif trigger == 'f-school' and school is not None:
        district = SCHOOL_DISTRICT.get(school)

    own_school = role in ('director', 'teacher')
    if own_school:
        if school is None:
            school = DEFAULT_SCHOOL
        district = SCHOOL_DISTRICT.get(school)
    elif role == 'district' and not district:
        district = SCHOOL_DISTRICT.get(school) if school is not None else DISTRICTS[0]

    # Директор и учитель выбирают свою школу из полного справочника.
    options = flt.school_options(None if own_school else district, year)
    return district, own_school, role in ('city', 'university'), school, options, not own_school


def available_outcomes(year, role):
    frame = DF.loc[DF['year'] == year, ['movement_type', 'prob_leave']]
    actual = frame['movement_type'].notna().any()
    forecast = 'forecast' in ROLE_TABS[role] and mt.probabilities(frame).notna().any()
    return actual, forecast


@app.callback(
    Output('f-status', 'disabled'), Output('f-risk', 'disabled'),
    Output('outcome-hint', 'children'), Output('hours-hint', 'children'),
    Input('f-year', 'value'), Input('f-role', 'value'),
)
def filter_hints(year, role):
    actual, forecast_available = available_outcomes(year, role)
    hint = f'Факт {year} → {year + 1}.' if actual else f'Исходы {year} года неизвестны.'
    if 'forecast' in ROLE_TABS[role]:
        hint += ' Доступен прогноз.' if forecast_available else ' Прогноз недоступен.'
    if not actual:
        hint += ' Для отбора по исходу выберите год с известным фактом.'
    return (not actual, not forecast_available, hint,
            f'Выгрузки за {mt.training_period(year)}. Ноль означает 0 учтённых часов.')


def _selection(year, district, school, role, extra_values) -> Selection:
    """Общий отбор для экрана и CSV. Для долей запоминаем базу до выбора исхода или риска."""
    values = dict(zip(flt.EXTRA_IDS, extra_values))
    year = int(year)
    # После смены года или роли от браузера ещё могут прийти прежние значения.
    actual, forecast_available = available_outcomes(year, role)
    statuses = values.pop('f-status', None) or []
    levels = values.pop('f-risk', None) or []
    search = values.pop('f-search', None) or []
    if not actual:
        statuses = []
    if not forecast_available:
        levels = []
    if role != 'teacher':
        search = []

    df = flt.apply_filters(DF, values, school)
    before = None
    if statuses or levels:
        frame = df[df['year'] == year]
        known = frame['movement_type'].notna() if statuses else mt.probabilities(frame).notna()
        before = frame[known]
        df = flt.filter_outcomes(before, statuses, levels)
    return Selection(df=df, year=year, district=district, school=school, role=role,
                     actual_year=mt.mobility_year(DF, year), before=before,
                     statuses=tuple(statuses), levels=tuple(levels), search=tuple(search))


@app.callback(
    Output('content', 'children'),
    Input('tabs', 'value'), Input('f-year', 'value'), Input('f-district', 'value'),
    Input('f-school', 'value'), Input('f-role', 'value'), *EXTRA_INPUTS,
)
def render(tab, year, district, school, role, *extra):
    if tab not in ROLE_TABS[role]:
        tab = ROLE_TABS[role][0]
    if tab == 'whatif':
        return whatif.render(year)
    sel = _selection(year, district, school, role, extra)
    if tab == 'mobility' and sel.levels:
        return [cm.note('У группы прогнозного риска нет известного исхода за этот год. '
                        'Снимите отбор по риску для просмотра общей истории.')]
    current = sel.mobility if tab == 'mobility' else sel
    part = current.scope
    if len(part) < mt.MIN_GROUP:
        return [cm.empty_group(part, current.year)]
    head = []
    if sel.before is not None:
        head.append(cm.selection_note(part, sel.reference.scope))
    if tab in ('schools', 'load'):
        return head + schools.render(sel, tab)
    _, module = TABS[tab]
    return head + module.render(sel)


@app.callback(
    [Output('wi-' + key, 'value') for key in scenario.DEFAULTS],
    Input('wi-reset', 'n_clicks'), prevent_initial_call=True,
)
def reset_scenario(_):
    return list(scenario.DEFAULTS.values())


@app.callback(
    Output('wi-result', 'children'), Output('wi-save', 'children'),
    *[Input('wi-' + key, 'value') for key in scenario.DEFAULTS],
    State('f-role', 'value'), State('f-year', 'value'),
)
def update_scenario(*args):
    *values, role, year = args
    if 'whatif' not in ROLE_TABS.get(role, ()):
        return [], None
    # Порядок полей совпадает со списком Input выше. В модель передаём значения по именам.
    settings = dict(zip(scenario.DEFAULTS, values, strict=True))
    return whatif.result(year, settings)


# Сброс, счётчик фильтров, выгрузка
@app.callback(
    Output('f-year', 'value'), *[Output(fid, 'value') for fid in flt.EXTRA_IDS],
    Input('btn-reset', 'n_clicks'), Input('f-role', 'value'), Input('f-year', 'value'),
    prevent_initial_call=True,
)
def reset_filters(_, role, year):
    if ctx.triggered_id != 'f-year':
        return YEARS[-1], *flt.EXTRA_DEFAULTS.values()
    # При смене года сбрасываем только отбор по факту и прогнозу.
    changes = dict.fromkeys(flt.EXTRA_IDS, no_update)
    changes['f-status'] = []
    changes['f-risk'] = []
    return no_update, *changes.values()


@app.callback(
    Output('filters-badge', 'children'), Output('active-chips', 'children'), *EXTRA_INPUTS,
)
def show_active(*extra):
    values = dict(zip(flt.EXTRA_IDS, extra))
    chips = flt.active_labels(values)
    n = flt.active_count(values)
    return (str(n) if n else ''), [html.Span(c, className='chip') for c in chips]


@app.callback(
    Output('download-csv', 'data'), Input('btn-csv', 'n_clicks'),
    State('f-year', 'value'), State('f-district', 'value'), State('f-school', 'value'),
    State('f-role', 'value'), *[State(fid, 'value') for fid in flt.EXTRA_IDS],
    prevent_initial_call=True,
)
def export_csv(_, year, district, school, role, *extra):
    sel = _selection(year, district, school, role, extra)
    table = schools.summary(sel)
    name = sel.unit_name.replace(' № ', '_').replace(' ', '_')
    if role == 'teacher':
        name = 'сравнение_' + name
    return dcc.send_string('\ufeff' + table.to_csv(index=False, sep=';'),
                           f'schools_{name}_{sel.year}.csv')


if __name__ == '__main__':
    app.run(debug=False)
