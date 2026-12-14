"""Вкладка "Обзор": сводка по выбранному срезу и сравнение округов."""
import charts as ch
import components as cm
import metrics as mt
from tabs import Selection


def render(sel: Selection):
    if sel.unit.empty:
        return [cm.note('Нет педагогов для выбранных фильтров')]

    staff = sel.unit_staff
    actual_year = sel.mobility.year
    mobility = mt.mobility_kpis(sel.mobility.unit)
    risk = mt.risk_kpis(sel.unit)
    cards = cm.kpi_row([
        cm.kpi('Педагогов', cm.fmt(staff['teachers'], 0), f'уникальных, {sel.year}'),
        cm.kpi('Средний возраст', cm.fmt(staff['age_mean']), f'медиана {cm.fmt(staff["age_median"], 0)} лет'),
        cm.kpi('Пед. стаж, медиана', cm.fmt(staff['exp_ped_median'], 0, ' лет'),
               f'общий стаж — {cm.fmt(staff["exp_all_median"], 0, " лет")}'),
        cm.kpi('Высшая категория', cm.fmt(staff['cat_high'], 0, '%'),
               f'первая — {cm.fmt(staff["cat_first"], 0, "%")}'),
        cm.kpi(f'Ушли из системы, {actual_year}', cm.fmt(mobility.get('left'), 1, '%'),
               f'перешли — {cm.fmt(mobility.get("moved"), 1, "%")}', accent='orange'),
        cm.kpi('Высокий риск ухода (прогноз)', cm.fmt(risk.get('risk_high'), 1, '%'),
               f'{cm.fmt(risk["risk_high_n"], 0)} педагогов' if risk else 'нет прогноза для выбранного среза'),
    ])
    return [
        cards,
        cm.grid(
            (7, cm.district_tiles(sel.df, sel.year, sel.district)),
            (5, cm.graph(ch.fig_mobility_by_district(sel.df, actual_year), 330)),
        ),
        cm.grid(
            (6, cm.graph(ch.fig_age_moscow(sel))),
            (6, cm.graph(ch.fig_teachers_by_subject(sel, top_n=8))),
        ),
    ]
