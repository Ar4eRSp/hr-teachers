"""Вкладка "Мобильность": фактические переходы и уходы."""
import charts as ch
import components as cm
import metrics as mt
from tabs import Selection


def render(sel: Selection):
    actual = sel.mobility
    year = actual.year
    unit = mt.mobility_kpis(actual.unit)
    if not unit:
        return [cm.note('Нет педагогов с известным исходом для выбранных фильтров')]

    district = actual.comparison_district
    above, total = mt.schools_above_city(sel.df, year, district)
    prev_above, prev_total = mt.schools_above_city(sel.df, year - 1, district)
    head = []
    if year != sel.year:
        head.append(cm.note(f'Исходы {sel.year} года станут известны после выгрузки '
                            f'{sel.year + 1} года — показан {year} год.'))
    compare = actual.comparison_label
    city = mt.mobility_kpis(actual.city) if compare else {}
    comparison = district or 'по всей Москве'
    if prev_total:
        comparison = f'в {year - 1} — {prev_above} из {prev_total}'
    head.append(cm.kpi_row([
        cm.kpi('Перешли в другую школу', cm.fmt(unit['moved'], 1, '%'),
               f'Москва — {cm.fmt(city["moved"], 1, "%")}' if compare else f'{unit["moved_n"]} педагогов',
               accent='orange'),
        cm.kpi('Ушли из системы', cm.fmt(unit['left'], 1, '%'),
               f'Москва — {cm.fmt(city["left"], 1, "%")}' if compare else f'{unit["left_n"]} педагогов',
               accent='orange'),
        cm.kpi('Остались', cm.fmt(unit['stayed'], 1, '%'),
               f'Москва — {cm.fmt(city["stayed"], 1, "%")}' if compare else f'{actual.unit_name}, {year}'),
        cm.kpi('Школ с оттоком выше Москвы', f'{above} из {total}' if total else '—',
               comparison),
    ]))
    return head + [
        cm.grid(
            (5, cm.graph(ch.fig_dynamics_years(sel.df, sel.district, sel.school), 400)),
            (7, cm.graph(ch.fig_schools_outflow(sel.df, year, district), 400)),
        ),
        cm.graph(ch.fig_mobility_heatmap(actual), 380),
    ]
