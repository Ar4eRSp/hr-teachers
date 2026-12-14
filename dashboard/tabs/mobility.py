"""Вкладка "Мобильность": фактические переходы и уходы."""
import charts as ch
import components as cm
import metrics as mt
from tabs import Selection


def render(sel: Selection):
    actual = sel.mobility
    year = actual.year
    if sel.statuses:
        return [
            cm.selected_groups(sel, 'school_num', 'Доля выбранных исходов по школам'),
            cm.selected_groups(sel, 'speciality', 'Доля выбранных исходов по направлениям'),
            cm.note('Снимите отбор по исходам, чтобы увидеть распределение и динамику всех статусов.'),
        ]
    unit = mt.mobility_kpis(actual.unit)
    if not unit:
        return [cm.note('Нет педагогов с известным исходом для выбранных фильтров')]

    district = actual.comparison_district
    above, total = mt.schools_above_city(sel.df, year, district)
    prev_above, prev_total = mt.schools_above_city(sel.df, year - 1, district)
    head = [cm.note(f'Факт {year} → {year + 1} · {actual.unit_name} · '
                    f'{unit["known_n"]} известных исходов. Отток объединяет смену школы и '
                    'отсутствие в следующем срезе. Причина отсутствия неизвестна.')]
    if year != sel.year:
        head.append(cm.note(f'Исходы {sel.year} года неизвестны. Для отбора по статусу выберите {year} год.'))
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
        details(actual.district_rows, 'school_num', 'Школы · ' + (district or 'Москва'), year),
        details(actual.unit, 'speciality', 'Направления · ' + actual.unit_name, year),
    ]


def details(part, by, title, year):
    table = mt.mobility_table(part, by)
    if by == 'speciality':
        table = table[table[by] != 'не указано'].copy()
        table[by] = table[by].map(mt.subject_label)
    table = table.rename(columns={'school_num': 'Школа №', 'speciality': 'Направление',
                                  'n': 'N исходов', 'stayed': 'Остались, %', 'left': 'Ушли, %',
                                  'moved': 'Перешли, %', 'outflow': 'Отток, %'})
    return cm.data_table(table.round(2), title,
                         f'Факт {year} · группы от 5 человек · сортировка по любому столбцу',
                         'history-' + by)
