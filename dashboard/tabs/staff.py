"""Вкладка "Кадровый состав": школа (или округ) против округа и Москвы."""
import charts as ch
import components as cm
import metrics as mt
from tabs import Selection

KPI_FIELDS = [
    # (заголовок, ключ staff_kpis, знаков, суффикс)
    ('Средний возраст', 'age_mean', 1, ''),
    ('Пед. стаж, медиана', 'exp_ped_median', 0, ''),
    ('Высшая категория', 'cat_high', 0, '%'),
    ('С учёной степенью', 'degree', 1, '%'),
    ('Классное руководство', 'class_manager', 0, '%'),
    ('ПК за 3 года', 'pk_recent', 0, '%'),
    ('Мужчин', 'men', 0, '%'),
]


def _compare_kpis(sel: Selection):
    unit = sel.unit_staff
    refs = []
    if sel.school is not None:
        refs.append(('Округ', mt.staff_kpis(sel.district_rows)))
    if sel.comparison_label:
        refs.append(('Москва', sel.city_staff))

    if sel.school is not None:   # численность школы - против средней школы округа/города
        count = cm.kpi('Педагогов в школе', cm.fmt(unit['teachers'], 0),
                       compare=[(n, cm.fmt(r['per_school'], 0) + ' ср.') for n, r in refs])
    else:
        count = cm.kpi('Педагогов', cm.fmt(unit['teachers'], 0),
                       f'в среднем {cm.fmt(unit["per_school"], 0)} на школу',
                       compare=[(n, cm.fmt(r['per_school'], 0) + ' на шк.') for n, r in refs])
    cards = [count]
    for title, key, digits, suffix in KPI_FIELDS:
        cards.append(cm.kpi(title, cm.fmt(unit[key], digits, suffix),
                            compare=[(n, cm.fmt(r[key], digits, suffix)) for n, r in refs]))
    return cards


def render(sel: Selection):
    if sel.unit.empty:
        return [cm.note('Нет педагогов для выбранных фильтров')]
    hint = [] if sel.comparison_label else [
        cm.note('Выберите округ или школу, чтобы сравнить их с Москвой.')]
    missing = int(sel.unit['experience_age_pedagogic_clean'].isna().sum())
    if missing:
        hint.append(cm.note(f'Стаж не определён у {missing} из {len(sel.unit)} педагогов. '
                            'Медианы и распределение стажа рассчитаны по известным значениям.'))
    table = cm.data_table(
        mt.subject_table(sel.unit, sel.mobility.unit), 'Педагоги по предметам',
        f'{sel.unit_name}, {sel.year} · сортировка по столбцам · '
        f'перешли / ушли — факт за {sel.mobility.year} · группы меньше {mt.MIN_GROUP} человек скрыты',
        'subject-table')
    return hint + [
        cm.grid(
            (4, cm.graph(ch.fig_gaps_vs_moscow(sel), 300)),
            (8, cm.kpi_row(_compare_kpis(sel), 4)),
        ),
        cm.grid(
            (4, cm.graph(ch.fig_age_school_vs_moscow(sel), 320)),
            (4, cm.graph(ch.fig_qualification_categories(sel), 320)),
            (4, cm.graph(ch.fig_education_profdev(sel), 320)),
        ),
        cm.grid(
            (4, cm.graph(ch.fig_experience_vs_moscow(sel), 320)),
            (8, table),
        ),
    ]
