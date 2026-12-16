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
    ('ПК/ДПО за период', 'pk_recent', 0, '%'),
    ('Общий стаж, медиана', 'exp_all_median', 0, ''),
]


def _compare_kpis(sel: Selection):
    unit = sel.unit_staff
    refs = []
    if sel.school is not None:
        refs.append(('Округ', mt.staff_kpis(sel.district_rows)))
    if sel.comparison_label:
        refs.append(('Москва', sel.city_staff))

    if sel.school is not None:   # численность школы - против средней школы округа/города
        count = cm.kpi('Сотрудников в школе', cm.fmt(unit['teachers'], 0),
                       compare=[(n, cm.fmt(r['per_school'], 0) + ' ср.') for n, r in refs])
    else:
        count = cm.kpi('Сотрудников', cm.fmt(unit['teachers'], 0),
                       f'в среднем {cm.fmt(unit["per_school"], 0)} на школу',
                       compare=[(n, cm.fmt(r['per_school'], 0) + ' на шк.') for n, r in refs])
    cards = [count]
    for title, key, digits, suffix in KPI_FIELDS:
        cards.append(cm.kpi(title, cm.fmt(unit[key], digits, suffix),
                            compare=[(n, cm.fmt(r[key], digits, suffix)) for n, r in refs]))
    return cards


def render(sel: Selection):
    if sel.unit.empty:
        return [cm.caption('Нет педагогов для выбранных фильтров')]
    hint = [] if sel.comparison_label else [
        cm.caption('Выберите округ или школу, чтобы сравнить их с Москвой.')]
    missing = int(sel.unit['experience_age_pedagogic_clean'].isna().sum())
    if missing:
        hint.append(cm.caption(f'Стаж не определён у {missing} из {len(sel.unit)} сотрудников. '
                               'Показатели стажа рассчитаны по известным значениям.'))
    u = sel.unit_staff
    hint.append(cm.caption(
        f'Совпадение с образованием оценено у {cm.fmt(u["match_known"], 0)} сотрудников. '
        f'Категория указана по записи без проверки срока. '
        f'ПК/ДПО и часы ПК-ПП учитывают доступные выгрузки за {mt.training_period(sel.year)}.'))
    history = sel.reference.mobility.unit if not sel.levels else sel.unit.iloc[:0]
    table_data = mt.subject_table(sel.unit, history)
    fact = f'перешли / ушли — факт за {sel.mobility.year} до отбора по исходу'
    if sel.levels:
        table_data = table_data.drop(columns=['N исходов', 'Перешли / ушли'])
        fact = 'для группы риска исходов пока нет'
    table = cm.data_table(
        table_data, 'Сотрудники по направлениям',
        f'{sel.unit_name}, {sel.year} · сортировка по столбцам · '
        f'{fact} · группы меньше {mt.MIN_GROUP} человек скрыты',
        'subject-table')
    cards = _compare_kpis(sel)
    if sel.comparison_label:
        lead = cm.grid(
            (4, cm.graph(ch.fig_gaps_vs_moscow(sel), 198)),
            (8, cm.kpi_row(cards[:6], 3)),
        )
        more = cards[6:]
    else:
        lead = cm.kpi_row(cards, 4)
        more = []
    more.extend(
        cm.kpi(title, cm.fmt(u[key + '_n'], 0), cm.fmt(u[key], 1, '%'))
        for title, key in [('Женщины', 'women'), ('Мужчины', 'men'),
                           ('Учтено ПК/ДПО', 'pk_recent'), ('Переподготовка', 'retraining')]
    )
    more.append(cm.kpi('Пед. стаж, среднее', cm.fmt(u['exp_ped_mean'], 1, ' лет')))
    more.append(cm.kpi('Общий стаж, среднее', cm.fmt(u['exp_all_mean'], 1, ' лет')))
    return [
        lead,
        cm.grid(
            (4, cm.graph(ch.fig_age_school_vs_moscow(sel), 245)),
            (4, cm.graph(ch.fig_qualification_categories(sel), 245)),
            (4, cm.graph(ch.fig_education_profdev(sel), 245)),
        ),
        cm.explanation(f'Направление известно у {cm.fmt(u["direction_known"], 0)} из '
                       f'{cm.fmt(len(sel.unit), 0)} · Полнота данных и период обучения', *hint),
        table,
        cm.grid(
            (4, cm.graph(ch.fig_experience_vs_moscow(sel), 240)),
            (8, cm.kpi_row(more, 4 if sel.comparison_label else 3)),
        ),
    ]
