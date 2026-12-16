"""Вкладка "Обзор": сводка по выбранному срезу и сравнение округов."""
import charts as ch
import components as cm
import metrics as mt
from tabs import Selection


def render(sel: Selection):
    if sel.unit.empty:
        return [cm.note('Нет педагогов для выбранных фильтров')]

    staff = sel.unit_staff
    actual_year = sel.year if sel.levels else sel.mobility.year
    mobility = mt.mobility_kpis(sel.reference.mobility.unit) if not sel.levels else {}
    risk = mt.risk_kpis(sel.reference.unit)
    cards = cm.kpi_row([
        cm.kpi('Сотрудники', cm.fmt(staff['teachers'], 0), f'Школ — {sel.unit.school_num.nunique()} · {sel.year}'),
        cm.kpi('Средний возраст', cm.fmt(staff['age_mean']), f'медиана {cm.fmt(staff["age_median"], 0)} лет'),
        cm.kpi('Пед. стаж, медиана', cm.fmt(staff['exp_ped_median'], 0, ' лет'),
               f'общий стаж — {cm.fmt(staff["exp_all_median"], 0, " лет")}'),
        cm.kpi('Высшая категория', cm.fmt(staff['cat_high'], 0, '%'),
               f'первая — {cm.fmt(staff["cat_first"], 0, "%")}'),
        cm.kpi(f'Уходы, {actual_year}' + (' · база' if sel.statuses else ''), cm.fmt(mobility.get('left'), 1, '%'),
               (f'перешли {cm.fmt(mobility["moved"], 1, "%")} · N={mobility["known_n"]}'
                if mobility else 'нет доступной истории'), accent='orange'),
        cm.kpi('Высокий риск ухода' + (' · база' if sel.levels else ''), cm.fmt(risk.get('risk_high'), 1, '%'),
               f'{cm.fmt(risk["risk_high_n"], 0)} из {cm.fmt(risk["predicted_n"], 0)}' if risk else 'нет доступной оценки'),
    ])
    counts = sel.unit.groupby('district').agg(staff=('id', 'size'), schools=('school_num', 'nunique'))
    counts = counts[counts['staff'] >= mt.MIN_GROUP].reset_index()
    counts.columns = ['Округ', 'Сотрудники', 'Школы']
    if sel.before is not None:
        by = 'speciality' if sel.district else 'district'
        comparison = cm.selected_groups(sel, by, 'Доля отбора')
    else:
        comparison = cm.grid(
            (7, cm.district_tiles(sel.df, sel.year, sel.district, actual_year)),
            (5, cm.graph(ch.fig_mobility_by_district(sel.df, actual_year), 224)),
        )
    return [
        cards,
        comparison,
        cm.grid(
            (6, cm.graph(ch.fig_age_moscow(sel), 230)),
            (6, cm.graph(ch.fig_teachers_by_subject(sel, top_n=8), 230)),
        ),
        cm.grid(
            (5, cm.data_table(counts, 'Численность по округам', f'{sel.unit_name} · {sel.year}', 'district-count')),
            (7, cm.data_table(mt.school_counts(sel.unit), 'Численность по школам',
                              'Школы с группой от пяти сотрудников', 'school-count')),
        ),
    ]
