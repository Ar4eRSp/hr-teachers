"""Бинарный прогноз отсутствия педагога в следующем срезе системы."""
import charts as ch
import components as cm
import metrics as mt
import data
from tabs import Selection


def render(sel: Selection):
    part = sel.unit
    risk = mt.risk_kpis(part)
    if part.empty:
        return [cm.empty_group(part, sel.year)]
    if not risk:
        if mt.probabilities(part).notna().any():
            return [cm.note('Меньше пяти сотрудников с прогнозом. Оценки скрыты.')]
        return [cm.note(data.MODEL_STATUS or 'Для выбранного года и группы прогноз не рассчитан.')]

    high = mt.risk_kpis(sel.reference.unit) if sel.levels else risk
    head = [
        cm.note(f'Срез {sel.year} → {sel.year + 1}. Уход означает отсутствие в следующем срезе. '
                'Присутствие включает смену школы. Ожидаемые числа — суммы вероятностей. '
                'Низкий риск при p < 25%, средний при 25% ≤ p < 50%, высокий при p ≥ 50%.'),
        cm.kpi_row([
            cm.kpi('Ср. оценка присутствия в системе', cm.fmt(risk['prob_remain'], 1, '%'),
                   'Ожидается ' + cm.fmt(risk['expected_present'], 1) + ' чел.'),
            cm.kpi('Ср. риск ухода из системы', cm.fmt(risk['prob_leave'], 1, '%'),
                   'Ожидается ' + cm.fmt(risk['expected_left'], 1) + ' чел.', accent='orange'),
            cm.kpi('Высокий риск до отбора' if sel.levels else 'Высокий риск', cm.fmt(high['risk_high_n'], 0),
                   f'{cm.fmt(high["risk_high"], 1, "%")} из {cm.fmt(high["predicted_n"], 0)} с прогнозом',
                   accent='orange'),
            cm.kpi('С прогнозом', cm.fmt(risk['predicted_n'], 0),
                   f'из {cm.fmt(len(part), 0)} сотрудников'),
        ]),
    ]
    if sel.levels:
        return head + [
            cm.selected_groups(sel, 'district', 'Доля выбранных уровней по округам'),
            cm.selected_groups(sel, 'school_num', 'Доля выбранных уровней по школам'),
            cm.selected_groups(sel, 'speciality', 'Доля выбранных уровней по направлениям'),
            cm.graph(ch.fig_forecast_by_subject(sel)),
        ]
    directions = cm.graph(ch.fig_risk_distribution(part, 'speciality', 'Уровни риска по направлениям'))
    groups = [directions]
    if sel.school is None and not sel.district:
        districts = cm.graph(ch.fig_risk_distribution(part, 'district', 'Уровни риска по округам'))
        groups = [cm.grid((6, districts), (6, directions))]
    if 'age_group' in part:
        ranked = mt.subject_risk(part, by_age=True).head(12).reset_index()
        ranked['speciality'] = ranked['speciality'].map(mt.subject_label)
        ranked['leave'] = (100 * ranked['leave']).round(1)
        ranked.columns = ['Направление', 'Возраст', 'С прогнозом', 'Средний риск, %']
        groups.append(cm.data_table(ranked, 'Группы с наибольшим средним риском ухода',
                                    'До 12 сочетаний направления и возраста · от 5 прогнозов', 'risk-age'))
    return head + [
        cm.grid(
            (6, cm.graph(ch.fig_risk_by_school(sel))),
            (6, cm.graph(ch.fig_forecast_by_subject(sel))),
        ),
        *groups,
    ]
