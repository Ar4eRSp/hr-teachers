"""Бинарный прогноз отсутствия педагога в следующем срезе системы."""
import charts as ch
import components as cm
import metrics as mt
import data
from tabs import Selection


def _explanations(sel, n):
    shap = data.SHAP
    means = shap.group_mean(sel.unit) if shap is not None else None
    if means is None:
        return [cm.note('Объяснение SHAP для этой группы недоступно. Прогноз показан без объяснения.')]

    importance = shap.importance.rename_axis('feature').reset_index(name='mean_abs_shap')
    signed = means.rename_axis('factor').reset_index(name='contribution')
    all_rows = f'Весь срез {shap.year} без фильтров · {cm.fmt(len(shap.contributions), 0)} чел. · '
    group = f'{sel.unit_name} · {cm.fmt(n, 0)} чел. после отбора · '
    return [
        cm.grid(
            (6, cm.graph(ch.fig_shap_importance(importance, scope=all_rows), 242, gid='shap-global')),
            (6, cm.graph(ch.fig_shap_explanation(signed, scope=group), 242, gid='shap-group')),
        ),
        cm.caption(f'{shap.version}. SHAP объясняет прогноз модели. Важность показывает среднюю силу '
                   'вклада без учёта знака. В группе плюс повышает оценку риска относительно базы модели, '
                   'минус понижает. Противоположные вклады могут компенсироваться. '
                   'Шкала SHAP — логарифм шансов ухода. Вклады нельзя читать как процентные пункты. '
                   'Высокая важность признака не доказывает, что он был причиной ухода.'),
    ]


def render(sel: Selection):
    part = sel.unit
    if part.empty:
        return [cm.empty_group(part, sel.year)]
    risk = mt.risk_kpis(part)
    if not risk:
        if mt.probabilities(part).notna().any():
            return [cm.note('Меньше пяти сотрудников с прогнозом. Оценки скрыты.')]
        return [cm.note(data.MODEL_STATUS or 'Для выбранного года и группы прогноз не рассчитан.')]

    high = mt.risk_kpis(sel.reference.unit) if sel.levels else risk
    head = [
        cm.caption(f'Прогноз {sel.year} → {sel.year + 1} · Уход — отсутствие в следующем срезе. '
                   'Присутствие включает смену школы. Ожидаемые числа — суммы вероятностей. '
                   f'Риск ниже {mt.RISK_MID:.0%} — низкий, от {mt.RISK_MID:.0%} до {mt.RISK_HIGH:.0%} '
                   f'— средний, от {mt.RISK_HIGH:.0%} — высокий.'),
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
        ], extra_class='risk-kpis'),
    ]
    explanations = _explanations(sel, risk['predicted_n'])
    by_subject = cm.graph(ch.fig_forecast_by_subject(sel))
    if sel.levels:
        return head + explanations + [
            cm.grid(
                (6, cm.selected_groups(sel, 'district', 'Доля выбранных уровней по округам')),
                (6, cm.selected_groups(sel, 'school_num', 'Доля выбранных уровней по школам')),
            ),
            cm.grid(
                (6, cm.selected_groups(sel, 'speciality', 'Доля выбранных уровней по направлениям')),
                (6, by_subject),
            ),
        ]
    directions = cm.graph(ch.fig_risk_distribution(part, 'speciality', 'Уровни риска по направлениям'))
    if sel.school is None and not sel.district:
        districts = cm.graph(ch.fig_risk_distribution(part, 'district', 'Уровни риска по округам'))
        directions = cm.grid((6, districts), (6, directions))
    by_school = cm.graph(ch.fig_risk_by_school(sel))
    result = head + [cm.grid((6, by_school), (6, by_subject)), *explanations, directions]
    if 'age_group' in part:
        ranked = mt.subject_risk(part, by_age=True).head(12).reset_index()
        ranked['speciality'] = ranked['speciality'].map(mt.subject_label)
        ranked['leave'] = (100 * ranked['leave']).round(1)
        ranked.columns = ['Направление', 'Возраст', 'С прогнозом', 'Средний риск, %']
        result.append(cm.data_table(ranked, 'Группы с наибольшим средним риском ухода',
                                    'До 12 сочетаний направления и возраста · от 5 прогнозов', 'risk-age'))
    return result
