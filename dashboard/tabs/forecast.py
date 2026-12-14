"""Бинарный прогноз отсутствия педагога в следующем срезе системы."""
import charts as ch
import components as cm
import metrics as mt
import data
from tabs import Selection


def render(sel: Selection):
    part = sel.unit
    risk = mt.risk_kpis(part)
    head = [cm.note('Бинарный прогноз: отсутствие в следующем годовом срезе системы. '
                    'Оставшиеся в системе могут работать в той же или другой школе. '
                    'Проценты ниже — средние модельные оценки, а не фактическая доля уходов. '
                    'Риск: низкий <25%, средний от 25% до 50%, высокий ≥50%. '
                    'Это шкала отображения. Порог для охвата 70% уходов '
                    'проверяется отдельно в ноутбуке и не равен границе высокого риска.')]
    if 0 < len(part) < mt.MIN_GROUP:
        head.append(cm.note(f'В выборке {len(part)} человек: оценки малой группы нестабильны. '
                            f'Рейтинги показывают только группы от {mt.MIN_GROUP} человек.'))
    if part.empty:
        head.append(cm.note('Нет педагогов для выбранных фильтров'))
    elif not risk:
        head.append(cm.note(data.MODEL_STATUS or 'Для выбранного года и группы прогноз не рассчитан.'))
    groups = ch.agg_risk_groups(sel)
    empty_message = ch.NO_GROUPS if risk else ch.NO_FORECAST
    return head + [
        cm.kpi_row([
            cm.kpi('Ср. оценка присутствия в системе', cm.fmt(risk.get('prob_remain'), 1, '%')),
            cm.kpi('Ср. риск ухода из системы', cm.fmt(risk.get('prob_leave'), 1, '%'), accent='orange'),
            cm.kpi('Высокий риск ухода', cm.fmt(risk.get('risk_high_n'), 0),
                   f'{cm.fmt(risk.get("risk_high"), 1, "%")} педагогов' if risk else None,
                   accent='orange'),
            cm.kpi('С прогнозом', cm.fmt(risk.get('predicted_n'), 0),
                   f'из {cm.fmt(len(part), 0)} педагогов' if not part.empty else None),
        ]),
        cm.grid(
            (6, cm.graph(ch.fig_risk_by_school(sel))),
            (6, cm.graph(ch.fig_forecast_by_subject(sel))),
        ),
        cm.grid((12, cm.graph(ch.fig_risk_groups_table(groups, empty_message)))),
    ]
