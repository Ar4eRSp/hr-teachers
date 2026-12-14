"""Сравнение школ по нагрузке и образованию. Та же сводка используется в CSV."""
import charts as ch
import components as cm
import metrics as mt
from tabs import Selection


def summary(sel: Selection):
    history = sel.reference.mobility
    table = mt.school_summary(sel.scope, history.scope if not sel.levels else sel.scope.iloc[:0],
                              sel.year, None if sel.levels else history.year)
    if sel.before is not None:
        groups = mt.outcome_table(sel.scope, sel.reference.scope, 'school_num').set_index('school_num')
        table['eligible_n'] = table['school_num'].map(groups['База'])
        table['selected_pct'] = table['school_num'].map(groups['Доля, %']).round(2)
        table['selected_outcomes'] = ', '.join(sel.statuses)
        table['selected_risk'] = ', '.join(sel.levels)
    if sel.role == 'teacher':
        table['own_school'] = table['school_num'].eq(sel.school)
        table = table.sort_values('own_school', ascending=False, kind='stable')
    return table


def comparison_table(sel):
    table = summary(sel)
    labels = {'school_num': 'Школа №', 'district': 'Округ', 'teachers': 'Сотрудники'}
    if sel.role == 'teacher':
        title = 'Нагрузка по школам'
        labels.update(students_per_teacher='Учеников на сотрудника', parallels_mean='Параллели, ср.',
                      subjects_mean='Предметы, ср.', class_pct='Классное рук., %')
        table['school_num'] = table['school_num'].astype(str).where(
            ~table['own_school'], table['school_num'].astype(str) + ' (моя)')
    else:
        title = 'Образование и мобильность по школам'
        labels.update(higher_pct='Высшее, %', ped_pct='Высшее пед., %',
                      cat_high_pct='Высшая кат., %', age_mean='Ср. возраст',
                      exp_ped_median='Стаж, медиана')
    if sel.statuses:
        labels.update(eligible_n='База', selected_pct='Доля отбора, %')
    labels.update(mobility_teachers='N исходов', moved_pct='Перешли, %', left_pct='Ушли, %')
    small = table['mobility_teachers'].between(1, mt.MIN_GROUP - 1)
    table['mobility_teachers'] = table['mobility_teachers'].astype(str).mask(small, 'Скрыто')
    table.loc[table['mobility_teachers'] == '0', 'mobility_teachers'] = 'Нет данных'
    hint = (f'Состав {sel.year} · {len(table)} школ с группами от {mt.MIN_GROUP} человек · '
            f'исходы {sel.mobility.year} по всей базе до отбора по статусу. '
            'Пустая доля означает отсутствие истории или малую группу.')
    return cm.data_table(table[list(labels)].rename(columns=labels), title, hint, 'schools-table')


def load_cards(part, city=None):
    own = mt.workload(part)
    ref = mt.workload(city) if city is not None else {}
    cards = []
    for title, key, suffix in [('Учеников на сотрудника школы', 'students', ''),
                               ('Параллелей на сотрудника', 'parallels', ''),
                               ('Предметов на сотрудника', 'subjects', ''),
                               ('Классное руководство', 'class_pct', '%')]:
        sub = 'Город · ' + cm.fmt(ref.get(key), 1, suffix) if ref else None
        if key == 'students':
            source = ref if ref else own
            sub = (sub + ' · ' if sub else '') + f'школ с данными {source["schools"]}'
        cards.append(cm.kpi(title, cm.fmt(own.get(key), 1, suffix), sub))
    return cm.kpi_row(cards)


def render(sel, tab):
    if sel.role == 'university':
        return [
            cm.note('Сравните школы по образованию и фактическим исходам. Выберите школу и '
                    'откройте «Кадровый состав» для анализа направлений. Успеваемость учеников неизвестна.'),
            cm.kpi_row([cm.kpi('Сотрудники', cm.fmt(len(sel.unit), 0)),
                        cm.kpi('Высшее образование', cm.fmt(sel.unit_staff['higher'], 1, '%')),
                        cm.kpi('Высшая категория', cm.fmt(sel.unit_staff['cat_high'], 1, '%')),
                        cm.kpi('Известно направление', cm.fmt(sel.unit_staff['direction_known'], 0))]),
            comparison_table(sel),
            cm.grid((6, cm.graph(ch.fig_teachers_by_subject(sel, top_n=8))),
                    (6, cm.graph(ch.fig_age_moscow(sel)))),
        ]
    hint = cm.note('Учеников на сотрудника считаем по всей школе. Для сравнения берём среднее по школам '
                   'с известным отношением и группой от 5 человек. Остальные показатели относятся к отбору. '
                   'Данных о вакансиях и предпрофессиональных классах нет.')
    if tab == 'load':
        return [hint, load_cards(sel.scope), cm.graph(ch.fig_district_load(sel.scope)),
                cm.note('Обзор и CSV включают округа сравнения и свою школу. '
                        'Для обзора всего города очистите список округов.')]
    cards = (load_cards(sel.unit, sel.city) if len(sel.unit) >= mt.MIN_GROUP
             else cm.empty_group(sel.unit, sel.year))
    return [cm.note(f'Моя школа № {sel.school} · {sel.year}. Карточки сравнивают школу с городом. '
                    'Выбранные округа и своя школа входят в таблицу и CSV. Сведений о вакансиях нет.'),
            cards, comparison_table(sel), hint]
