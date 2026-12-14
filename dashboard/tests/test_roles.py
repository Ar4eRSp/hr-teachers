"""Сценарии пяти ролей, знаменатели и подавление малых групп."""
from io import StringIO
import json

import pandas as pd
import pytest
from plotly.utils import PlotlyJSONEncoder

import app
import filters as flt
import metrics as mt
from data import DF, YEARS
from tabs import schools

SCHOOL = app.DEFAULT_SCHOOL
DISTRICT = app.SCHOOL_DISTRICT[SCHOOL]


def values(**changes):
    return list((flt.EXTRA_DEFAULTS | changes).values())


def text(components):
    return json.dumps(components, cls=PlotlyJSONEncoder, ensure_ascii=False)


@pytest.mark.parametrize('role,first', [
    ('city', 'overview'), ('district', 'mobility'), ('director', 'staff'),
    ('teacher', 'schools'), ('university', 'schools'),
])
@pytest.mark.parametrize('year', YEARS)
def test_role_navigation_and_available_filters(role, first, year):
    tabs, start, search_hidden, district_hidden, risk_hidden, _ = app.change_role(role)
    assert start == first == tabs[0].value
    assert (not search_hidden) == district_hidden == (role == 'teacher')
    assert risk_hidden == (role in ('teacher', 'university'))
    assert app.filter_hints(year, role)[:2] == (year == 2024, risk_hidden or year != 2024)
    district = DISTRICT if role in ('district', 'director', 'teacher') else None
    school = SCHOOL if role in ('director', 'teacher') else None
    for tab in tabs:
        body = text(app.render(tab.value, year, district, school, role, *values()))
        assert body
        if risk_hidden:
            assert tab.value not in ('forecast', 'whatif')
            assert 'prob_leave' not in body and 'Высокий риск' not in body


def test_teacher_search_keeps_own_school_and_matches_csv():
    other = next(d for d in app.DISTRICTS if d != DISTRICT)
    args = values(**{'f-search': [other], 'f-subject': ['математики']})
    sel = app._selection(2024, DISTRICT, SCHOOL, 'teacher', args)
    assert sel.unit['school_num'].eq(SCHOOL).all()
    assert set(sel.scope['district']) == {DISTRICT, other}
    assert sel.scope['speciality'].eq('математики').all()
    assert len(sel.city) > len(sel.scope)
    csv = app.export_csv(1, 2024, DISTRICT, SCHOOL, 'teacher', *args)
    result = pd.read_csv(StringIO(csv['content']), sep=';')
    assert result.iloc[0]['own_school'] and result.iloc[0]['school_num'] == SCHOOL
    assert result['teachers'].ge(mt.MIN_GROUP).all()
    assert result['school_num'].is_unique
    assert result.iloc[0]['parallels_mean'] == pytest.approx(sel.unit['n_parallels'].mean(), abs=0.051)
    assert 'prob_leave' not in result and 'id' not in result


def test_school_workload_is_unweighted_and_missing_ratio_stays_missing():
    sample = DF.head(17).assign(school_num=[1]*5 + [2]*8 + [3]*4,
                               students_per_teacher=[10]*5 + [20]*8 + [30]*4)
    assert mt.workload(sample)['students'] == 15
    assert pd.isna(mt.workload(sample.assign(students_per_teacher=float('nan')))['students'])


def test_school_list_uses_selected_year_including_absent_schools():
    years = DF[DF['year'] == 2022]
    items = flt.school_options(DISTRICT, 2022)
    assert {i['value'] for i in items} == set(DF.loc[DF['district'] == DISTRICT, 'school_num'])
    absent = [i['value'] for i in flt.school_options(None, 2022) if 'нет данных' in i['label']]
    assert set(absent) == set(DF['school_num']) - set(years['school_num'])
    assert 'Нет наблюдений' in text(app.render('staff', 2022, None, absent[0], 'director', *values()))


@pytest.mark.parametrize('key,col,value', [
    ('f-hours', 'pk_hours_3y', [20, 72]),
    ('f-exp-all', 'experience_age_all_clean', [1, 4]),
    ('f-parallels', 'n_parallels', [2, 4]),
    ('f-subjects', 'n_subjects', [2, 3]),
    ('f-min-parallel', 'min_parallel', [2, 5]),
    ('f-max-parallel', 'max_parallel', [7, 9]),
    ('f-pk-year', 'pk_this_year', 0),
    ('f-higher', 'edu_higher', 1),
    ('f-edu-match', 'edu_speciality_match', 'unknown'),
])
def test_new_filter_exact_population(key, col, value):
    actual = flt.apply_filters(DF, {key: value, 'f-staff': []})
    if key in flt.RANGES:
        mask = DF[col].between(*value)
    elif isinstance(value, list):
        mask = DF[col].isin(value)
    else:
        mask = DF[col].isna() if value == 'unknown' else DF[col].eq(value)
    assert 0 < len(actual) < len(DF)
    assert actual.index.equals(DF[mask].index)


def test_combined_filters_labels_and_empty_csv():
    args = values(**{'f-hours': [20, 72], 'f-higher': 1, 'f-sex': 0, 'f-staff': []})
    selected = app._selection(2024, None, None, 'city', args)
    expected = DF[(DF.year == 2024) & DF.pk_hours_3y.between(20, 72) & DF.edu_higher.eq(1) & DF.sex.eq(0)]
    assert selected.unit.index.equals(expected.index)
    count, labels = app.show_active(*args)
    assert count == '4' and len(labels) == 4
    args = values(**{'f-min-parallel': [11], 'f-max-parallel': [1], 'f-risk': ['Высокий']})
    output = app.export_csv(1, 2024, None, None, 'city', *args)
    assert pd.read_csv(StringIO(output['content']), sep=';').empty


@pytest.mark.parametrize('role', ['teacher', 'university'])
def test_unavailable_or_stale_conditions_never_apply(role):
    args = values(**{'f-risk': ['Высокий'], 'f-status': [mt.LEFT]})
    assert len(app._selection(2024, None, None, role, args).city) == 17486
    assert len(app._selection(2024, None, None, 'city', values(**{'f-status': [mt.LEFT]})).unit) == 17486
    assert len(app._selection(2023, None, None, role, values(**{'f-risk': ['Низкий']})).unit) == 17063


@pytest.mark.parametrize('statuses', [[mt.MOVED], [mt.LEFT], ['остался'], mt.MOVE_ORDER])
def test_status_preserves_known_denominators(statuses):
    args = values(**{'f-status': statuses})
    sel = app._selection(2023, None, None, 'city', args)
    assert len(sel.unit) == sel.reference.unit.movement_type.isin(statuses).sum()
    assert sel.unit.year.eq(2023).all()
    table = schools.summary(sel)
    assert table.mobility_teachers.equals(table.eligible_n)
    assert (table.selected_pct < 100).any()
    assert table.selected_pct.equals((100 * table.teachers / table.eligible_n).round(2))
    if statuses == [mt.LEFT]:
        assert (table.left_pct - table.selected_pct).abs().max() < 0.06


def test_high_risk_never_selects_previous_years_or_relabels_history():
    args = values(**{'f-risk': ['Высокий']})
    sel = app._selection(2024, None, None, 'city', args)
    assert len(sel.unit) == 233 and len(sel.reference.unit) == 17486
    assert sel.unit.prob_leave.ge(.5).all()
    assert sel.mobility.unit.empty
    table = schools.summary(sel)
    assert table.teachers.ge(5).all()
    assert table[['mobility_year', 'mobility_teachers', 'moved_pct', 'left_pct']].isna().all().all()
    assert 'Снимите отбор' in text(app.render('mobility', 2024, None, None, 'city', *args))


def test_small_groups_do_not_expose_forecast_or_outcomes():
    now = DF[DF.year.eq(2024)].head(5).assign(speciality='математики')
    past = now.assign(year=2023, movement_type=mt.LEFT)
    for n in (1, 4):
        assert mt.risk_kpis(now.head(n)) == {}
        assert mt.mobility_kpis(past.head(n)) == {}
        assert mt.subject_table(now, past.head(n)).iloc[0]['Перешли / ушли'] == 'Скрыто'
        assert mt.risk_shares(now.head(n), 'district').empty
    assert mt.subject_table(now, past).iloc[0]['Перешли / ушли'] == '0 / 5'


def test_expected_counts_risk_and_staff_metrics_match_vitrine():
    part = DF[(DF.year == 2024) & DF.school_staff_complete.eq(1)]
    staff = mt.staff_kpis(part)
    assert (staff['men_n'], staff['women_n']) == (2643, 14843)
    assert (staff['pk_recent_n'], staff['retraining_n']) == (16237, 6959)
    assert staff['higher'] == pytest.approx(16712 / 17486 * 100)
    risk = mt.risk_kpis(part)
    assert risk['expected_left'] == pytest.approx(part.prob_leave.sum())
    assert risk['expected_left'] + risk['expected_present'] == pytest.approx(len(part))
    for group in ('district', 'school_num', 'speciality'):
        shares = mt.risk_shares(part, group)
        assert shares.n.ge(5).all()
        assert (shares[mt.RISK_ORDER].sum(axis=1) - 100).abs().max() < 1e-8
    groups = mt.subject_risk(part, by_age=True)
    assert groups.n.min() >= 5 and groups.index.nlevels == 2
