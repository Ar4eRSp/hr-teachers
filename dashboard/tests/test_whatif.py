"""Ввод одного условного профиля, прогноз, SHAP и ограничения What-if."""
from io import StringIO
import json
from urllib.parse import unquote

from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd
from plotly.utils import PlotlyJSONEncoder
import pytest

import app
import charts
import data
import filters
import metrics as mt
import scenario as sc
from tabs import whatif


DEMO = sc.DEFAULTS | {'category_qual_cat': 'первая', 'n_parallels': 4, 'pk_recent': 1, 'pk_this_year': 1}
ALTERNATIVE = {
    'age': 48, sc.PED: 20, sc.OTHER: 8, 'n_subjects': 8, 'n_parallels': 3,
    'min_parallel': 2, 'max_parallel': 11, 'sex': 1, 'class_manager': 0,
    'edu_higher': 0, 'edu_pedagogical': 0, 'pk_recent': 1, 'pk_this_year': 1,
    'retraining': 1, 'main_position_cat': 'руководитель', 'academic_degree_cat': 'кандидат',
    'category_qual_cat': 'высшая', 'district': 'Западный округ',
}


def body(result):
    return json.dumps(result, cls=PlotlyJSONEncoder, ensure_ascii=False)


def exported(link):
    csv = unquote(link.href.split(',', 1)[1])
    assert csv.startswith('\ufeff')
    return pd.read_csv(StringIO(csv), sep=';')


@pytest.mark.parametrize('settings', [
    sc.DEFAULTS, DEMO, ALTERNATIVE, DEMO | {'n_parallels': 3, 'max_parallel': 7},
    sc.DEFAULTS | {'age': 16, sc.PED: 1, sc.OTHER: 1, 'n_parallels': 1, 'min_parallel': 9,
                   'n_subjects': 1, 'pk_recent': 1, 'class_manager': 0},
    sc.DEFAULTS | {'age': 88, sc.PED: 60, sc.OTHER: 14, 'n_parallels': 11, 'min_parallel': 1,
                   'max_parallel': 11, 'n_subjects': 29, 'retraining': 1, 'category_qual_cat': 'вторая'},
    sc.DEFAULTS | {sc.PED: None, sc.OTHER: None},
])
def test_profile_matches_catboost_and_shap(settings):
    predictor = data.PREDICTOR
    rows, values = sc.predict(predictor, settings)
    model = predictor.model
    features = predictor.meta['features']
    assert len(rows) == 1 and values.shape == (1, 18)
    assert features == list(rows)[:18] == model.feature_names_ == list(values)
    x = rows[features]
    assert x.dtypes.equals(data.DF[features].dtypes)
    for name, value in settings.items():
        if value is None:
            assert pd.isna(x.at[0, name])
        else:
            assert x.at[0, name] == value
    for name in predictor.meta['categorical_features']:
        assert x[name].isin(data.DF[name]).all()
    probs = rows[['prob_remain', 'prob_leave']].to_numpy()
    assert np.isfinite(probs).all() and ((0 <= probs) & (probs <= 1)).all()
    np.testing.assert_allclose(probs.sum(axis=1), 1, rtol=0, atol=1e-12)
    direct = model.predict_proba(x)
    for label in (0, 1):
        np.testing.assert_allclose(probs[:, label], direct[:, list(model.classes_).index(label)],
                                   rtol=0, atol=1e-12)
    reference = model.get_feature_importance(
        Pool(x, cat_features=model.get_cat_feature_indices()), type='ShapValues')
    np.testing.assert_allclose(values, reference[:, :-1], rtol=0, atol=1e-12)
    raw = reference[:, -1] + values.sum(axis=1).to_numpy()
    np.testing.assert_allclose(raw, model.predict(x, prediction_type='RawFormulaVal'), rtol=0, atol=1e-12)
    np.testing.assert_allclose(1 / (1 + np.exp(-raw)), probs[:, 1], rtol=0, atol=1e-12)
    assert rows.risk_level[0] == ('Высокий' if probs[0, 1] >= .5 else
                                  'Средний' if probs[0, 1] >= .25 else 'Низкий')


def test_all_inputs_have_defaults_and_change_the_model_row():
    layout = whatif.render(2024)[0]
    fields = {c.id: c.value for c in layout._traverse() if hasattr(c, 'value')}
    assert fields == {'wi-' + k: v for k, v in sc.DEFAULTS.items()}
    assert set(sc.DEFAULTS) == set(data.PREDICTOR.meta['features']) == set(ALTERNATIVE)
    assert all(ALTERNATIVE[k] != v for k, v in sc.DEFAULTS.items())
    callbacks = app.app.server.test_client().get('/_dash-dependencies').get_json()
    callback = next(c for c in callbacks if 'wi-result.children' in c['output'])
    assert [i['id'] for i in callback['inputs']] == ['wi-' + key for key in sc.DEFAULTS]
    assert not callback['prevent_initial_call']
    for settings in (sc.DEFAULTS, ALTERNATIVE):
        inputs = [settings[key] for key in sc.DEFAULTS]
        content, link = app.update_scenario(*inputs, 'city', 2024)
        assert 'wi-shap' in body(content)
        table = exported(link)
        for key, value in settings.items():
            assert table.at[0, key] == value
        assert 'delta_pp' not in table and 'Исходный' not in body(content)


@pytest.mark.parametrize('recent,current', [(0, 0), (1, 0), (1, 1)])
@pytest.mark.parametrize('retraining', [0, 1])
def test_training_options(recent, current, retraining):
    settings = sc.DEFAULTS | {'pk_recent': recent, 'pk_this_year': current, 'retraining': retraining}
    assert sc.profile(settings) == settings


@pytest.mark.parametrize('higher,pedagogical', [(0, 0), (1, 0), (1, 1)])
def test_education_options(higher, pedagogical):
    settings = sc.DEFAULTS | {'edu_higher': higher, 'edu_pedagogical': pedagogical}
    assert sc.profile(settings) == settings


@pytest.mark.parametrize('change', [
    {'age': 15}, {'age': 89}, {'age': None}, {'age': 29.5},
    {sc.PED: -1}, {sc.OTHER: -1}, {sc.PED: None}, {sc.OTHER: None},
    {sc.PED: 16}, {sc.PED: 12, sc.OTHER: 4}, {sc.PED: 51, 'age': 60},
    {'n_subjects': 0}, {'n_subjects': 30}, {'n_parallels': 0}, {'n_parallels': 12},
    {'min_parallel': 0}, {'max_parallel': 12}, {'min_parallel': 10},
    {'n_parallels': 1}, {'n_parallels': 6}, {'max_parallel': 5},
    {'category_qual_cat': 'иная'}, {'class_manager': 2}, {'class_manager': True}, {'sex': -1},
    {'pk_this_year': 1}, {'edu_higher': 0}, {'pk_recent': '1'}, {'main_position_cat': 'x'},
    {'academic_degree_cat': 'x'}, {'id': 'x'}, {'district': 'x'},
])
def test_invalid_settings_clear_result_and_download(change, monkeypatch):
    monkeypatch.setattr(CatBoostClassifier, 'predict_proba', lambda *_: pytest.fail('Невалидный вход'))
    content, link = whatif.result(2024, sc.DEFAULTS | change)
    assert content.children and link is None and 'wi-shap' not in body(content)


def test_thresholds_and_positive_class():
    assert [mt.RISK_MID, mt.RISK_HIGH] == data.PREDICTOR.meta['dashboard_thresholds'] == [.25, .50]
    assert data.PREDICTOR.meta['positive_class'] == 1
    risks = mt.add_risk(pd.DataFrame({'prob_leave': [.24999, .25, .49999, .50, 1]}))
    assert risks.risk_level.tolist() == ['Низкий', 'Средний', 'Средний', 'Высокий', 'Высокий']


def test_high_risk():
    settings = sc.DEFAULTS | {'n_subjects': 1, 'n_parallels': 1, 'max_parallel': 5, 'class_manager': 0}
    rows, _ = sc.predict(data.PREDICTOR, settings)
    assert rows.prob_leave[0] > .5
    content, _ = whatif.result(2024, settings)
    assert 'Высокий риск' in body(content) and '65,39%' in body(content)


def test_reset_and_reuse_without_touching_forecast(monkeypatch):
    monkeypatch.setattr(CatBoostClassifier, 'load_model', lambda *_a, **_k: pytest.fail('Повторная загрузка'))
    frame, shap = data.DF.copy(), data.SHAP.contributions.copy()
    original = app.update_scenario(*sc.DEFAULTS.values(), 'director', 2024)
    changed = app.update_scenario(*DEMO.values(), 'director', 2024)
    assert '46,40%' in body(original) and '53,60%' in body(original)
    assert '18,71%' in body(changed) and '81,29%' in body(changed) and '46,40%' not in body(changed)
    reset = app.reset_scenario(1)
    assert reset == list(sc.DEFAULTS.values())
    assert body(app.update_scenario(*reset, 'director', 2024)) == body(original)
    pd.testing.assert_frame_equal(data.DF, frame)
    pd.testing.assert_frame_equal(data.SHAP.contributions, shap)


@pytest.mark.parametrize('role', ['city', 'district', 'director'])
def test_allowed_roles_and_download_are_independent_of_selection(role):
    args = (filters.EXTRA_DEFAULTS | {'f-subject': ['нет такого направления']}).values()
    layout = body(app.render('whatif', 2024, None, -1, role, *args))
    assert 'wi-reset' in layout and 'условном профиле' in layout
    assert 'конкретном сотруднике' in layout and 'эффективность кадровых мер' in layout
    content, link = app.update_scenario(*DEMO.values(), role, 2024)
    assert 'логарифм шансов' in body(content)
    trace = next(c for c in content[1].children if getattr(c, 'id', None) == 'wi-shap').figure.data[0]
    rows, values = sc.predict(data.PREDICTOR, DEMO)
    signed = values.iloc[0].rename(charts.FEATURE_LABELS)
    top = pd.concat([signed[signed > 0].nlargest(4), signed[signed < 0].nsmallest(4)])
    assert min(trace.x) < 0 < max(trace.x) and list(trace.y) == list(top.index)
    np.testing.assert_allclose(trace.x, top)
    assert link.download == 'whatif_2024.csv'
    table = exported(link)
    assert len(table) == 1 and table.profile[0] == 'Условный профиль' and table.forecast_year[0] == 2024
    assert set(table) == set(sc.DEFAULTS) | {'profile', 'forecast_year', 'prob_leave', 'prob_remain', 'risk_level'}
    pd.testing.assert_frame_equal(rows, table[list(rows)], check_dtype=False)


@pytest.mark.parametrize('role', ['teacher', 'university'])
def test_forbidden_role_cannot_use_stale_tab_or_callback(role):
    layout = app.render('whatif', 2024, None, app.DEFAULT_SCHOOL, role, *filters.EXTRA_DEFAULTS.values())
    assert 'wi-reset' not in body(layout)
    assert app.update_scenario(*DEMO.values(), role, 2024) == ([], None)


@pytest.mark.parametrize('year', [2022, 2023])
def test_history_has_no_scenario(year):
    assert 'выберите 2024' in body(whatif.render(year))
    assert whatif.result(year, DEMO)[1] is None


def test_missing_model(tmp_path, monkeypatch):
    _, status, _, predictor = data._prepare_forecast(data.DF.head(), tmp_path, explain=True)
    monkeypatch.setattr(data, 'PREDICTOR', predictor)
    monkeypatch.setattr(data, 'MODEL_STATUS', status)
    assert predictor is None and status in body(whatif.render(2024))
    content, link = whatif.result(2024, DEMO)
    assert status in body(content) and link is None


def test_prediction_failure(monkeypatch):
    monkeypatch.setattr(CatBoostClassifier, 'predict_proba', lambda *_: np.full((1, 2), np.nan))
    content, link = whatif.result(2024, DEMO)
    assert 'Не удалось рассчитать' in body(content) and link is None
    assert 'Низкий' not in body(content) and 'wi-shap' not in body(content)


def test_bad_shap_keeps_valid_probabilities(monkeypatch):
    monkeypatch.setattr(CatBoostClassifier, 'get_feature_importance',
                        lambda *_a, **_k: np.zeros((1, 19)))
    content, link = whatif.result(2024, DEMO)
    assert 'SHAP недоступно' in body(content) and 'wi-shap' not in body(content)
    assert '18,71%' in body(content) and link is not None
