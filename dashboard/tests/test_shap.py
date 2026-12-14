"""Проверка объяснений именно рабочей модели и их границ в Dash."""
import json

from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd
import pytest
from plotly.utils import PlotlyJSONEncoder

import app
import charts
import data
import explanations
import filters
from tabs import Selection, forecast


@pytest.fixture(scope='module')
def model():
    return CatBoostClassifier().load_model(str(data.MODEL_DIR / 'catboost_churn.cbm'))


@pytest.fixture(scope='module')
def meta():
    return json.loads((data.MODEL_DIR / 'metadata.json').read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def rows():
    return data.DF[data.DF.year == 2024]


def body(components):
    return json.dumps(components, cls=PlotlyJSONEncoder, ensure_ascii=False)


def test_full_forecast_reconstructs_raw_and_probability(model, meta, rows):
    values, base = explanations.shap_values(model, meta, rows)
    assert len(rows) == 17933 and values.shape == (17933, 18)
    assert list(values) == model.feature_names_ == meta['features']
    assert set(charts.FEATURE_LABELS) == set(values)
    assert np.unique(base).size == 1
    raw = base + values.sum(axis=1).to_numpy()
    x = rows[meta['features']]
    np.testing.assert_allclose(raw, model.predict(x, prediction_type='RawFormulaVal'), rtol=0, atol=1e-12)
    p = 1 / (1 + np.exp(-raw))
    positive = list(model.classes_).index(meta['positive_class'])
    np.testing.assert_allclose(p, model.predict_proba(x)[:, positive], rtol=0, atol=1e-12)
    np.testing.assert_allclose(p, rows.prob_leave, rtol=0, atol=1e-12)
    pd.testing.assert_series_equal(data.SHAP.importance, values.abs().mean())
    assert not np.allclose(data.SHAP.importance, values.mean().abs())


def test_categories_and_order_with_numeric_missing_values(model, meta, rows):
    sample = pd.concat([rows.head(12), rows[~rows.experience_valid]]).iloc[:, ::-1]
    assert sample.experience_age_pedagogic_clean.isna().any()
    cats = model.get_cat_feature_indices()
    assert [model.feature_names_[i] for i in cats] == meta['categorical_features']
    pool = Pool(sample[model.feature_names_], cat_features=cats)
    reference = model.get_feature_importance(pool, type='ShapValues')
    values, base = explanations.shap_values(model, meta, sample)
    np.testing.assert_allclose(values, reference[:, :-1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(base, reference[:, -1], rtol=0, atol=1e-12)


@pytest.mark.parametrize('role,district,school,extra', [
    ('city', None, None, {}),
    ('district', data.DISTRICTS[0], None, {'f-age': [25, 45], 'f-sex': 0}),
    ('director', app.SCHOOL_DISTRICT[app.DEFAULT_SCHOOL], app.DEFAULT_SCHOOL, {'f-class': 1}),
    ('city', None, None, {'f-risk': ['Высокий']}),
])
def test_filtered_means_match_direct_pool(model, role, district, school, extra):
    args = (filters.EXTRA_DEFAULTS | extra).values()
    sel = app._selection(2024, district, school, role, args)
    part = sel.unit.iloc[::-1].reset_index(drop=True)
    pool = Pool(part[model.feature_names_], cat_features=model.get_cat_feature_indices())
    expected = model.get_feature_importance(pool, type='ShapValues')[:, :-1].mean(axis=0)
    np.testing.assert_allclose(data.SHAP.group_mean(part), expected, rtol=0, atol=1e-12)
    result = body(app.render('forecast', 2024, district, school, role, *args))
    assert 'shap-global' in result and 'shap-group' in result
    assert '17 933' in result and f'{len(part):,}'.replace(',', ' ') + ' чел. после отбора' in result
    assert data.SHAP.version in result and 'логарифм шансов' in result
    assert part.id.iloc[0] not in result and 'prob_leave' not in result


def test_render_uses_cached_aggregates_only(monkeypatch, rows):
    def forbidden(*args, **kwargs):
        pytest.fail('Повторный расчёт SHAP при изменении фильтров')

    monkeypatch.setattr(CatBoostClassifier, 'get_feature_importance', forbidden)
    for part in (rows, rows[rows.prob_leave >= .5]):
        sel = Selection(part, 2024)
        grid, note = forecast._explanations(sel, len(part))
        left, right = [cell.children.children[-1].figure.data[0] for cell in grid.children]
        np.testing.assert_allclose(left.x, data.SHAP.importance.nlargest(8))
        signed = data.SHAP.group_mean(part).rename(charts.FEATURE_LABELS)
        np.testing.assert_allclose(right.x, signed.loc[list(right.y)])
        assert min(right.x) < 0 < max(right.x)
        assert set(left.y) | set(right.y) <= set(charts.FEATURE_LABELS.values())
        assert 'причиной ухода' in note.children
    csv = app.export_csv(1, 2024, None, None, 'city', *filters.EXTRA_DEFAULTS.values())
    assert 'shap' not in csv['content'].lower()


@pytest.mark.parametrize('n', [0, 1, 4])
def test_empty_and_small_groups(rows, n):
    part = rows.head(n)
    assert data.SHAP.group_mean(part) is None
    result = body(forecast.render(Selection(part, 2024)))
    assert ('Меньше пяти' if n else 'Нет наблюдений') in result
    assert 'shap-' not in result


def test_five_valid_predictions_and_key_checks(rows):
    part = rows.head(5)
    assert data.SHAP.group_mean(part) is not None
    assert data.SHAP.group_mean(part.assign(prob_leave=[.2] * 4 + [np.nan])) is None
    assert data.SHAP.group_mean(part.assign(id='unknown')) is None
    assert data.SHAP.group_mean(part.assign(id=['unknown', *part.id.iloc[1:]])) is None
    assert data.SHAP.group_mean(part.assign(year=2023)) is None


@pytest.mark.parametrize('year', [2022, 2023])
def test_history_has_no_shap(year):
    result = body(app.render('forecast', year, None, None, 'city', *filters.EXTRA_DEFAULTS.values()))
    assert 'прогноз не рассчитан' in result and 'shap-' not in result


@pytest.mark.parametrize('role', ['teacher', 'university'])
def test_stale_forecast_tab_is_inaccessible(role):
    result = body(app.render('forecast', 2024, None, app.DEFAULT_SCHOOL, role,
                             *filters.EXTRA_DEFAULTS.values()))
    assert 'SHAP' not in result and 'shap-' not in result


def test_no_model_no_explanation(tmp_path, monkeypatch, rows):
    frame, status, shap = data._load_forecast(rows.head(10), tmp_path, explain=True)
    assert shap is None and status and frame.prob_leave.isna().all()
    monkeypatch.setattr(data, 'MODEL_STATUS', status)
    result = body(forecast.render(Selection(frame, 2024)))
    assert status in result and 'shap-' not in result


def test_bad_shap_preserves_forecast(monkeypatch, rows):
    monkeypatch.setattr(CatBoostClassifier, 'get_feature_importance',
                        lambda self, pool, **kwargs: np.zeros((pool.num_row(), 19)))
    frame, status, shap = data._load_forecast(rows.head(10), data.MODEL_DIR, explain=True)
    assert status is None and shap is None
    pd.testing.assert_series_equal(frame.prob_leave, rows.head(10).prob_leave)
    monkeypatch.setattr(data, 'SHAP', None)
    result = body(forecast.render(Selection(frame, 2024)))
    assert 'Объяснение SHAP для этой группы недоступно' in result
    assert 'Ср. риск ухода' in result and 'shap-' not in result


def test_inconsistent_probability_rejected(model, meta, rows):
    with pytest.raises(ValueError, match='вероятностям'):
        explanations.explain_forecast(model, meta, rows.head(10).assign(prob_leave=0.0))
