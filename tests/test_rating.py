import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

import territory_rating as tr

MILE = 1609.344 / 111319.49  # one mile in degrees along the equator


def roads():
  # two miles of freeway over zones B and A, one mile of wide arterial in zone B
  lines = [LineString([(0, 0.001), (2 * MILE, 0.001)]), LineString([(0, 0.002), (MILE, 0.002)])]
  segments = gpd.GeoDataFrame({'aadt': [10000, 30000], 'length_miles': [2.0, 1.0], 'road_class': ['interstate', 'principal arterial'],
                               'through_lanes': [8, 6]}, geometry=lines, crs=4326)
  zones = gpd.GeoDataFrame({'zone': ['B', 'A']}, geometry=[box(0, 0, MILE, MILE), box(MILE, 0, 2 * MILE, MILE)], crs=4326)
  return segments, zones


def table(n=400, seed=1, noise=0.5):
  rng = np.random.default_rng(seed)
  t = pd.DataFrame({'log_traffic': rng.normal(9, 1, n), 'freeway_share': rng.uniform(0, 1, n), 'principal_share': rng.uniform(0, 1, n),
                    'wide_surface_share': rng.uniform(0, 0.5, n), 'road_density': rng.uniform(0, 10, n), 'exposure': rng.uniform(0.5, 20, n)})
  hidden = rng.gamma(1 / noise ** 2, noise ** 2, n) if noise else 1
  t['true_rate'] = np.exp(4 - 0.4 * t['log_traffic'] + 0.8 * t['principal_share']) * hidden
  t['crashes'] = rng.poisson(t['true_rate'] * t['exposure'])
  return t


def test_features_are_weighted_by_vehicle_miles():
  segments, zones = roads()
  t = tr.territory_features(segments, zones=zones, key='zone').set_index('zone')
  assert t['territory'].to_dict() == {'A': 'T001', 'B': 'T002'}
  assert t['vmt_per_day'].to_dict() == pytest.approx({'A': 10000, 'B': 40000})
  assert t['freeway_share'].to_dict() == pytest.approx({'A': 1, 'B': 0.25})
  assert t['principal_share']['B'] == t['wide_surface_share']['B'] == pytest.approx(0.75)
  assert t['log_traffic']['B'] == pytest.approx(np.log(20000))
  assert t['road_density'].to_dict() == pytest.approx({'A': 1, 'B': 2}, rel=0.01)


def test_h3_keeps_total_exposure_and_small_areas_are_left_out():
  segments, zones = roads()
  assert tr.territory_features(segments, 9, min_vmt_per_day=0)['vmt_per_day'].sum() == pytest.approx(50000)
  assert len(tr.territory_features(segments, zones=zones, key='zone', min_vmt_per_day=20000)) == 1


def test_crashes_and_exposure():
  segments, zones = roads()
  crashes = gpd.GeoDataFrame(geometry=[Point(MILE / 2, 0.003), Point(MILE / 3, 0.003), Point(50, 50), None], crs=4326)
  t = tr.add_crashes(tr.territory_features(segments, zones=zones, key='zone'), crashes, years=2, zones=zones, key='zone').set_index('zone')
  assert t['crashes'].to_dict() == {'A': 0, 'B': 2}
  assert t['exposure']['B'] == pytest.approx(40000 * 365.25 * 2 / 1e8)


def test_missing_column_is_an_error():
  with pytest.raises(KeyError):
    tr.territory_features(roads()[0].drop(columns='aadt'))


def test_glm_finds_the_effects_and_keeps_the_total():
  t = table(noise=0)
  model = tr.fit_glm(t)
  assert model.params['log_traffic'] == pytest.approx(-0.4, abs=0.05)
  assert model.params['principal_share'] == pytest.approx(0.8, abs=0.15)
  assert (tr.predict_glm(model, t) * t['exposure']).sum() == pytest.approx(t['crashes'].sum())


def test_factor_is_the_product_of_its_parts():
  t = table()
  out = tr.factor_table(tr.fit_glm(t), t)
  parts = out[['base_factor', *[f'x_{f}' for f in tr.FEATURES], 'own_record']]
  assert np.allclose(parts.prod(axis=1), out['factor'])


def test_boosted_parts_multiply_to_the_prediction():
  t = table()
  model = tr.fit_boosted(t)
  parts = tr.explain_boosted(model, t.head(20).copy(), background=50)
  assert np.allclose(parts.prod(axis=1), tr.predict_boosted(model, t.head(20)))


def test_a_feature_the_boosted_model_ignores_has_no_effect():
  t = table()
  t['road_density'] = 1.0
  assert np.allclose(tr.explain_boosted(tr.fit_boosted(t), t.head(10).copy(), background=20)['road_density'], 1)


def test_credibility_grows_with_expected_crashes_and_gets_closer_to_the_truth():
  t = table()
  rate = tr.predict_glm(tr.fit_glm(t), t)
  out = tr.add_credibility(t, rate)
  assert out['credibility'].between(0, 1).all()
  assert (out.sort_values('expected')['credibility'].diff().dropna() >= 0).all()
  assert np.abs(np.log(out['rate'] / t['true_rate'])).mean() < np.abs(np.log(rate / t['true_rate'])).mean()


def test_no_credibility_when_territories_do_not_differ():
  t = pd.DataFrame({'crashes': [5, 5], 'exposure': [1.0, 1.0]})
  assert tr.add_credibility(t, np.array([5.0, 5.0]))['credibility'].tolist() == [0, 0]


def test_deviance_is_zero_for_a_perfect_fit():
  assert tr.poisson_deviance([0, 3], [1e-12, 3]).sum() == pytest.approx(0, abs=1e-9)
  assert tr.poisson_deviance([2], [1])[0] == pytest.approx(2 * (2 * np.log(2) - 1))
