"""Los Angeles County worked example: factors from fatal crashes 2020 to 2023, tested on 2024 and on areas left out of the fit.

  python scripts/los_angeles.py

Downloads about 170 MB into data/raw on the first run and writes the tables in results/.
"""
import pathlib
from itertools import product

import h3
import numpy as np
import pandas as pd

import territory_rating as tr

RESULTS = pathlib.Path(__file__).resolve().parents[1] / 'results'
RESULTS.mkdir(exist_ok=True)
TRAIN, TEST = [2020, 2021, 2022, 2023], 2024
GRID = [{'max_iter': i, 'max_leaf_nodes': n} for i, n in product([25, 50, 100, 200, 400, 800], [2, 4, 8])]


def deviance(table, rate):
  return tr.poisson_deviance(table['crashes'], rate * table['exposure']).sum()


def left_out(table, fit, folds):
  """Rate per territory from a model that saw no territory in the same area."""
  rate = np.empty(len(table))
  for f in np.unique(folds):
    rate[folds == f] = fit(table[folds != f])(table[folds == f])
  return rate


def flat(t):
  rate = t['crashes'].sum() / t['exposure'].sum()
  return lambda new: np.full(len(new), rate)


def glm(t):
  model = tr.fit_glm(t)
  return lambda new: tr.predict_glm(model, new)


def boosted(settings):
  def fit(t):
    model = tr.fit_boosted(t, **settings)
    return lambda new: tr.predict_boosted(model, new)
  return fit


segments = tr.load_hpms('CA', 37, 2024)
crashes = tr.load_fars([*TRAIN, TEST], state_fips=6, county_fips=37)
history, future = crashes[crashes['year'].isin(TRAIN)], crashes[crashes['year'] == TEST]
new_rows, test_rows = [], []
for resolution in (7, 6):
  features = tr.territory_features(segments, resolution)
  train = tr.add_crashes(features, history, years=len(TRAIN))
  test = tr.add_crashes(features, future, years=1)
  print(f'resolution {resolution}: {len(train)} territories, {train["crashes"].sum()} of {len(history)} crashes 2020 to 2023, {test["crashes"].sum()} of {len(future)} in 2024')

  # folds of whole areas: all territories in one H3 resolution 5 parent cell stay together
  area = np.array([h3.cell_to_parent(c, 5) for c in train['h3']])
  names = np.unique(area)
  fold_of = dict(zip(names, np.random.default_rng(0).permutation(len(names)) % 10, strict=True))
  folds = np.array([fold_of[a] for a in area])

  # the boosted settings are chosen on 2020 to 2023 only
  scores = {i: deviance(train, left_out(train, boosted(s), folds)) for i, s in enumerate(GRID)}
  best = GRID[min(scores, key=scores.get)]
  print('boosted settings', best)
  out_of_area = {'one county rate': left_out(train, flat, folds), 'GLM': left_out(train, glm, folds), 'boosted model': left_out(train, boosted(best), folds)}
  for name, rate in out_of_area.items():
    new_rows.append({'h3_resolution': resolution, 'territories': len(train), 'areas': len(names), 'model': name, 'deviance': deviance(train, rate)})

  glm_model, boosted_model = tr.fit_glm(train), tr.fit_boosted(train, **best)
  county = train['crashes'].sum() / train['exposure'].sum()
  rates = {'one county rate': np.full(len(train), county), 'GLM': tr.predict_glm(glm_model, train), 'boosted model': tr.predict_boosted(boosted_model, train)}
  with_record = {name: tr.add_credibility(train, rate) for name, rate in rates.items()}
  rates |= {f'{name} + own record': t['rate'].to_numpy() for name, t in with_record.items()}
  y = test['crashes'].to_numpy()
  losses = {}
  for name, rate in rates.items():
    mu = rate * test['exposure'].to_numpy()
    mu = mu * y.sum() / mu.sum()  # same county total, so only the split over territories is compared
    losses[name] = tr.poisson_deviance(y, mu)
    base = name.removesuffix(' + own record')
    test_rows.append({'h3_resolution': resolution, 'territories': len(test), 'crashes_2024': int(y.sum()), 'method': name, 'deviance_2024': losses[name].sum(),
                      'squared_error_2024': ((y - mu) ** 2).sum(), 'median_credibility': with_record[base]['credibility'].median() if name != base else np.nan})
  # 95% interval of the difference with the GLM + own record, from resampling territories
  draws = np.random.default_rng(0).integers(0, len(y), size=(4000, len(y)))
  for row in test_rows[-len(rates):]:
    diff = (losses[row['method']] - losses['GLM + own record'])[draws].sum(axis=1)
    row['minus_glm_own_record_low'], row['minus_glm_own_record_high'] = np.quantile(diff, [0.025, 0.975])

  if resolution == 7:
    coefficients = pd.DataFrame({'coefficient': glm_model.params, 'standard_error': glm_model.bse, 'low_95': glm_model.conf_int()[0], 'high_95': glm_model.conf_int()[1]})
    coefficients['dispersion'] = glm_model.scale
    coefficients.round(4).to_csv(RESULTS / 'la_glm_coefficients.csv', index_label='term')
    print(coefficients.round(3).to_string())

    parts, boosted_parts = tr.explain_glm(glm_model, train), tr.explain_boosted(boosted_model, train)
    assert np.allclose(parts.prod(axis=1), rates['GLM']) and np.allclose(boosted_parts.prod(axis=1), rates['boosted model'])
    table = tr.factor_table(glm_model, train)
    assert np.allclose(table['factor'] * county, rates['GLM + own record'])
    table['glm_factor_without_record'] = rates['GLM'] / county
    table['boosted_base_factor'] = boosted_parts['base'] / county
    for f in tr.FEATURES:
      table[f'boosted_x_{f}'] = boosted_parts[f]
    table['boosted_factor_without_record'] = rates['boosted model'] / county
    table.round(5).to_csv(RESULTS / 'la_territory_factors.csv', index=False)

    weight = train['exposure'] / train['exposure'].sum()
    drivers = pd.DataFrame({'glm': np.exp((np.log(parts[tr.FEATURES]).abs().mul(weight, axis=0)).sum()),
                            'boosted': np.exp((np.log(boosted_parts[tr.FEATURES]).abs().mul(weight, axis=0)).sum()),
                            'correlation': [np.corrcoef(np.log(parts[f]), np.log(boosted_parts[f]))[0, 1] for f in tr.FEATURES]})
    drivers.round(3).to_csv(RESULTS / 'la_drivers.csv', index_label='feature')
    print(drivers.round(3).to_string())
    # territories where freeways carry more than half of the traffic: the two models pull in opposite directions
    mostly = train['freeway_share'] > 0.5
    freeway = pd.DataFrame([{'territories_over_half_freeway': mostly.sum(), 'glm_average_multiplier': parts.loc[mostly, 'freeway_share'].mean(),
                             'boosted_average_multiplier': boosted_parts.loc[mostly, 'freeway_share'].mean(),
                             'correlation_freeway_share_log_traffic': train['freeway_share'].corr(train['log_traffic'])}])
    freeway.round(3).to_csv(RESULTS / 'la_freeway_effect.csv', index=False)
    print(freeway.round(3).to_string(index=False))
    ratio = rates['boosted model'] / rates['GLM']
    print('share of vehicle-miles where boosted and GLM rates are within 25%:', round(weight[(ratio > 0.8) & (ratio < 1.25)].sum(), 3))
    print('factor quantiles', table['factor'].quantile([0, .05, .5, .95, 1]).round(2).to_dict())

pd.DataFrame(new_rows).round(1).to_csv(RESULTS / 'la_new_areas.csv', index=False)
pd.DataFrame(test_rows).round(3).to_csv(RESULTS / 'la_holdout_2024.csv', index=False)
print(pd.DataFrame(new_rows).round(1).to_string(index=False))
print(pd.DataFrame(test_rows).round(2).to_string(index=False))
