"""Break each territory factor into one multiplier per feature. The multipliers times the base give the factor exactly."""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from .models import add_credibility, predict_boosted, predict_glm


def explain_glm(model, table: pd.DataFrame) -> pd.DataFrame:
  """Multiplier per feature: exp(coefficient * (value - average value)), averages weighted by exposure.

  base is the rate of a territory with average features. base times the row's multipliers is the GLM rate.
  """
  beta = model.params.drop('const')
  average = np.average(table[beta.index], axis=0, weights=table['exposure'])
  out = np.exp((table[beta.index] - average) * beta)
  out.insert(0, 'base', float(np.exp(model.params['const'] + average @ beta)))
  return out


def factor_table(model, table: pd.DataFrame) -> pd.DataFrame:
  """The finished GLM factor per territory, relative to the overall rate, with everything that went into it.

  factor = base_factor * every x_ column * own_record
  """
  overall = table['crashes'].sum() / table['exposure'].sum()
  parts = explain_glm(model, table)
  out = add_credibility(table, predict_glm(model, table))
  out['base_factor'] = parts.pop('base') / overall
  out = out.join(parts.add_prefix('x_'))
  out['factor'] = out.pop('rate') / overall
  return out


def explain_boosted(model, table: pd.DataFrame, background: int = 200, seed: int = 0) -> pd.DataFrame:
  """The same table for the boosted model, from exact Shapley values on the log rate.

  The comparison group is a sample of territories drawn in proportion to exposure. Every subset of features is tried,
  so keep the number of features small (5 features are 32 subsets).
  """
  features = list(model.feature_names_in_)
  x = table[features].to_numpy()
  rows = np.random.default_rng(seed).choice(len(table), size=background, p=(table['exposure'] / table['exposure'].sum()).to_numpy())
  reference = x[rows]
  m = len(features)
  value = {}
  for size in range(m + 1):
    for subset in combinations(range(m), size):
      grid = np.tile(reference, (len(x), 1))
      for j in subset:
        grid[:, j] = np.repeat(x[:, j], background)
      value[subset] = np.log(predict_boosted(model, pd.DataFrame(grid, columns=features))).reshape(len(x), background).mean(axis=1)
  out = pd.DataFrame(index=table.index)
  out['base'] = np.exp(value[()])
  for j, name in enumerate(features):
    total = np.zeros(len(x))
    for subset in value:
      if j not in subset:
        weight = factorial(len(subset)) * factorial(m - len(subset) - 1) / factorial(m)
        total += weight * (value[tuple(sorted((*subset, j)))] - value[subset])
    out[name] = np.exp(total)
  return out
