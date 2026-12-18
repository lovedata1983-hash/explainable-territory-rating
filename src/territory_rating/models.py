"""Crash rate models per territory. Every prediction is a rate per 100 million vehicle-miles."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ['log_traffic', 'freeway_share', 'principal_share', 'wide_surface_share', 'road_density']


def fit_glm(table: pd.DataFrame, features: list[str] = FEATURES):
  """Poisson GLM with a log link and log exposure as the offset.

  Standard errors are scaled by the Pearson dispersion, because crash counts vary more than a Poisson model assumes.
  """
  x = sm.add_constant(table[features], has_constant='add')
  return sm.GLM(table['crashes'], x, family=sm.families.Poisson(), offset=np.log(table['exposure'])).fit(scale='X2')


def predict_glm(model, table: pd.DataFrame) -> np.ndarray:
  beta = model.params
  return np.exp(beta['const'] + table[beta.index.drop('const')].to_numpy() @ beta.drop('const').to_numpy())


def fit_boosted(table: pd.DataFrame, features: list[str] = FEATURES, **settings) -> HistGradientBoostingRegressor:
  """Gradient boosted trees with Poisson loss. Rates weighted by exposure give the same fit as counts with an offset."""
  settings = {'max_iter': 100, 'learning_rate': 0.05, 'max_leaf_nodes': 4, 'min_samples_leaf': 40, 'l2_regularization': 1.0} | settings
  model = HistGradientBoostingRegressor(loss='poisson', early_stopping=False, random_state=0, **settings)
  return model.fit(table[features], table['crashes'] / table['exposure'], sample_weight=table['exposure'])


def predict_boosted(model, table: pd.DataFrame) -> np.ndarray:
  return model.predict(table[list(model.feature_names_in_)])


def add_credibility(table: pd.DataFrame, model_rate: np.ndarray) -> pd.DataFrame:
  """Mix each territory's own record with the rate a model expects for it (Buhlmann-Straub on actual over expected).

    expected        crashes the model expects
    credibility     expected / (expected + K), between 0 and 1
    own_record      credibility * actual / expected + (1 - credibility), the multiplier from the territory's own record
    rate            model rate * own_record

  K is estimated from the data. It is infinite, and every credibility 0, when the territories differ from the model by
  no more than chance. Pass one constant rate as model_rate to get classic credibility toward the overall rate.
  """
  out = table.copy()
  mu = np.asarray(model_rate, dtype=float) * out['exposure'].to_numpy()
  if (mu <= 0).any():
    raise ValueError('every territory needs an expected count above zero')
  mu_total, count = mu.sum(), out['crashes'].to_numpy()
  ratio, mean = count / mu, count.sum() / mu_total
  # variance of the true ratios between territories, on top of Poisson noise (method of moments)
  between = ((mu * (ratio - mean) ** 2).sum() - (len(mu) - 1) * mean) / (mu_total - (mu ** 2).sum() / mu_total)
  z = mu / (mu + mean / between) if between > 0 else np.zeros(len(mu))
  out['expected'] = mu
  out['credibility'] = z
  out['own_record'] = z * ratio + (1 - z) * mean
  out['rate'] = np.asarray(model_rate) * out['own_record']
  return out


def poisson_deviance(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
  """Poisson deviance per territory. Lower is better. Add them up for the total."""
  actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
  log_part = np.where(actual > 0, actual * np.log(np.where(actual > 0, actual, 1) / expected), 0)
  return 2 * (log_part - (actual - expected))
