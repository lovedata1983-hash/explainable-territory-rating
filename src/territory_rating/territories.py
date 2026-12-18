"""Roll road sections up to territories: exposure-weighted features and crash counts."""
from __future__ import annotations

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import shapely

FREEWAYS = ('interstate', 'freeway')
SQ_METERS_PER_SQ_MILE = 1609.344 ** 2


def _pieces(segments: gpd.GeoDataFrame, step_miles: float) -> gpd.GeoDataFrame:
  """Cut each section into equal pieces of at most step_miles and keep the midpoint of each piece.

  A long section then counts in every territory it crosses, in proportion to its length there.
  """
  n = np.maximum(np.ceil(segments['length_miles'].to_numpy() / step_miles).astype(int), 1)
  row = np.repeat(np.arange(len(segments)), n)
  k = np.arange(len(row)) - np.repeat(np.cumsum(n) - n, n)
  points = shapely.line_interpolate_point(segments.geometry.to_numpy()[row], (k + 0.5) / n[row], normalized=True)
  part = segments.drop(columns='geometry').iloc[row].reset_index(drop=True)
  part['length_miles'] = part['length_miles'].to_numpy() / n[row]
  return gpd.GeoDataFrame(part, geometry=points, crs=segments.crs)


def _cells(points: gpd.GeoSeries, resolution: int) -> list[str]:
  return [h3.latlng_to_cell(y, x, resolution) for x, y in zip(points.x, points.y, strict=True)]


def territory_features(segments: gpd.GeoDataFrame, resolution: int = 7, zones: gpd.GeoDataFrame | None = None, key: str = 'h3',
                       min_vmt_per_day: float = 1000, step_miles: float = 0.05) -> pd.DataFrame:
  """One row per territory, with a neutral label and features weighted by vehicle-miles.

  Territories are H3 cells, or your own polygons when you pass zones and the name of their id column as key.
  Needs aadt (both directions together), length_miles, road_class and through_lanes per road section.

    vmt_per_day            vehicle-miles driven on the measured roads on an average day
    log_traffic            natural log of vehicle-miles per road mile, the average daily traffic of a mile of road
    freeway_share          share of vehicle-miles on interstates and other freeways
    principal_share        share of vehicle-miles on principal arterials
    wide_surface_share     share of vehicle-miles on surface streets with six or more through lanes
    road_density           measured road miles per square mile

  Territories with less than min_vmt_per_day are left out: an area with almost no measured road has no usable rate.
  """
  missing = {'aadt', 'length_miles', 'road_class', 'through_lanes'} - set(segments.columns)
  if missing:
    raise KeyError(f'segments need the columns {sorted(missing)}')
  part = _pieces(segments, step_miles)
  if zones is None:
    key = 'h3'
    part[key] = _cells(part.geometry.to_crs(4326), resolution)
    part = pd.DataFrame(part.drop(columns='geometry'))
  else:
    part = pd.DataFrame(gpd.sjoin(part.to_crs(zones.crs), zones[[key, 'geometry']], predicate='within').drop(columns='geometry'))
  part['vmt'] = part['aadt'] * part['length_miles']
  surface = ~part['road_class'].isin([*FREEWAYS, 'ramp'])
  part['freeway'] = part['vmt'].where(part['road_class'].isin(FREEWAYS), 0)
  part['principal'] = part['vmt'].where(part['road_class'] == 'principal arterial', 0)
  part['wide'] = part['vmt'].where(surface & (part['through_lanes'] >= 6), 0)
  g = part.groupby(key)[['length_miles', 'vmt', 'freeway', 'principal', 'wide']].sum()
  g = g[g['vmt'] >= min_vmt_per_day].sort_index()
  if zones is None:
    area = np.array([h3.cell_area(c, unit='km^2') for c in g.index]) * 1e6
  else:
    flat = zones.set_index(key).geometry
    area = flat.to_crs(flat.estimate_utm_crs()).area.groupby(level=0).sum().reindex(g.index).to_numpy()
  width = max(len(str(len(g))), 3)
  return pd.DataFrame({
    'territory': [f'T{i:0{width}d}' for i in range(1, len(g) + 1)],
    key: g.index,
    'vmt_per_day': g['vmt'].to_numpy(),
    'log_traffic': np.log(g['vmt'] / g['length_miles']).to_numpy(),
    'freeway_share': (g['freeway'] / g['vmt']).to_numpy(),
    'principal_share': (g['principal'] / g['vmt']).to_numpy(),
    'wide_surface_share': (g['wide'] / g['vmt']).to_numpy(),
    'road_density': g['length_miles'].to_numpy() / (area / SQ_METERS_PER_SQ_MILE),
  })


def add_crashes(territories: pd.DataFrame, crashes: gpd.GeoDataFrame, years: float, zones: gpd.GeoDataFrame | None = None, key: str = 'h3') -> pd.DataFrame:
  """Add crashes (a count) and exposure (hundred million vehicle-miles over the given number of years).

  Crashes without a position, or outside the territories in the table, are not counted.
  """
  placed = crashes[crashes.geometry.notna()]
  if zones is None:
    key = 'h3'
    where = pd.Series(_cells(placed.geometry.to_crs(4326), h3.get_resolution(territories[key].iloc[0])), dtype=object)
  else:
    where = gpd.sjoin(placed.to_crs(zones.crs), zones[[key, 'geometry']], predicate='within')[key]
  out = territories.copy()
  out['crashes'] = out[key].map(where.value_counts()).fillna(0).astype(int)
  out['exposure'] = out['vmt_per_day'] * 365.25 * years / 1e8
  return out
