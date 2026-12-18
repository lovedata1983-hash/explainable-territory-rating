"""Readers for public US road data: HPMS traffic volumes and FARS fatal crashes.

Both come from the US Department of Transportation and are in the public domain.
"""
from __future__ import annotations

import io
import pathlib
import time
import zipfile

import geopandas as gpd
import pandas as pd
import requests

HPMS_URL = 'https://geo.dot.gov/server/rest/services/Hosted/HPMS_FULL_{state}_{year}/FeatureServer/0/query'
FARS_URL = 'https://static.nhtsa.gov/nhtsa/downloads/FARS/{year}/National/FARS{year}NationalCSV.zip'
HEADERS = {'User-Agent': 'explainable-territory-rating/0.1'}
HPMS_FIELDS = 'objectid,route_id,routename,begin_point,end_point,f_system,facility_type,through_lanes,aadt,speed_limit,county_id'
ROAD_CLASS = {1: 'interstate', 2: 'freeway', 3: 'principal arterial', 4: 'minor arterial', 5: 'major collector', 6: 'minor collector', 7: 'local'}


def _post(url: str, data: dict, tries: int = 4) -> dict:
  for attempt in range(tries):
    try:
      r = requests.post(url, data=data, headers=HEADERS, timeout=300)
      r.raise_for_status()
      body = r.json()
      if 'error' in body:
        raise ValueError(body['error'])
      return body
    except (requests.RequestException, ValueError):
      if attempt == tries - 1:
        raise
      time.sleep(5 * (attempt + 1))
  raise RuntimeError('not reached')


def load_hpms(state: str, county_fips: int, year: int = 2024, cache: str | pathlib.Path = 'data/raw') -> gpd.GeoDataFrame:
  """Road sections with AADT for one county, from FHWA's public HPMS service.

  state is the two-letter code ('CA'), county_fips the three-digit county code as a number (37 for Los Angeles).
  Returns one row per section: segment_id, route_id, road_class, through_lanes, speed_limit_mph, aadt
  (vehicles per day in both directions unless facility_type is 1, one-way), length_miles and geometry (EPSG:4326).
  """
  cache = pathlib.Path(cache)
  cache.mkdir(parents=True, exist_ok=True)
  path = cache / f'hpms_{state.lower()}_{county_fips:03d}_{year}.parquet'
  if not path.exists():
    url = HPMS_URL.format(state=state.upper(), year=year)
    ids = sorted(_post(url, {'where': f'county_id={county_fips} AND aadt>0', 'returnIdsOnly': 'true', 'f': 'json'})['objectIds'])
    features = []
    for i in range(0, len(ids), 1000):
      features += _post(url, {'objectIds': ','.join(map(str, ids[i:i + 1000])), 'outFields': HPMS_FIELDS, 'outSR': 4326, 'f': 'geojson'})['features']
    gdf = gpd.GeoDataFrame.from_features(features, crs='EPSG:4326')
    gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].to_parquet(path, compression='zstd')
  gdf = gpd.read_parquet(path)
  gdf['length_miles'] = gdf.to_crs(gdf.estimate_utm_crs()).length / 1609.344
  gdf['road_class'] = gdf['f_system'].map(ROAD_CLASS).mask(gdf['facility_type'] == 4, 'ramp')
  return gdf.rename(columns={'objectid': 'segment_id', 'speed_limit': 'speed_limit_mph'}).drop(columns=['f_system'])


def load_fars(years: list[int], state_fips: int, county_fips: int | None = None, cache: str | pathlib.Path = 'data/raw') -> gpd.GeoDataFrame:
  """Fatal crashes from NHTSA's Fatality Analysis Reporting System, one row per crash.

  Crashes without usable coordinates are kept with an empty geometry: count them before you drop them.
  """
  cache = pathlib.Path(cache)
  cache.mkdir(parents=True, exist_ok=True)
  frames = []
  for year in years:
    path = cache / f'FARS{year}NationalCSV.zip'
    if not path.exists():
      r = requests.get(FARS_URL.format(year=year), headers=HEADERS, timeout=600)
      r.raise_for_status()
      partial = path.with_suffix('.part')
      partial.write_bytes(r.content)
      partial.replace(path)
    with zipfile.ZipFile(path) as z:
      name = next(n for n in z.namelist() if n.lower().split('/')[-1] == 'accident.csv')
      # some years start with a byte order mark and some street names are not valid UTF-8
      df = pd.read_csv(io.BytesIO(z.read(name)), encoding='utf-8-sig', encoding_errors='replace', low_memory=False)
    df.columns = [c.upper() for c in df.columns]
    frames.append(df[['ST_CASE', 'STATE', 'COUNTY', 'YEAR', 'MONTH', 'DAY_WEEK', 'HOUR', 'FATALS', 'TWAY_ID', 'LATITUDE', 'LONGITUD']])
  df = pd.concat(frames, ignore_index=True)
  df = df[df['STATE'] == state_fips]
  if county_fips is not None:
    df = df[df['COUNTY'] == county_fips]
  # 77.7777, 88.8888 and 99.9999 (and their longitude twins) are FARS codes for unknown positions
  ok = df['LATITUDE'].between(15, 72) & df['LONGITUD'].between(-180, -60)
  geometry = gpd.points_from_xy(df['LONGITUD'].where(ok), df['LATITUDE'].where(ok))
  out = gpd.GeoDataFrame(df.rename(columns=str.lower).drop(columns=['latitude', 'longitud']), geometry=geometry, crs='EPSG:4326')
  out.loc[~ok, 'geometry'] = None
  return out.reset_index(drop=True)
