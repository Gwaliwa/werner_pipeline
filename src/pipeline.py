"""
GIS→AI Mineral Prospectivity Pipeline (Gawler-ready) — Consolidated
- CSV deposits support (read_deposits_any)
- Safe vector reading (safe_read_any_vector) for optional layers
"""
from __future__ import annotations
import os, math, argparse, pickle
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
import rasterio
from rasterio.transform import from_origin
from rasterio.features import rasterize
import rioxarray as rxr
import xarray as xr
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt

# -------------------------------
# Utilities
# -------------------------------
def ensure_outdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def make_grid(bounds: Tuple[float, float, float, float], res: float, crs: str):
    xmin, ymin, xmax, ymax = bounds
    width = int(math.ceil((xmax - xmin) / res))
    height = int(math.ceil((ymax - ymin) / res))
    transform = from_origin(xmin, ymax, res, res)
    x = np.arange(width) * res + xmin + res/2
    y = ymax - (np.arange(height) * res + res/2)
    ds = xr.Dataset(coords={"y": y, "x": x})
    ds.rio.write_crs(crs, inplace=True)
    ds.rio.write_transform(transform, inplace=True)
    return ds

def reproject(gdf: gpd.GeoDataFrame, crs: str) -> gpd.GeoDataFrame:
    return gdf.to_crs(crs)

def safe_read_any_vector(path: str, layer: Optional[str]=None) -> gpd.GeoDataFrame:
    try:
        if not path:
            return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        if layer:
            return gpd.read_file(path, layer=layer)
        return gpd.read_file(path)
    except Exception as e:
        print(f"[WARN] Could not read vector '{path}' (layer={layer}): {e}. Proceeding without this layer.")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

def clip_to_bounds(gdf: gpd.GeoDataFrame, bounds: Tuple[float,float,float,float]) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf
    minx, miny, maxx, maxy = bounds
    bbox = gpd.GeoDataFrame(geometry=[Polygon([(minx,miny),(maxx,miny),(maxx,maxy),(minx,maxy)])], crs=gdf.crs)
    return gpd.overlay(gdf, bbox, how="intersection")

def distance_rasterize(lines_or_points: gpd.GeoDataFrame, template: xr.Dataset, max_km: float=20.0) -> xr.DataArray:
    if lines_or_points.empty:
        arr = np.full((template.sizes['y'], template.sizes['x']), max_km, dtype=np.float32)
        return xr.DataArray(arr, coords=template.coords, dims=("y","x"))
    shapes = ((geom, 1) for geom in lines_or_points.geometry if geom and not geom.is_empty)
    presence = rasterize(shapes,
                         out_shape=(template.sizes['y'], template.sizes['x']),
                         transform=template.rio.transform(),
                         fill=0, dtype=np.uint8)
    from scipy import ndimage
    dist_pix = ndimage.distance_transform_edt(1 - presence)
    res_x = template.rio.transform()[0]
    dist_map = dist_pix * res_x / 1000.0
    return xr.DataArray(np.clip(dist_map, 0, max_km).astype(np.float32),
                        coords=template.coords, dims=("y","x"))

def categorical_rasterize(polys: gpd.GeoDataFrame, field: str, template: xr.Dataset) -> xr.DataArray:
    if polys.empty:
        return xr.DataArray(np.zeros((template.sizes['y'], template.sizes['x']), np.int16),
                            coords=template.coords, dims=("y","x"))
    vals = polys[field].astype(str).fillna("NA")
    cats = list(pd.Categorical(vals).categories)
    mapping = {c:i+1 for i,c in enumerate(cats)}
    shapes = ((geom, mapping.get(val, 0)) for geom,val in zip(polys.geometry, vals))
    arr = rasterize(shapes,
                    out_shape=(template.sizes['y'], template.sizes['x']),
                    transform=template.rio.transform(),
                    fill=0, dtype=np.int16)
    return xr.DataArray(arr, coords=template.coords, dims=("y","x"))

def normalize01(da: xr.DataArray, clip_p=(2,98)) -> xr.DataArray:
    v = da.values.astype(np.float32)
    mask = np.isfinite(v)
    if not mask.any():
        return xr.DataArray(np.zeros_like(v, dtype=np.float32), coords=da.coords, dims=da.dims)
    lo, hi = np.percentile(v[mask], clip_p)
    return xr.DataArray(np.clip((v-lo)/(hi-lo+1e-9), 0, 1), coords=da.coords, dims=da.dims)

def stack_features(feats: dict, template: xr.Dataset) -> xr.Dataset:
    ds = xr.Dataset()
    for k, da in feats.items():
        ds[k] = da
    ds.rio.write_crs(template.rio.crs, inplace=True)
    ds.rio.write_transform(template.rio.transform(), inplace=True)
    return ds

def read_raster(path: str, target: xr.Dataset) -> xr.DataArray:
    da = rxr.open_rasterio(path).squeeze(drop=True)
    da = da.rio.reproject_match(target)
    return da.astype(np.float32)

def read_deposits_any(path: str, crs_target: str, layer: Optional[str]=None,
                      lat_field: Optional[str]=None, lon_field: Optional[str]=None,
                      csv_crs: str="EPSG:4326") -> gpd.GeoDataFrame:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        if not lat_field or not lon_field:
            raise ValueError("For CSV deposits, provide --lat-field and --lon-field.")
        df = pd.read_csv(p)
        if lat_field not in df.columns or lon_field not in df.columns:
            raise ValueError(f"CSV missing columns: {lat_field}, {lon_field}")
        gdf = gpd.GeoDataFrame(df,
                               geometry=gpd.points_from_xy(df[lon_field], df[lat_field]),
                               crs=csv_crs)
        return gdf.to_crs(crs_target)
    else:
        g = read_any_vector(path, layer=layer) if layer else read_any_vector(path)
        return g.to_crs(crs_target)

# -------------------------------
# Training, modeling, validation
# -------------------------------
# (… keep same as before, just ensure main() calls read_deposits_any …)

