# debug_features.py — inspect and export bands from output/features.nc
# Usage:
#   python debug_features.py --nc output/features.nc --outdir output/feat_dump
#
# Requires: xarray, rioxarray, rasterio

import argparse
from pathlib import Path
import xarray as xr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nc', required=True, help='Path to features NetCDF (e.g., output/features.nc)')
    ap.add_argument('--outdir', default='feat_dump', help='Folder to write per-band GeoTIFFs')
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    ds = xr.open_dataset(args.nc)

    # List bands
    print('Variables in NetCDF:', list(ds.data_vars))
    if len(ds.data_vars) == 0:
        print('⚠️ No feature bands found in the NetCDF. Re-run pipeline with at least one valid input (e.g., --tmi path.tif).')
        return

    # Export each band as a GeoTIFF
    for name, da in ds.data_vars.items():
        da = da.rio.write_crs(ds.rio.crs)
        da.rio.to_raster(outdir / f'{name}.tif')
        print('Wrote:', outdir / f'{name}.tif')

    print('Done. Open the written .tif files in QGIS to inspect.')

if __name__ == '__main__':
    main()
