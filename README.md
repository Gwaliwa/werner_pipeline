# GIS→AI Mineral Prospectivity Pipeline (Gawler-ready)

This repository contains a reproducible Python pipeline for building AI-driven mineral prospectivity maps.

## Structure
- `data/` → Place your input GIS files (faults, lineaments, lithology, deposits, TMI raster).
- `output/` → Generated outputs (GeoTIFF, PNG, CSV, model pickle).
- `src/pipeline.py` → Main Python pipeline.

## Quickstart
```bash
pip install -r requirements.txt

python src/pipeline.py \\
  --crs EPSG:3577 \\
  --bounds 133.5 -33.5 139.5 -28.0 \\
  --res 100 \\
  --faults data/faults.shp \\
  --lineaments data/lineaments.shp \\
  --lithology data/lithology.gpkg --lithology-field ROCK_GROUP \\
  --deposits data/deposits.gpkg --deposits-layer deposits \\
  --tmi data/TMI.tif \\
  --outdir output
```



### Using CSV deposits
If your deposits are in a CSV (e.g., columns `Latitude`, `Longitude` in WGS84), run:
```bash
python src/pipeline.py \      --crs EPSG:3577 \      --bounds 133.5 -33.5 139.5 -28.0 \      --res 100 \      --faults data/faults.shp \      --lineaments data/lineaments.shp \      --lithology data/lithology.gpkg --lithology-field ROCK_GROUP \      --deposits /path/to/All_Mines_and_Mineral_Deposits.csv \      --lat-field Latitude --lon-field Longitude --csv-crs EPSG:4326 \      --tmi data/TMI.tif \      --outdir output
```
