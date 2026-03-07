# GramChange: End-to-End Steps for Waterbody Change Monitoring

This repository now includes a runnable script: `gramchange_pipeline.py`.

## What is implemented
- Sentinel-2 L2A search via STAC API
- Scene-level cloud filter (`eo:cloud_cover < 30`)
- Pixel-level cloud/shadow masking using `SCL`
- Reflectance scaling (`DN / 10000`)
- Band normalization (z-score or robust min-max)
- Water segmentation (SAM-2 path + NDWI fallback)
- Change computation (loss, gain, net change, percent change, IoU, Dice)
- Raster + GeoJSON + JSON report outputs

## 1) Prepare environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Create AOI file
Save AOI polygon as `aoi.geojson` (Feature/FeatureCollection/Geometry supported).

## 3) Run pipeline
```bash
python gramchange_pipeline.py \
  --aoi aoi.geojson \
  --t1 2023-01-01/2023-03-31 \
  --t2 2024-01-01/2024-03-31 \
  --max-cloud 30 \
  --min-valid-ratio 0.70 \
  --norm zscore \
  --ndwi-threshold 0.1 \
  --out-dir outputs
```

Optional SAM-2 path:
```bash
python gramchange_pipeline.py ... --use-sam2
```

## 4) Output files
- `outputs/water_mask_t1.tif`
- `outputs/water_mask_t2.tif`
- `outputs/water_loss.tif`
- `outputs/water_gain.tif`
- `outputs/water_change.geojson`
- `outputs/metrics.json`

## 5) “Calculate change in waterbodies using - ?”
The script uses **binary mask differencing + area accounting**:
- `Loss = t1_water AND NOT t2_water`
- `Gain = NOT t1_water AND t2_water`
- `Net change (ha) = area_t2 - area_t1`
- `Percent change = (net / area_t1) * 100`
- Also computes IoU and Dice for overlap quality

## 6) Notes
- If SAM-2 is not installed/configured, the pipeline falls back to NDWI-based segmentation.
- To use full SAM-2 inference, replace the stub section in `segment_water_with_sam2_or_fallback` with your SAM-2 predictor call.
