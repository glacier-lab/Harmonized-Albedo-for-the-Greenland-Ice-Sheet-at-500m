# Harmonized Satellite Albedo for the Greenland Ice Sheet at 500m (HSA500m)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22300912.svg)](https://doi.org/10.5281/zenodo.22300912)

## Overview

This repository contains scripts to produce a harmonized, gap-filled albedo product for the Greenland Ice Sheet (GrIS) at 500m spatial resolution. The product harmonizes multiple satellite-based albedo datasets (MODIS: MOD10A1, MYD10A1, MCD43A3; VIIRS: VJ143MA3, VNP43MA3, VJ109GA, VJ209GA, and VNP09GA; SICE; and GCOM-C) and gapfilled by downscaled CARRA climate reanalysis data to create a seamless daily albedo time series. 


Note: This repository is part of a manuscript that is currently submitted for peer review. The scripts and data products are provided here for transparency and reproducibility. We welcome feedback and suggestions for improvement.

## Data Product Structure

The final product consists of **2-band GeoTIFF files** with the following specifications:

### File Format
- **Filename**: `hsa500m_gapfilled_YYYYMMDD.tif`
- **Spatial Resolution**: 500m
- **CRS**: EPSG:3413 (NSIDC Polar Stereographic North)
- **Data Type**: Float32 (0.0–1.0 range)
- **Compression**: LZW with predictor=3
- Albedo images are also available in NetCDF format with the same structure and metadata.

### Band 1: Harmonized Satellite Albedo (hsa500m_gapfilled)
- **Content**: Gap-filled surface albedo values
- **Range**: 0.0–1.0 
- **Sources**:
  - Satellite-derived albedo (when available)
  - Calibrated CARRA reanalysis (gap fill)
- **NoData**: NaN (non-ice areas)

### Band 2: QA (Scenario Map) 
- **Content**: Data source and quality indicator for each pixel
- **Values**:
  - **>0**: Scenario ID (satellite-calibrated pixels). Each unique scenario ID represents a specific combination of satellite sensors used for that pixel.
  - **0**: Filled with calibrated CARRA and pre-calibration CARRA albedo < 0.83
  - **−1**: Filled with calibrated CARRA and pre-calibration CARRA albedo ≥ 0.83 (high-albedo cap flag)
  - **NaN**: No valid source data available
  - **Note**: Scenario IDs are defined in [`stat/calibration_coefficients.csv`](stat/calibration_coefficients.csv) and correspond to specific sensor combinations and calibration coefficients. CARRA albedo data have a data cap so we can flag pixels where the original CARRA value exceeds the cap, indicating a higher uncertainty in the gap-filled value.

## Download Data From ERDA
[![hsa500m_geotiff](https://img.shields.io/badge/HSA500m-geotiff-blue)](https://anon.erda.au.dk/cgi-sid/ls.py?share_id=cB9iYORfqs)

🔗https://anon.erda.au.dk/cgi-sid/ls.py?share_id=cB9iYORfqs

[![hsa500m_netcdf](https://img.shields.io/badge/HSA500m-netcdf-blue)](https://anon.erda.au.dk/cgi-sid/ls.py?share_id=eUIOLTdUZR)

🔗https://anon.erda.au.dk/cgi-sid/ls.py?share_id=eUIOLTdUZR

[![hsa500m_preview](https://img.shields.io/badge/HSA500m-preview-blue)](https://anon.erda.au.dk/cgi-sid/ls.py?share_id=homDKceSWs)

🔗https://anon.erda.au.dk/cgi-sid/ls.py?share_id=homDKceSWs

Use [`src/erda/download_from_erda.py`](src/erda/download_from_erda.py) to list and download files from AU ERDA share link.

[![MCD43A3.061_bluesky](https://img.shields.io/badge/MCD43A3.061-bluesky-blue)](https://anon.erda.au.dk/cgi-sid/ls.py?share_id=hZYlpScSdd)
[![VNP43MA3_bluesky](https://img.shields.io/badge/VNP43MA3.061-bluesky-blue)](https://anon.erda.au.dk/cgi-sid/ls.py?share_id=CSwPBFpv1u)
[![VJ143MA3_bluesky](https://img.shields.io/badge/VJ143MA3.061-bluesky-blue)](https://anon.erda.au.dk/cgi-sid/ls.py?share_id=B4ShAjRJNC)

[![GCOM-C_Albedo](https://img.shields.io/badge/GCOMC_SR-Albedo-blue)](https://anon.erda.au.dk/cgi-sid/ls.py?share_id=HrUk38JXsL)
[![VIIRS_SR_albedo_VJ109GA](https://img.shields.io/badge/VJ109GA_SR-Albedo-blue)](https://anon.erda.au.dk/cgi-sid/ls.py?share_id=FE06NdTc16)
[![VIIRS_SR_albedo_VJ209GA](https://img.shields.io/badge/VJ209GA_SR-Albedo-blue)](https://anon.erda.au.dk/cgi-sid/ls.py?share_id=hW3HjsD51V)
[![VIIRS_SR_albedo_VNP09GA](https://img.shields.io/badge/VNP09GA_SR-Albedo-blue)](https://anon.erda.au.dk/cgi-sid/ls.py?share_id=CAmcmQlPlF)
[![CARRA500m_geotiff](https://img.shields.io/badge/CARRA500m-geotiff-blue)](https://anon.erda.au.dk/cgi-sid/ls.py?share_id=AYp8IaLql5)


### Features
- Interactive prompts for listing URL, output folder, dry-run, overwrite, and file limit
- Optional non-interactive mode with command-line flags
- Per-file progress and download speed display during transfer

### Interactive Usage (recommended)
Run the script and answer prompts:

```bash
python src/erda/download_from_erda.py
```

Prompted options:
- Listing URL (ERDA `ls.py` link)
- Output directory
- Dry run (`y/n`, default: `n`)
- Overwrite existing files (`y/n`, default: `n`)
- Limit number of files (`none` for all)

### Non-interactive Usage
Example for a different share:

```bash
python src/erda/download_from_erda.py \
  --no-input \
  --listing-url "https://anon.erda.au.dk/cgi-sid/ls.py?share_id=cB9iYORfqs" \
  --output-dir data/erda_downloads \
  --limit 100
```

Dry-run example (list files without downloading):

```bash
python src/erda/download_from_erda.py \
  --no-input \
  --listing-url "https://anon.erda.au.dk/cgi-sid/ls.py?share_id=cB9iYORfqs" \
  --dry-run \
  --limit 10
```

## Processing Workflow

### [src/data_acquisition](src/data_acquisition) - Data acquisition scripts for downloading and preprocessing satellite albedo products and AWS data.

Following scripts are provided for data acquisition. Users can run these scripts to download the necessary datasets or obtain the data through alternative means if preferred.
- [src/data_acquisition/MODIS_downloader.js](src/data_acquisition/MODIS_downloader.js): **MOD10A1** and **MYD10A1** can be downloaded from Google Earth Engine to user's Goole Drive.
- [https://nasa.github.io/earthdata-download/](https://nasa.github.io/earthdata-download/): **MCD43A3**, **VJ143MA3**, and **VNP43MA3** datasets are available on NASA earthdata portal and can be batch downloaded with the officalt tool.
- [src/data_acquisition/SICE_downloader_single.py](src/data_acquisition/SICE_downloader_single.py): **SICE** can be downloaded from the GEUS Thredds using the script. It is set to download single file at a time.
- [src/data_acquisition/utokyo_downloader_single.py](src/data_acquisition/utokyo_downloader_single.py): Downscaled **CARRA** albedo data are processed at University of Tokyo. Users should request the corresponding author for creditionals to access the server.

Next part of data preprocessing workflow is to build mosaic of each satellite products and CARRA, and reproject them to the same CRS (EPSG:3413), spatial resoluiton (500m) and extent. All of the preprocessed satellite products and CARRA mosaics are masked by the PROMICE-2022 Ice Mask.
- [`src/data_acquisition/build_mosaic_MOD10_MYD10.py`](src/data_acquisition/build_mosaic_MOD10_MYD10.py)
- [`src/polar/build_mosaic_MOD10_MYD10.py`](src/polar/build_mosaic_MOD10_MYD10.py): Mosaic native MOD10A1/MYD10A1 Collection 6.1 HDF tiles for the Arctic or Antarctica. For example:
  ```bash
  python src/polar/build_mosaic_MOD10_MYD10.py --region arctic --sensor mod \
    --input-root /path/to/MOD10A1 --output-root /path/to/mosaics --workers 1
  ```
  Use `--sensor myd` for Aqua, `--region antarctica` for Antarctica, and `--mask-path` to override the regional mask. Inputs are grouped by date; rerunning replaces existing daily outputs, which is useful when additional tiles have been downloaded. A mosaic made during an ongoing download only includes tiles present when the script starts; rerun after the download finishes. Values 0–100 in `Snow_Albedo_Daily_Tile` are scaled from percent; product flags are masked before bilinear reprojection. No additional NDSI QA mask is applied. Overlapping tiles are averaged and masked to ice. The single-band GeoTIFFs use uint16, scale 0.0001, and nodata 65535. Collection 7 is not supported because it lacks the snow-albedo layer.
- [`src/polar/calculate_diffuse_fraction.py`](src/polar/calculate_diffuse_fraction.py): Calculate daily Arctic diffuse fractions from CARRA2 daily NetCDF files:
  ```bash
  python src/polar/calculate_diffuse_fraction.py \
    --input-root /path/to/CARRA2 --output-root /path/to/diffuse_fraction --workers 1
  ```
  Daily `ssrd` and `tidirswrf` radiation sums are used directly; output dates come from `valid_time` without shifting to the previous day. The fraction `(ssrd - tidirswrf) / ssrd` is masked where downward radiation is nonpositive, clipped to 0–1, bilinearly reprojected to the EPSG:3413 Arctic ice mask, and written as uint16 (scale 0.0001, nodata 65535). The downloaded NetCDF has no explicit geographic CRS; latitude/longitude coordinates are interpreted as EPSG:4326. Use `--mask-path` to override the ice mask or `--max-dates` to limit processing. Existing daily outputs are replaced when rerun. Wait for a NetCDF download to finish before processing it; incomplete files cause an error.
- [`src/data_acquisition/build_mosaic_MCD43A3.py`](src/data_acquisition/build_mosaic_MCD43A3.py)
- [`src/data_acquisition/build_mosaic_VIIRS.py`](src/data_acquisition/build_mosaic_VIIRS.py)
- [`src/data_acquisition/rebuild_SICE.py`](src/data_acquisition/rebuild_SICE.py)
- [`src/data_acquisition/build_mosaic_CARRA_MRI.py`](src/data_acquisition/build_mosaic_CARRA_MRI.py)

Unlike other albedo prducts, GCOM-C albedo is derived from surface reflectance products and requires an additional step to convert to albedo. The script for building GCOM-C mosaic also includes the conversion process.
- [`src/data_acquisition/build_mosaic_GCOMC_SR.py`](src/data_acquisition/build_mosaic_GCOMC_SR.py)
- [`src/data_acquisition/extract_from_GCOMC_SR.py`](src/data_acquisition/extract_from_GCOMC_SR.py): Extract SR values from PROMICE/GC-Net AWS statiions.
- [`src/data_acquisition/narrow2broadband_gcomcSR.py`](src/data_acquisition/narrow2broadband_gcomcSR.py): Develop and test the narrow-to-broadband conversion for GCOM-C SR products using PROMICE/GC-Net AWS data.
- [`src/data_acquisition/apply_n2b_gcomcsr.py`](src/data_acquisition/apply_n2b_gcomcsr.py): Apply the narrow-to-broadband conversion to the GCOM-C SR mosaic to produce the GCOM-C albedo mosaic.

### [src/data_production](src/data_production) - Main analysis scripts for point-to-pixel extraction, calibration coefficient calculation, and gapfilled product assembly.

-[`src/data_production/extract_point2pix.py`](src/data_production/extract_point2pix.py): Extracts satellite and CARRA albedo values at PROMICE/GC-Net AWS station locations, creating point-to-pixel datasets for calibration.
-[`src/data_production/calculate_calibration_coef.py`](src/data_production/calculate_calibration_coef.py): Calculates calibration coefficients for each unique sensor combination scenario using the point-to-pixel datasets. This is a critical step.

**Process**:
1. Generates all valid sensor combinations (accounts for orbital drift)
2. Splits data into 70% training / 30% test sets
3. Calculates validation metrics (R², RMSE, MAE, bias)
4. Creates calibration plots for visual inspection
5. Produces [`calibration_coefficients.csv`](stat\calibration_coefficients.csv) with:
   - Scenario IDs (unique sensor combinations)
   - Calibration coefficients (slope, intercept)
   - Validation metrics for both training and test datasets

**MODIS Orbital Drift Handling**:
- MOD10A1: Pre-2020 data combined; post-2020 treated annually
- MYD10A1: Pre-2021 data combined; post-2021 treated annually
- MCD43A3: Follows MOD10A1 timeline (drift starts 2020)

-[`src/data_production/build_carra_hsa_comparison.py`](src/data_production/build_carra_hsa_comparison.py): Once the calibration coefficients are calculated, this script applies the calibration the satllite albedo and produces the daily albedo mosatic. It then compares the HSA500m (with gaps) with the paired daily CARRA albedo. Paired pixels are converted into one-dimensional arrays, split into training (70%) and testing (30%) data, and saved as hdf5 files. 

-[`src/data_production/carra_calibration_coef.py`](src/data_production/carra_calibration_coef.py): This script uses the paired HSA500m-CARRA data to calculate the calibration coefficients for CARRA. 

-[`src/data_production/build_hsa500m_gapfilled.py`](src/data_production/build_hsa500m_gapfilled.py): Builds final 2-band gapfilled GeoTIFFs for each day.    

**Input**:
- Daily CARRA GeoTIFFs (base grid reference)
- Same-day satellite GeoTIFFs
- Calibration coefficients ([`calibration_coefficients.csv`](stat/calibration_coefficients.csv))

**Process**:
1. **Collect satellite data**: Gathers same-day files from all available sensors
2. **Compute satellite average**: Averages multi-sensor albedos at each pixel
3. **Match calibration**: Identifies applicable scenario based on available sensors
4. **Apply calibration**: Transforms satellite albedo using scenario-specific coefficients
5. **Fill gaps**: Uses calibrated CARRA to fill missing satellite data
6. **Mark scenario**: Assigns appropriate scenario flag based on data source and CARRA magnitude

### Point time series

[`src/analysis/HSA500m_time_series_point.py`](src/analysis/HSA500m_time_series_point.py)
extracts both HSA500m bands from every available daily GeoTIFF at selected AWS
locations, independently of the AWS observation period. Before running it,
configure `AWS_PATH`, `INPUT_DIR`, `OUTPUT_DIR`, `STATIONS`, `COORDINATE_YEAR`,
and `MONTHS` at the top of the script. `COORDINATE_YEAR = None` uses the latest
coordinate record for each station; a specified year selects that year's fixed
location for every station and must exist for all of them. The same coordinates
are used for the entire product, including years outside the station's records.

Add station names to `STATIONS`, for example `("NEM", "KAN_M")`, to add panels
to both figures. The script writes one CSV per station with one row per available
raster, a full time-series plot, and yearly boxplots of daily albedo for the
selected calendar months. Each panel is labeled with a letter and station name.
The albedo plots show the range 0.2–0.95; values outside that range remain in
the CSV.
For example, set `MONTHS = (6, 7, 8)` to select JJA. Months spanning a year boundary
are still grouped by calendar year. The plots are saved as PNG and PDF; missing
daily rasters appear as gaps in the time-series plot.

Below each station's boxplot, annual anomaly bars show the selected-month mean
for each year minus the mean of all available annual means for that station.
Blue bars indicate positive anomalies and red bars negative anomalies. The
accompanying CSV records each annual mean, anomaly, and count of valid daily
values. All available days contribute equally to each year's mean, and each
available year contributes equally to the reference; incomplete years are
included and may affect the comparison.
