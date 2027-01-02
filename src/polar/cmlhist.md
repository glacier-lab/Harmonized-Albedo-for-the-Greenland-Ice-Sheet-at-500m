For Antarctica:

VIIRS Surface Reflectance (SR) data can be downloaded from NASA Earthdata using the following command:

python src/data_acquisition/nasa_earth_data_downloader.py   --short-name VJ209GA   --version 002   --start-date 2023-01-01   --end-date 2026-12-31   --bbox -180.0 -90.0 180.0 -60.0   --output-dir /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_SR/VJ209GA

python src/data_acquisition/nasa_earth_data_downloader.py   --short-name VJ109GA   --version 002   --start-date 2018-01-01   --end-date 2026-12-31   --bbox -180.0 -90.0 180.0 -60.0   --output-dir /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_SR/VJ109GA


VIIRS SR data preprocessing can be performed using the following command:
python src/polar/build_mosaic_VIIRS_SR.py \
  --region antarctica \
  --input-root /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_SR \
  --output-root /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_SR_mosaics \
  --products VJ209GA

python src/polar/apply_n2b_viirsSR.py \
  --region antarctica \
  --input-root /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_SR_mosaics \
  --output-root /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_SR_albedo \
  --workers 10

python src/polar/build_mosaic_VIIRS_SR.py \
  --region antarctica \
  --input-root /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_SR \
  --output-root /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_SR_mosaics \
  --products VJ109GA

python src/polar/apply_n2b_viirsSR.py \
  --region antarctica \
  --product VJ109GA \
  --input-root /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_SR_mosaics \
  --output-root /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_SR_albedo \
  --workers 10

VIIRS albedo data 
VNP43MA3	VJ143MA3	VJ243MA3

python src/data_acquisition/nasa_earth_data_downloader.py   --short-name VNP43MA3   --version 002   --start-date 2012-01-17   --end-date 2026-11-09   --bbox -180.0 -90.0 180.0 -60.0   --output-dir /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS/VNP43MA3

python src/data_acquisition/nasa_earth_data_downloader.py   --short-name VJ143MA3   --version 002   --start-date 2018-01-01   --end-date 2026-12-31   --bbox -180.0 -90.0 180.0 -60.0   --output-dir /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS/VJ143MA3

python src/data_acquisition/nasa_earth_data_downloader.py   --short-name VJ243MA3   --version 002   --start-date 2023-02-10   --end-date 2026-12-31   --bbox -180.0 -90.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS/VJ243MA3

python src/polar/build_mosaic_VIIRS.py \
  --region antarctica \
  --product VNP43MA3 \
  --input-root "/data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS" \
  --output-root "/data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_mosaics" \
  --workers 10 

python src/polar/build_mosaic_VIIRS.py \
  --region antarctica \
  --product VJ143MA3 \
  --input-root "/data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS" \
  --output-root "/data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_mosaics" \
  --workers 10 

python src/polar/build_mosaic_VIIRS.py \
  --region antarctica \
  --product VJ243MA3 \
  --input-root "/data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS" \
  --output-root "/data_3/shunan_2/AU/hsa500m/Antarctica/VIIRS_mosaics" \
  --workers 10 

MODIS data:
python src/data_acquisition/nasa_earth_data_downloader.py   --short-name MOD10A1   --version 61   --start-date 2000-02-24   --end-date 2026-12-31   --bbox -180.0 -90.0 180.0 -60.0   --output-dir /data_3/shunan_2/AU/hsa500m/Antarctica/MODIS/MOD10A1061
python src/data_acquisition/nasa_earth_data_downloader.py   --short-name MYD10A1   --version 61   --start-date 2002-07-04   --end-date 2026-12-31   --bbox -180.0 -90.0 180.0 -60.0   --output-dir /data_3/shunan_2/AU/hsa500m/Antarctica/MODIS/MYD10A1061
python src/data_acquisition/nasa_earth_data_downloader.py   --short-name MCD43A3   --version 061   --start-date 2000-01-01   --end-date 2026-12-31   --bbox -180.0 -90.0 180.0 -60.0   --output-dir /data_3/shunan_2/AU/hsa500m/Antarctica/MODIS/MCD43A3_061

python src/polar/build_mosaic_MOD10_MYD10.py --region antarctica --sensor mod \
  --input-root /data_3/shunan_2/AU/hsa500m/Antarctica/MODIS/MOD10A1061 \
  --output-root /data_3/shunan_2/AU/hsa500m/Antarctica/MODIS/MOD10A1061_mosaics \
  --workers 10
python src/polar/build_mosaic_MOD10_MYD10.py --region antarctica --sensor myd \
  --input-root /data_3/shunan_2/AU/hsa500m/Antarctica/MODIS/MYD10A1061 \
  --output-root /data_3/shunan_2/AU/hsa500m/Antarctica/MODIS/MYD10A1061_mosaics \
  --workers 10
python src/polar/build_mosaic_MCD43A3.py \
  --region antarctica \
  --input-root /data_3/shunan_2/AU/hsa500m/Antarctica/MODIS/MCD43A3_061 \
  --output-root /data_3/shunan_2/AU/hsa500m/Antarctica/MODIS/MCD43A3_061_mosaics \
  --workers 10

For Arctic:

VIIRS Surface Reflectance (SR) data can be downloaded from NASA Earthdata using the following command:

python src/data_acquisition/nasa_earth_data_downloader.py   --short-name VJ209GA   --version 002   --start-date 2023-01-01   --end-date 2026-12-31   --bbox -180.0 60.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR/VJ209GA

python src/data_acquisition/nasa_earth_data_downloader.py   --short-name VJ109GA   --version 002   --start-date 2018-01-01   --end-date 2026-12-31   --bbox -180.0 60.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR/VJ109GA


VIIRS SR data preprocessing can be performed using the following command:
python src/polar/build_mosaic_VIIRS_SR.py \
  --region arctic \
  --input-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR \
  --output-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR_mosaics \
  --products VJ209GA 

python src/polar/apply_n2b_viirsSR.py \
  --region arctic \
  --input-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR_mosaics \
  --output-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR_albedo \
  --workers 10

python src/polar/build_mosaic_VIIRS_SR.py \
  --region arctic \
  --input-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR \
  --output-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR_mosaics \
  --products VJ109GA

python src/polar/apply_n2b_viirsSR.py \
  --region arctic \
  --product VJ109GA \
  --input-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR_mosaics \
  --output-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR_albedo \
  --workers 10

python src/polar/build_mosaic_VIIRS_SR.py \
  --region arctic \
  --input-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR \
  --output-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR_mosaics \
  --products VNP09GA

python src/polar/apply_n2b_viirsSR.py \
  --region arctic \
  --product VNP09GA \
  --input-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR_mosaics \
  --output-root /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_SR_albedo \
  --workers 10

VIIRS albedo data 
VNP43MA3	VJ143MA3	VJ243MA3

python src/data_acquisition/nasa_earth_data_downloader.py   --short-name VNP43MA3   --version 002   --start-date 2012-01-17   --end-date 2026-11-09   --bbox -180.0 60.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS/VNP43MA3

python src/data_acquisition/nasa_earth_data_downloader.py   --short-name VJ143MA3   --version 002   --start-date 2018-01-01   --end-date 2026-12-31   --bbox -180.0 60.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS/VJ143MA3

python src/data_acquisition/nasa_earth_data_downloader.py   --short-name VJ243MA3   --version 002   --start-date 2023-02-10   --end-date 2026-12-31   --bbox -180.0 60.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Arctic/VIIRS/VJ243MA3

python src/polar/build_mosaic_VIIRS.py \
  --region arctic \
  --product VNP43MA3 \
  --input-root "/data_3/shunan_2/AU/hsa500m/Arctic/VIIRS" \
  --output-root "/data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_mosaics" \
  --workers 10 

python src/polar/build_mosaic_VIIRS.py \
  --region arctic \
  --product VJ143MA3 \
  --input-root "/data_3/shunan_2/AU/hsa500m/Arctic/VIIRS" \
  --output-root "/data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_mosaics" \
  --workers 10 

python src/polar/build_mosaic_VIIRS.py \
  --region arctic \
  --product VJ243MA3 \
  --input-root "/data_3/shunan_2/AU/hsa500m/Arctic/VIIRS" \
  --output-root "/data_3/shunan_2/AU/hsa500m/Arctic/VIIRS_mosaics" \
  --workers 10 
<!-- python src/polar/build_mosaic_VIIRS.py \
  --region arctic \
  --product VNP43MA3 \
  --input-root "/path/to/input" \
  --output-root "/path/to/output" \
  --workers 10 \
  --start-date 2024-01-01 \
  --end-date 2024-01-31 -->

MODIS data:
python src/data_acquisition/nasa_earth_data_downloader.py   --short-name MOD10A1   --version 61   --start-date 2000-02-24   --end-date 2026-12-31   --bbox -180.0 60.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MOD10A1061
python src/data_acquisition/nasa_earth_data_downloader.py   --short-name MYD10A1   --version 61   --start-date 2002-07-04   --end-date 2026-12-31   --bbox -180.0 60.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MYD10A1061
python src/data_acquisition/nasa_earth_data_downloader.py   --short-name MCD43A3   --version 061   --start-date 2000-01-01   --end-date 2026-12-31   --bbox -180.0 60.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MCD43A3_061


python src/polar/build_mosaic_MOD10_MYD10.py --region arctic --sensor mod \
  --input-root /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MOD10A1061 \
  --output-root /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MOD10A1061_mosaics \
  --workers 10
python src/polar/build_mosaic_MOD10_MYD10.py --region arctic --sensor myd \
  --input-root /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MYD10A1061 \
  --output-root /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MYD10A1061_mosaics \
  --workers 10
python src/polar/build_mosaic_MCD43A3.py \
  --region arctic \
  --input-root /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MCD43A3_061 \
  --output-root /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MCD43A3_061_mosaics \
  --workers 10


python src/polar/calculate_diffuse_fraction.py \
  --source CARRA2 --region arctic \
  --input-root /data_3/shunan_2/AU/hsa500m/Arctic/CARRA2/CARRA2_diffuse_fraction \
  --output-root /data_3/shunan_2/AU/hsa500m/Arctic/CARRA2/CARRA2_diffuse_fraction_geotiff \
  --workers 10

ERA5 daily-sum NetCDFs must contain `ssrd` and `fdir` on matching regular
latitude/longitude grids; the variables may be in separate files. Dates are
inclusive and refer to the NetCDF `valid_time` date.

python src/polar/calculate_diffuse_fraction.py \
  --source ERA5 --region antarctica \
  --input-root /data_3/shunan_2/AU/hsa500m/Antarctica/ERA5/diffuse_fraction_unzip \
  --output-root /data_3/shunan_2/AU/hsa500m/Antarctica/ERA5/diffuse_fraction_geotiff \
  --start-date 2010-06-01 --end-date 2010-06-30 --workers 10

Outputs use the selected region's ice-mask grid (EPSG:3413 for the Arctic,
EPSG:3031 for Antarctica), uint16 values scaled by 10000, and nodata 65535.
Use `--diffuse-source ERA5` with `calculate_bluesky_albedo.py` for ERA5 outputs.