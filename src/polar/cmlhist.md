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

MODIS data:
python src/data_acquisition/nasa_earth_data_downloader.py   --short-name MOD10A1   --version 61   --start-date 2000-02-24   --end-date 2026-12-31   --bbox -180.0 60.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MOD10A1061
python src/data_acquisition/nasa_earth_data_downloader.py   --short-name MYD10A1   --version 61   --start-date 2002-07-04   --end-date 2026-12-31   --bbox -180.0 60.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MYD10A1061
python src/data_acquisition/nasa_earth_data_downloader.py   --short-name MCD43A3   --version 61   --start-date 2000-01-01   --end-date 2026-12-31   --bbox -180.0 60.0 180.0 90.0   --output-dir /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MCD43A3_061


python src/polar/build_mosaic_MOD10_MYD10.py --region arctic --sensor mod \
  --input-root /data_3/shunan_2/AU/hsa500m/Arctic/MODIS/MOD10A1061 \
  --output-root /path/to/output