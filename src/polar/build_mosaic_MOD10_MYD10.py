"""
Build daily MOD10A1 or MYD10A1 Collection 6.1 snow-albedo mosaics.

The input is a directory of native HDF4 tiles. Snow_Albedo_Daily_Tile
contains albedo in percent (0-100); all other values are product flags.
No additional NDSI quality mask is applied to the snow-albedo layer.
Tiles are bilinearly reprojected to the selected polar ice-mask grid and
overlaps are averaged. Outputs are single-band uint16 GeoTIFFs with scale
0.0001 and nodata 65535.
"""

import argparse
import glob
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import rasterio as rio
from rasterio.warp import Resampling, reproject
from tqdm import tqdm

from build_mosaic_VIIRS_SR import OUTPUT_NODATA, REGIONS, read_mask
from date_range import add_date_arguments, filter_dates, validate_date_range


ALBEDO_NAME = "Snow_Albedo_Daily_Tile"
FILENAME_PATTERN = re.compile(
    r"^(MOD10A1|MYD10A1)\.A(\d{7})\.(h\d{2}v\d{2})\.061\.\d+\.hdf$",
    re.IGNORECASE,
)


def collect_daily_files(input_root, product):
    """Find Collection 6.1 granules for one product, grouped by date."""
    daily_files = {}
    seen_tiles = set()
    paths = sorted(glob.glob(os.path.join(input_root, "**", "*"), recursive=True))
    for path in paths:
        match = FILENAME_PATTERN.fullmatch(os.path.basename(path))
        if not match or match.group(1).upper() != product:
            continue
        julian_date, tile = match.group(2), match.group(3).lower()
        try:
            date = datetime.strptime(julian_date, "%Y%j")
        except ValueError as exc:
            raise ValueError(f"Invalid date in {path}") from exc
        if date.strftime("%Y%j") != julian_date:
            raise ValueError(f"Invalid date in {path}")
        key = (julian_date, tile)
        if key in seen_tiles:
            raise ValueError(f"Multiple {product} granules for {julian_date} {tile}")
        seen_tiles.add(key)
        daily_files.setdefault(date.strftime("%Y%m%d"), []).append(path)
    return daily_files


def read_albedo(path):
    """Read percent albedo, masking all flag values before scaling."""
    subdataset = f'HDF4_EOS:EOS_GRID:"{path}":MOD_Grid_Snow_500m:{ALBEDO_NAME}'
    with rio.open(subdataset) as src:
        if src.crs is None:
            raise ValueError(f"Missing CRS in {path}: {ALBEDO_NAME}")
        raw = src.read(1, masked=True)
        valid = ~np.ma.getmaskarray(raw) & (raw.data <= 100) & (raw.data >= 0)
        albedo = np.full(raw.shape, np.nan, dtype=np.float32)
        albedo[valid] = raw.data[valid].astype(np.float32) / 100.0
        return albedo, src.transform, src.crs


def process_single_date(date, daily_files, product, out_folder,
                        ice_mask, mask_transform, mask_crs, mask_shape):
    """Reproject and average one day's tiles, then write the masked mosaic."""
    total = np.zeros(mask_shape, dtype=np.float32)
    count = np.zeros(mask_shape, dtype=np.uint16)
    for path in daily_files:
        albedo, src_transform, src_crs = read_albedo(path)
        tile = np.full(mask_shape, np.nan, dtype=np.float32)
        reproject(
            source=albedo,
            destination=tile,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=np.nan,
            dst_transform=mask_transform,
            dst_crs=mask_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        valid = np.isfinite(tile) & ice_mask
        total[valid] += tile[valid]
        count[valid] += 1

    valid = count > 0
    output = np.full(mask_shape, OUTPUT_NODATA, dtype=np.uint16)
    output[valid] = np.rint(total[valid] / count[valid] * 10000).astype(np.uint16)
    out_path = os.path.join(out_folder, f"{product}_Albedo_{date}_500m.tif")
    fd, temp_path = tempfile.mkstemp(prefix=f".{product}_{date}_", suffix=".tif",
                                     dir=out_folder)
    os.close(fd)
    try:
        with rio.open(
            temp_path, "w", driver="GTiff", height=mask_shape[0],
            width=mask_shape[1], count=1, dtype=np.uint16, crs=mask_crs,
            transform=mask_transform, nodata=OUTPUT_NODATA, compress="lzw",
        ) as dst:
            dst.write(output, 1)
            dst.scales = (0.0001,)
            dst.set_band_description(1, "Snow_Albedo")
            dst.update_tags(PRODUCT=product, COLLECTION="061")
        os.replace(temp_path, out_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return out_path


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True, choices=list(REGIONS))
    parser.add_argument("--sensor", required=True, type=str.lower, choices=("mod", "myd"),
                        help="MOD (Terra) or MYD (Aqua).")
    parser.add_argument("--input-root", required=True, help="Directory containing 061 HDF tiles.")
    parser.add_argument("--output-root", required=True, help="Directory for daily mosaics.")
    parser.add_argument("--mask-path", help="Override the region's ice mask.")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--max-dates", type=positive_int)
    add_date_arguments(parser)
    args = parser.parse_args()
    validate_date_range(parser, args)

    product = f"{args.sensor.upper()}10A1"
    daily_files = collect_daily_files(args.input_root, product)
    if not daily_files:
        parser.exit(1, f"No {product} Collection 6.1 HDF tiles found in {args.input_root}\n")
    dates = filter_dates(sorted(daily_files), args.start_date, args.end_date)[:args.max_dates]
    region = REGIONS[args.region]
    ice_mask, transform, crs, shape = read_mask(
        args.mask_path or region["mask_path"], region["epsg"], region["ice_values"]
    )
    os.makedirs(args.output_root, exist_ok=True)
    print(f"Processing {len(dates)} {product} dates with {args.workers} workers...")
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_single_date, date, daily_files[date], product, args.output_root,
                ice_mask, transform, crs, shape,
            ): date
            for date in dates
        }
        with tqdm(total=len(futures), desc="Processing days") as progress:
            for future in as_completed(futures):
                date = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    failed += 1
                    tqdm.write(f"Error processing {date}: {type(exc).__name__}: {exc}")
                progress.update(1)
    if failed:
        parser.exit(1, f"Failed to process {failed} date(s).\n")
    print("Processing complete.")


if __name__ == "__main__":
    main()
