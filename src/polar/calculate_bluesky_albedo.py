"""
Calculate daily polar blue-sky albedo from MCD43A3 or VIIRS mosaics.

The two-band mosaics contain black-sky and white-sky albedo. They and the
single-band CARRA2 or ERA5 diffuse fractions must share a grid and use uint16 with
scale 0.0001 and nodata 65535. Output uses the same scale and nodata:

    blue_sky = (1 - diffuse_fraction) * black_sky + diffuse_fraction * white_sky

Pixels masked in any input, or outside the physical range 0-1, become nodata.
For example:

    python calculate_bluesky_albedo.py --sensor MCD43A3 \
        --albedo-dir /path/to/mosaics --diffuse-dir /path/to/CARRA2 \
        --output-dir /path/to/bluesky
"""

import argparse
import glob
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import rasterio as rio
from tqdm import tqdm

from date_range import add_date_arguments, filter_dates, validate_date_range


SCALE = 0.0001
MAX_VALUE = 10000
NODATA = 65535
SENSORS = {
    "MCD43A3": ("MCD43A3_Albedo", "MCD43A3_BlueskyAlbedo"),
    "VJ143MA3": ("VIIRS_Albedo", "VJ143MA3_BlueskyAlbedo"),
    "VNP43MA3": ("VIIRS_Albedo", "VNP43MA3_BlueskyAlbedo"),
}


def files_by_date(directory, prefix):
    pattern = re.compile(rf"{re.escape(prefix)}_(\d{{8}})_500m\.tif")
    paths = sorted(glob.glob(os.path.join(directory, f"{prefix}_*_500m.tif")))
    result = {}
    for path in paths:
        match = pattern.fullmatch(os.path.basename(path))
        if match:
            date = match.group(1)
            if date in result:
                raise ValueError(f"Duplicate date {date} in {directory}")
            result[date] = path
    return result


def validate_input(src, count):
    if src.count != count or any(dtype != "uint16" for dtype in src.dtypes):
        raise ValueError(f"{src.name}: expected {count} uint16 band(s)")
    if src.nodata != NODATA or any(not np.isclose(scale, SCALE) for scale in src.scales):
        raise ValueError(f"{src.name}: expected scale {SCALE} and nodata {NODATA}")
    if any(offset != 0 for offset in src.offsets):
        raise ValueError(f"{src.name}: expected zero offsets")
    if src.crs is None:
        raise ValueError(f"{src.name}: missing CRS")


def process_date(date, albedo_path, diffuse_path, output_dir, prefix):
    out_path = os.path.join(output_dir, f"{prefix}_{date}_500m.tif")
    with rio.open(albedo_path) as albedo, rio.open(diffuse_path) as diffuse:
        validate_input(albedo, 2)
        validate_input(diffuse, 1)
        if (albedo.crs != diffuse.crs or albedo.transform != diffuse.transform
                or albedo.width != diffuse.width or albedo.height != diffuse.height):
            raise ValueError(f"Grids do not match: {albedo_path} and {diffuse_path}")

        profile = albedo.profile.copy()
        profile.update(count=1, dtype="uint16", nodata=NODATA, compress="lzw")
        fd, temp_path = tempfile.mkstemp(prefix=f".bluesky_{date}_", suffix=".tif",
                                         dir=output_dir)
        os.close(fd)
        try:
            with rio.open(temp_path, "w", **profile) as dst:
                for _, window in dst.block_windows(1):
                    bands = albedo.read((1, 2), window=window, masked=True)
                    fraction = diffuse.read(1, window=window, masked=True)
                    bsa, wsa = bands.data
                    f = fraction.data
                    valid = (~np.ma.getmaskarray(bands).any(axis=0)
                             & ~np.ma.getmaskarray(fraction)
                             & (bsa <= MAX_VALUE) & (wsa <= MAX_VALUE)
                             & (f <= MAX_VALUE))
                    output = np.full(f.shape, NODATA, dtype=np.uint16)
                    weight = f[valid].astype(np.float64) * SCALE
                    values = (1.0 - weight) * bsa[valid] + weight * wsa[valid]
                    output[valid] = np.rint(values).astype(np.uint16)
                    dst.write(output, 1, window=window)
                dst.scales = (SCALE,)
                dst.set_band_description(1, "blue_sky_albedo_shortwave")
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
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sensor", required=True, choices=SENSORS)
    parser.add_argument("--albedo-dir", required=True, help="Directory containing mosaics for the chosen sensor.")
    parser.add_argument("--diffuse-dir", required=True, help="Directory containing diffuse fractions.")
    parser.add_argument("--diffuse-source", choices=("CARRA2", "ERA5"), default="CARRA2",
                        help="Diffuse-fraction data source (default: CARRA2).")
    parser.add_argument("--output-dir", required=True, help="Directory for blue-sky albedo GeoTIFFs.")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--max-dates", type=positive_int, help="Process only the earliest N matched dates.")
    add_date_arguments(parser)
    args = parser.parse_args()
    validate_date_range(parser, args)

    albedo_prefix, output_prefix = SENSORS[args.sensor]
    albedo = files_by_date(args.albedo_dir, albedo_prefix)
    diffuse = files_by_date(args.diffuse_dir, f"{args.diffuse_source}_diffuse_fraction")
    dates = filter_dates(sorted(albedo.keys() & diffuse.keys()),
                         args.start_date, args.end_date)[:args.max_dates]
    print(f"Sensor: {args.sensor}; albedo files: {len(albedo)}; "
          f"diffuse files: {len(diffuse)}; matched dates to process: {len(dates)}")
    if not dates:
        parser.exit(1, "No matching albedo and diffuse fraction dates found.\n")
    os.makedirs(args.output_dir, exist_ok=True)

    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_date, date, albedo[date], diffuse[date],
                            args.output_dir, output_prefix): date
            for date in dates
        }
        with tqdm(total=len(futures), desc=f"Blue-sky albedo ({args.sensor})") as progress:
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    failed += 1
                    tqdm.write(f"Error processing {futures[future]}: {type(exc).__name__}: {exc}")
                progress.update(1)
    if failed:
        parser.exit(1, f"Failed to process {failed} date(s).\n")
    print(f"Processing complete. Wrote {len(dates)} daily GeoTIFFs.")


if __name__ == "__main__":
    main()
