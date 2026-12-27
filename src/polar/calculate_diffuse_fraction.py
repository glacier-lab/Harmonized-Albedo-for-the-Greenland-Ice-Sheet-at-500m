"""
Calculate daily diffuse fractions from CARRA2 daily NetCDF files.

The fraction is (ssrd - tidirswrf) / ssrd, clipped to 0-1 where ssrd
is positive. CARRA2 daily sums are labeled by the date of valid_time.
The source latitude/longitude coordinates describe grid-cell centers.
Results are bilinearly reprojected to the Arctic ice-mask grid and saved as
single-band uint16 GeoTIFFs with scale 0.0001 and nodata 65535.
"""

import argparse
import glob
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import rasterio as rio
import xarray as xr
from pyproj import Transformer
from rasterio.warp import Resampling, reproject
from tqdm import tqdm

from build_mosaic_VIIRS_SR import OUTPUT_NODATA, REGIONS, read_mask
from date_range import add_date_arguments, filter_dates, validate_date_range


def daily_dates(ds):
    """Validate the daily time axis and return YYYYMMDD date strings."""
    if "valid_time" not in ds or ds.valid_time.dims != ("time",):
        raise ValueError("Expected a one-dimensional valid_time coordinate on time.")
    times = ds.valid_time.values
    if not np.issubdtype(times.dtype, np.datetime64) or np.isnat(times).any():
        raise ValueError("valid_time must contain valid decoded datetime values.")
    dates = [np.datetime_as_string(t, unit="D").replace("-", "") for t in times]
    if not dates or len(dates) != len(set(dates)) or dates != sorted(dates):
        raise ValueError("Expected a non-empty, ordered time axis with one value per day.")
    return dates


def validate_variables(ds):
    for name in ("ssrd", "tidirswrf"):
        if name not in ds or ds[name].dims != ("time", "y", "x"):
            raise ValueError(f"Expected {name} with dimensions (time, y, x).")
    units = ds["ssrd"].attrs.get("units")
    if not units or units != ds["tidirswrf"].attrs.get("units"):
        raise ValueError("ssrd and tidirswrf must have matching, specified units.")
    for name in ("longitude", "latitude"):
        if name not in ds or ds[name].dims != ("y", "x"):
            raise ValueError(f"Expected {name} with dimensions (y, x).")
    if ds.sizes["x"] < 2 or ds.sizes["y"] < 2:
        raise ValueError("CARRA2 geolocation requires at least two rows and columns.")


def centers_to_corners(centers):
    """Convert cell-center coordinates to GDAL's top-left-corner convention."""
    corners = np.empty_like(centers)
    corners[1:, 1:] = (
        centers[1:, 1:] + centers[:-1, 1:] + centers[1:, :-1] + centers[:-1, :-1]
    ) / 4
    corners[0, 1:] = (
        3 * (centers[0, 1:] + centers[0, :-1]) - centers[1, 1:] - centers[1, :-1]
    ) / 4
    corners[1:, 0] = (
        3 * (centers[1:, 0] + centers[:-1, 0]) - centers[1:, 1] - centers[:-1, 1]
    ) / 4
    corners[0, 0] = (9 * centers[0, 0] - 3 * centers[1, 0]
                     - 3 * centers[0, 1] + centers[1, 1]) / 4
    return corners


def source_geolocation(ds, target_crs):
    """Project center coordinates to the target CRS before building the geolocation grid."""
    longitude = np.asarray(ds["longitude"].values, dtype=np.float64)
    latitude = np.asarray(ds["latitude"].values, dtype=np.float64)
    if (not np.isfinite(longitude).all() or not np.isfinite(latitude).all()
            or np.any(np.abs(latitude) > 90)):
        raise ValueError("CARRA2 latitude/longitude coordinates are invalid.")
    x, y = Transformer.from_crs(4326, target_crs, always_xy=True).transform(
        longitude, latitude
    )
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("CARRA2 coordinates could not be projected to the mask CRS.")
    return centers_to_corners(x), centers_to_corners(y)


def diffuse_fraction(total, direct):
    valid = np.isfinite(total) & np.isfinite(direct) & (total > 0)
    result = np.full(total.shape, np.nan, dtype=np.float32)
    np.divide(total - direct, total, out=result, where=valid)
    return np.clip(result, 0, 1)


def process_file(path, selected, output_root, ice_mask, transform, crs, shape):
    with xr.open_dataset(path, decode_timedelta=True) as ds:
        validate_variables(ds)
        dates = daily_dates(ds)
        geolocation = source_geolocation(ds, crs)
        for index, date in selected:
            if dates[index] != date:
                raise ValueError(f"Time axis changed while processing {path}")
            total = ds["ssrd"].isel(time=index).values
            direct = ds["tidirswrf"].isel(time=index).values
            fraction = diffuse_fraction(total, direct)
            reprojected = np.full(shape, np.nan, dtype=np.float32)
            reproject(
                source=fraction, destination=reprojected,
                src_geoloc_array=geolocation, src_crs=crs, src_nodata=np.nan,
                dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            valid = np.isfinite(reprojected) & ice_mask
            output = np.full(shape, OUTPUT_NODATA, dtype=np.uint16)
            output[valid] = np.rint(
                np.clip(reprojected[valid], 0, 1) * 10000
            ).astype(np.uint16)
            out_path = os.path.join(output_root, f"CARRA2_diffuse_fraction_{date}_500m.tif")
            fd, temp_path = tempfile.mkstemp(
                prefix=f".CARRA2_{date}_", suffix=".tif", dir=output_root
            )
            os.close(fd)
            try:
                with rio.open(
                    temp_path, "w", driver="GTiff", height=shape[0], width=shape[1],
                    count=1, dtype=np.uint16, crs=crs, transform=transform,
                    nodata=OUTPUT_NODATA, compress="lzw",
                ) as dst:
                    dst.write(output, 1)
                    dst.scales = (0.0001,)
                    dst.set_band_description(1, "diffuse_fraction")
                    dst.update_tags(PRODUCT="CARRA2", SOURCE_FILE=os.path.basename(path))
                os.replace(temp_path, out_path)
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
    return len(selected)


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, help="Directory containing CARRA2 daily NetCDF files.")
    parser.add_argument("--output-root", required=True, help="Directory for daily GeoTIFFs.")
    parser.add_argument("--mask-path", help="Override the Arctic ice mask.")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--max-dates", type=positive_int, help="Process only the earliest N dates.")
    add_date_arguments(parser)
    args = parser.parse_args()
    validate_date_range(parser, args)

    paths = sorted(glob.glob(os.path.join(args.input_root, "**", "*.nc"), recursive=True))
    if not paths:
        parser.exit(1, f"No NetCDF files found in {args.input_root}\n")
    entries = []
    seen = {}
    for path in paths:
        with xr.open_dataset(path, decode_timedelta=True) as ds:
            validate_variables(ds)
            for index, date in enumerate(daily_dates(ds)):
                if date in seen:
                    raise ValueError(f"Duplicate date {date} in {seen[date]} and {path}")
                seen[date] = path
                entries.append((date, path, index))
    entries.sort()
    selected_dates = set(filter_dates((entry[0] for entry in entries), args.start_date, args.end_date))
    entries = [entry for entry in entries if entry[0] in selected_dates][:args.max_dates]
    files = {}
    for date, path, index in entries:
        files.setdefault(path, []).append((index, date))

    region = REGIONS["arctic"]
    ice_mask, transform, crs, shape = read_mask(
        args.mask_path or region["mask_path"], region["epsg"], region["ice_values"]
    )
    os.makedirs(args.output_root, exist_ok=True)
    print(f"Processing {len(entries)} dates from {len(files)} files with {args.workers} workers...")
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_file, path, selected, args.output_root,
                ice_mask, transform, crs, shape,
            ): path
            for path, selected in files.items()
        }
        with tqdm(total=len(futures), desc="Processing files") as progress:
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    failed += 1
                    tqdm.write(f"Error processing {futures[future]}: {type(exc).__name__}: {exc}")
                progress.update(1)
    if failed:
        parser.exit(1, f"Failed to process {failed} file(s).\n")
    print(f"Processing complete. Wrote {len(entries)} daily GeoTIFFs.")


if __name__ == "__main__":
    main()
