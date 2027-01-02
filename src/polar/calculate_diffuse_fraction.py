"""
Calculate daily diffuse fractions from CARRA2 or ERA5 daily NetCDF files.

The fraction is (ssrd - direct) / ssrd, clipped to 0-1 where ssrd is
positive. Direct radiation is tidirswrf for CARRA2 and fdir for ERA5.
Daily sums are labeled by valid_time, and coordinates describe cell centers.
Results are bilinearly reprojected to the selected polar ice-mask grid and
saved as single-band uint16 GeoTIFFs with scale 0.0001 and nodata 65535.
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
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from tqdm import tqdm

from build_mosaic_VIIRS_SR import OUTPUT_NODATA, REGIONS, read_mask
from date_range import add_date_arguments, filter_dates, validate_date_range


def daily_dates(ds, time_dim="time"):
    """Validate the daily time axis and return YYYYMMDD date strings."""
    if "valid_time" not in ds or ds.valid_time.dims != (time_dim,):
        raise ValueError(f"Expected a one-dimensional valid_time coordinate on {time_dim}.")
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


def era5_grid(ds):
    """Return a north-up geographic grid and indices for its ordered coordinates."""
    for name in ("latitude", "longitude"):
        if name not in ds or ds[name].dims != (name,):
            raise ValueError(f"Expected a one-dimensional ERA5 {name} coordinate.")
    lat = np.asarray(ds.latitude.values, dtype=np.float64)
    lon = np.asarray(ds.longitude.values, dtype=np.float64)
    if (len(lat) < 2 or len(lon) < 2 or not np.isfinite(lat).all()
            or not np.isfinite(lon).all() or np.any(np.abs(lat) > 90)):
        raise ValueError("ERA5 requires finite latitude/longitude axes of at least two cells.")
    lon = (lon + 180) % 360 - 180
    lat_order = np.argsort(-lat)
    lon_order = np.argsort(lon)
    lat, lon = lat[lat_order], lon[lon_order]
    dy, dx = lat[0] - lat[1], lon[1] - lon[0]
    if (dy <= 0 or dx <= 0 or not np.allclose(np.diff(lat), -dy)
            or not np.allclose(np.diff(lon), dx)):
        raise ValueError("ERA5 coordinates must form a regularly spaced grid without duplicates.")
    periodic = np.isclose(dx * len(lon), 360)
    if periodic and len(lon) < 4:
        raise ValueError("A global ERA5 longitude grid requires at least four cells.")
    west = lon[0] - dx / 2
    return from_origin(west, lat[0] + dy / 2, dx, dy), lat_order, lon_order, periodic, lon


def validate_era5_variable(ds, name):
    if name not in ds or ds[name].dims != ("valid_time", "latitude", "longitude"):
        raise ValueError(f"Expected ERA5 {name} with dimensions (valid_time, latitude, longitude).")
    if not ds[name].attrs.get("units"):
        raise ValueError(f"ERA5 {name} must have specified units.")
    era5_grid(ds)
    return daily_dates(ds, "valid_time")


def diffuse_fraction(total, direct):
    valid = np.isfinite(total) & np.isfinite(direct) & (total > 0)
    result = np.full(total.shape, np.nan, dtype=np.float32)
    np.divide(total - direct, total, out=result, where=valid)
    return np.clip(result, 0, 1)


def process_file(paths, selected, source, output_root, ice_mask, transform, crs, shape):
    total_path, direct_path = paths
    with xr.open_dataset(total_path, decode_timedelta=True) as ds:
        with xr.open_dataset(direct_path, decode_timedelta=True) as direct_ds:
            if source == "CARRA2":
                validate_variables(ds)
                dates = daily_dates(ds)
                direct_dates = dates
                geolocation = source_geolocation(ds, crs)
                source_grid = {"src_geoloc_array": geolocation, "src_crs": crs}
            else:
                dates = validate_era5_variable(ds, "ssrd")
                direct_dates = validate_era5_variable(direct_ds, "fdir")
                if ds.ssrd.attrs["units"] != direct_ds.fdir.attrs["units"]:
                    raise ValueError("ERA5 ssrd and fdir must have matching units.")
                for name in ("latitude", "longitude"):
                    if not np.array_equal(ds[name].values, direct_ds[name].values):
                        raise ValueError(f"ERA5 {name} coordinates do not match in {paths}.")
                src_transform, lat_order, lon_order, periodic, lon = era5_grid(ds)
                source_grid = {"src_transform": src_transform, "src_crs": "EPSG:4326"}
            for index, direct_index, date in selected:
                if dates[index] != date or direct_dates[direct_index] != date:
                    raise ValueError(f"Time axis changed while processing {paths}")
                if (source == "ERA5"
                        and ds.valid_time.values[index] != direct_ds.valid_time.values[direct_index]):
                    raise ValueError(f"ERA5 valid_time values do not match for {date} in {paths}.")
                if source == "CARRA2":
                    total = ds["ssrd"].isel(time=index).values
                    direct = ds["tidirswrf"].isel(time=index).values
                else:
                    total = ds["ssrd"].isel(valid_time=index).values[np.ix_(lat_order, lon_order)]
                    direct = direct_ds["fdir"].isel(valid_time=direct_index).values[np.ix_(lat_order, lon_order)]
                fraction = diffuse_fraction(total, direct)
                wrap_split = np.searchsorted(lon, 0) if source == "ERA5" and periodic else None
                write_fraction(fraction, source_grid, wrap_split, source, date, paths, output_root,
                               ice_mask, transform, crs, shape)
    return len(selected)


def reproject_fraction(fraction, source_grid, wrap_split, transform, crs, shape):
    def warp(data, grid, destination):
        reproject(
            source=data, destination=destination, **grid, src_nodata=np.nan,
            dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    reprojected = np.full(shape, np.nan, dtype=np.float32)
    if wrap_split is None:
        warp(fraction, source_grid, reprojected)
        return reprojected

    # Keep each overlapping longitude tile narrower than a global raster:
    # GDAL's wrapping of a padded >360-degree raster shifts some source pixels.
    padded = np.concatenate((fraction[:, -1:], fraction, fraction[:, :1]), axis=1)
    split = wrap_split + 1
    west_grid = dict(source_grid)
    west_grid["src_transform"] = source_grid["src_transform"] * rio.Affine.translation(-1, 0)
    east_grid = dict(source_grid)
    east_grid["src_transform"] = source_grid["src_transform"] * rio.Affine.translation(split - 2, 0)
    warp(padded[:, :split + 1], west_grid, reprojected)
    east = np.full(shape, np.nan, dtype=np.float32)
    warp(padded[:, split - 1:], east_grid, east)

    latitude = -80 if crs.to_epsg() == 3031 else 80
    project = Transformer.from_crs(4326, crs, always_xy=True)
    pole_x, pole_y = project.transform(0, -90 if latitude < 0 else 90)
    zero_x, zero_y = project.transform(0, latitude)
    east_x, east_y = project.transform(90, latitude)
    zero_x, zero_y = zero_x - pole_x, zero_y - pole_y
    direction = np.sign((east_x - pole_x) * zero_y - (east_y - pole_y) * zero_x)
    cols = np.arange(shape[1], dtype=np.float64) + 0.5
    for start in range(0, shape[0], 512):
        rows = np.arange(start, min(start + 512, shape[0]), dtype=np.float64)[:, None] + 0.5
        x = transform.c + transform.a * cols + transform.b * rows - pole_x
        y = transform.f + transform.d * cols + transform.e * rows - pole_y
        eastern = direction * (x * zero_y - y * zero_x) >= 0
        np.copyto(reprojected[start:start + len(rows)], east[start:start + len(rows)], where=eastern)
    return reprojected


def write_fraction(fraction, source_grid, wrap_split, source, date, paths, output_root,
                   ice_mask, transform, crs, shape):
    reprojected = reproject_fraction(fraction, source_grid, wrap_split, transform, crs, shape)
    valid = np.isfinite(reprojected) & ice_mask
    output = np.full(shape, OUTPUT_NODATA, dtype=np.uint16)
    output[valid] = np.rint(
        np.clip(reprojected[valid], 0, 1) * 10000
    ).astype(np.uint16)
    out_path = os.path.join(output_root, f"{source}_diffuse_fraction_{date}_500m.tif")
    fd, temp_path = tempfile.mkstemp(
        prefix=f".{source}_{date}_", suffix=".tif", dir=output_root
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
            dst.update_tags(PRODUCT=source, SOURCE_FILE=os.path.basename(paths[0]),
                            DIRECT_SOURCE_FILE=os.path.basename(paths[1]))
        os.replace(temp_path, out_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def collect_entries(paths, source, start_date, end_date):
    variables = ("ssrd", "tidirswrf") if source == "CARRA2" else ("ssrd", "fdir")
    found = {name: {} for name in variables}
    for path in paths:
        with xr.open_dataset(path, decode_timedelta=True) as ds:
            if source == "CARRA2":
                validate_variables(ds)
                dates = daily_dates(ds)
                names = variables
            else:
                names = [name for name in variables if name in ds]
                if not names:
                    raise ValueError(f"No ERA5 ssrd or fdir variable in {path}.")
            for name in names:
                if source == "ERA5":
                    dates = validate_era5_variable(ds, name)
                for index, date in enumerate(dates):
                    if date in found[name]:
                        raise ValueError(f"Duplicate {name} date {date} in {found[name][date][0]} and {path}")
                    found[name][date] = (path, index)
    dates = filter_dates(sorted(found[variables[0]].keys() | found[variables[1]].keys()),
                         start_date, end_date)
    entries = []
    for date in dates:
        missing = [name for name in variables if date not in found[name]]
        if missing:
            raise ValueError(f"Missing {', '.join(missing)} for {date}.")
        total_path, index = found[variables[0]][date]
        direct_path, direct_index = found[variables[1]][date]
        entries.append((date, (total_path, direct_path), index, direct_index))
    return entries


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("CARRA2", "ERA5"), default="CARRA2",
                        help="Input data source (default: CARRA2).")
    parser.add_argument("--region", choices=list(REGIONS), default="arctic",
                        help="Output ice-mask region (default: arctic).")
    parser.add_argument("--input-root", required=True, help="Directory containing daily NetCDF files.")
    parser.add_argument("--output-root", required=True, help="Directory for daily GeoTIFFs.")
    parser.add_argument("--mask-path", help="Override the selected region's ice mask.")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--max-dates", type=positive_int, help="Process only the earliest N dates.")
    add_date_arguments(parser)
    args = parser.parse_args()
    validate_date_range(parser, args)

    paths = sorted(glob.glob(os.path.join(args.input_root, "**", "*.nc"), recursive=True))
    if not paths:
        parser.exit(1, f"No NetCDF files found in {args.input_root}\n")
    entries = collect_entries(paths, args.source, args.start_date, args.end_date)[:args.max_dates]
    if not entries:
        parser.exit(1, "No dates found in the selected date range.\n")
    files = {}
    for date, pair, index, direct_index in entries:
        files.setdefault(pair, []).append((index, direct_index, date))

    region = REGIONS[args.region]
    ice_mask, transform, crs, shape = read_mask(
        args.mask_path or region["mask_path"], region["epsg"], region["ice_values"]
    )
    os.makedirs(args.output_root, exist_ok=True)
    print(f"Processing {len(entries)} dates from {len(files)} file pair(s) with {args.workers} workers...")
    batches = []
    for pair, selected in files.items():
        batch_size = len(selected)
        if args.source == "ERA5":
            batch_size = (len(selected) + args.workers - 1) // args.workers
        batches.extend((pair, selected[i:i + batch_size])
                       for i in range(0, len(selected), batch_size))
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_file, path, selected, args.source, args.output_root,
                ice_mask, transform, crs, shape,
            ): path
            for path, selected in batches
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
