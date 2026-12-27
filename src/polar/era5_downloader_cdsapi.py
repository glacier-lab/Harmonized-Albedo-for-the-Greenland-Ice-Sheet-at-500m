"""Download ERA5 daily radiation statistics as monthly NetCDF ZIP archives.

Configure the output directory, years, and area below before running. The area
is [north, west, south, east] and defaults to the Antarctic example. CDS API
credentials and acceptance of the dataset terms are required.
"""

import calendar
import tempfile
from pathlib import Path


OUTPUT_DIR = Path("/data_3/shunan_2/AU/hsa500m/Antarctic/ERA5")
YEARS = range(2018, 2026)
AREA = [-60, -180, -90, 180]
DATASET = "derived-era5-single-levels-daily-statistics"
MAX_ATTEMPTS = 3


def download_month(client, output_dir, year, month):
    year = str(year)
    month = f"{int(month):02d}"
    num_days = calendar.monthrange(int(year), int(month))[1]
    request = {
        "product_type": "reanalysis",
        "variable": [
            "surface_solar_radiation_downwards",
            "total_sky_direct_solar_radiation_at_surface",
        ],
        "year": year,
        "month": [month],
        "day": [f"{day:02d}" for day in range(1, num_days + 1)],
        "daily_statistic": "daily_sum",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
    }

    filename = f"era5_{year}_{month}.zip"
    filepath = output_dir / filename
    print(f"Downloading ERA5 data for {year}-{month}...")
    with tempfile.TemporaryDirectory(dir=output_dir) as temp_dir:
        temporary_file = Path(temp_dir) / filename
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                temporary_file.unlink(missing_ok=True)
                print(f"Attempt {attempt}: requesting {filename}")
                client.retrieve(DATASET, request).download(str(temporary_file))
                temporary_file.replace(filepath)
                print(f"Successfully downloaded {filename}")
                return
            except Exception as exc:
                print(f"Attempt {attempt} failed for {year}-{month}: {exc}")
                if attempt == MAX_ATTEMPTS:
                    raise


def main():
    import cdsapi

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    for year in YEARS:
        for month in range(1, 13):
            download_month(client, OUTPUT_DIR, year, month)


if __name__ == "__main__":
    main()
