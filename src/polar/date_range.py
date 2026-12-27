"""Shared command-line date range handling for polar processing scripts."""

import argparse
from datetime import datetime


def parse_date(value):
    for date_format in ("%Y%m%d", "%Y-%m-%d"):
        try:
            date = datetime.strptime(value, date_format)
            if date.strftime(date_format) == value:
                return date.strftime("%Y%m%d")
        except ValueError:
            pass
    raise argparse.ArgumentTypeError("expected a valid date in YYYYMMDD or YYYY-MM-DD format")


def add_date_arguments(parser):
    parser.add_argument("--start-date", type=parse_date, help="First date to process, inclusive (YYYYMMDD or YYYY-MM-DD).")
    parser.add_argument("--end-date", type=parse_date, help="Last date to process, inclusive (YYYYMMDD or YYYY-MM-DD).")


def validate_date_range(parser, args):
    if args.start_date and args.end_date and args.start_date > args.end_date:
        parser.error("--start-date must not be later than --end-date")


def filter_dates(dates, start_date, end_date):
    return [date for date in dates
            if (start_date is None or date >= start_date)
            and (end_date is None or date <= end_date)]
