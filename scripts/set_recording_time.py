#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""Give card recordings the right date when the camera's clock was not set.

If a camera recorded without its clock set, its takes are dated 1 January 1980,
1970 or 2021. Tell this tool when a take really started and it writes that date
into the take's MP4 files (creation / modification time, edited in place --
video and audio untouched, encrypted takes included) and sets every file of
the take (.mp4 .imu .vts .tel .json .tkey .wav) to that date.

    # see the takes and the dates they carry now
    python scripts/set_recording_time.py /media/CARD/Trinet --list

    # one take: the date and time it started (this computer's local time)
    python scripts/set_recording_time.py /media/CARD/Trinet/recording/take0003_L.mp4 \\
        --start "2026-11-30 14:05:00"

    # the same, given in UTC, or with an explicit offset
    python scripts/set_recording_time.py take0003_L.mp4 --start "2026-11-30 08:35" --utc
    python scripts/set_recording_time.py take0003_L.mp4 --start "2026-11-30 14:05:00+05:30"

    # many takes, one start time each, from a CSV:  take,start
    #   take0001,2026-11-30 09:10:00
    #   take0002,2026-11-30 11:42:30
    python scripts/set_recording_time.py /media/CARD/Trinet --map times.csv

    # the camera's clock ran but was wrong (e.g. started at 2021-01-01 12:00):
    # give the real start of the FIRST take; every take moves by the same amount
    python scripts/set_recording_time.py /media/CARD/Trinet --start "2026-11-30 09:10" --keep-spacing

Add --dry-run to see what would change without writing anything.
Times are YYYY-MM-DD HH:MM[:SS]; without a zone they are this computer's local
time (--utc for UTC). The .imu/.vts sidecars hold no calendar date and are not
changed. Exit status: 0 = done, 1 = error.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trinet_tools import retime as rt  # noqa: E402


def fmt(t):
    if t is None:
        return "not set"
    return f"{t.astimezone():%Y-%m-%d %H:%M:%S %Z} ({t.astimezone(rt._dt.timezone.utc):%Y-%m-%d %H:%M:%S} UTC)"


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", metavar="PATH",
                    help="a take file, or a folder / card to search for takes")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--start", metavar="TIME", help="when the take started: YYYY-MM-DD HH:MM[:SS]")
    g.add_argument("--map", metavar="CSV", help="CSV of take,start (one start time per take)")
    g.add_argument("--list", action="store_true", help="only list the takes and their current dates")
    ap.add_argument("--utc", action="store_true", help="times without a zone are UTC (default: local)")
    ap.add_argument("--tz", metavar="OFFSET", help="zone for times without one, e.g. +05:30")
    ap.add_argument("--take", metavar="NAME", help="with --start on a folder: the take to change")
    ap.add_argument("--keep-spacing", action="store_true",
                    help="with --start: move every take by the same amount, so the "
                         "first take starts at TIME (needs the camera's own dates to be "
                         "later than 1980)")
    ap.add_argument("--files-only", action="store_true",
                    help="set file dates only, leave the MP4 headers alone")
    ap.add_argument("--dry-run", action="store_true", help="show what would change, write nothing")
    return ap


def plan(args, takes):
    """[(take, start)] to apply."""
    parse = lambda s: rt.parse_time(s, utc=args.utc, tz=args.tz)  # noqa: E731
    if args.map:
        wanted = {}
        with open(args.map, newline="") as fh:
            for row in csv.reader(fh):
                if not row or row[0].strip().lower() in ("take", "") or row[0].startswith("#"):
                    continue
                wanted[row[0].strip()] = parse(row[1])
        by_name = {t.name: t for t in takes}
        missing = [n for n in wanted if n not in by_name]
        if missing:
            raise SystemExit(f"error: no take named {', '.join(missing)} (see --list)")
        return [(by_name[n], s) for n, s in wanted.items()]
    start = parse(args.start)
    if args.take:
        sel = [t for t in takes if t.name == args.take]
        if not sel:
            raise SystemExit(f"error: no take named {args.take} (see --list)")
        return [(sel[0], start)]
    if len(takes) == 1:
        return [(takes[0], start)]
    if not args.keep_spacing:
        raise SystemExit(f"error: {len(takes)} takes found; pick one with --take NAME, give one "
                         "time per take with --map CSV, or shift them all with --keep-spacing")
    recorded = [(t, t.recorded_start()) for t in takes]
    if any(r is None for _, r in recorded):
        bad = ", ".join(t.name for t, r in recorded if r is None)
        raise SystemExit(f"error: --keep-spacing needs the camera's own dates, but {bad} carry none "
                         "(dated 1980 or earlier): use --map with one time per take instead")
    first = min(r for _, r in recorded)
    shift = start - first
    return [(t, r + shift) for t, r in recorded]


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        takes = rt.find_takes(args.paths)
    except FileNotFoundError as e:
        print(f"error: no such file or folder: {e}", file=sys.stderr)
        return 1
    if not takes:
        print("error: no recordings (.mp4) found", file=sys.stderr)
        return 1
    if args.list or not (args.start or args.map):
        for t in takes:
            print(f"{t.name:28s} {len(t.files):2d} files   dated {fmt(t.recorded_start())}")
        if not args.list:
            print("\nGive --start TIME or --map CSV to set the dates (see --help).")
        return 0
    try:
        todo = plan(args, takes)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for take, start in todo:
        ch = rt.retime_take(take, start, dry_run=args.dry_run, files_only=args.files_only)
        verb = "would set" if args.dry_run else "set"
        print(f"{take.name:28s} {verb} {fmt(start)}: {ch.headers} MP4 headers, {ch.files} files")
    if args.dry_run:
        print("\n(dry run: nothing written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
