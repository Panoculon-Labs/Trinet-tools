#!/usr/bin/env python3
"""
Repair Trinet recordings the camera did not finish writing: recordings that show
only ~1 second in some players / uploaders, and recordings cut short by a power
cut or a card pulled mid-take (often with a ``<take>.inprogress`` file beside them).

While it records, a Trinet camera writes each MP4 in one-second *fragments*:
the index at the front of the file (``moov``) covers only the first second, and
the camera rewrites the index when it stops. If the power goes first, the file
keeps its fragments (capable players show them, naive readers see "1 second" or
"corrupt"), its last fragment may be cut off mid-write, and its sidecar files
(``.vts`` / ``.imu`` / ``.tel``) may end in half a record.

This tool finishes every such recording in a folder, as the camera would have:

  * one complete index over every fragment, appended to the file (the media
    bytes are never moved, re-encoded or deleted; a cut-off last fragment is
    closed at the end of the file and its whole frames kept),
  * the embedded metadata a finished recording carries (motion, frame times and
    log from the sidecars, the camera's identity, the take's boot id from its
    ``.inprogress`` marker, the calibration when one is found),
  * sidecars cut to whole records; the ``.inprogress`` marker removed once every
    video of the take is finished,
  * crash-safe: at every moment the file is a playable MP4, and running the tool
    again finishes an interrupted repair. Finished recordings are left untouched.

Library: ``trinet_tools.repair`` (algorithm: docs/repair.md). Needs numpy; no ffmpeg.

Usage:
    python3 repair_recordings.py /path/to/folder
    python3 repair_recordings.py /path/to/folder --recursive
    python3 repair_recordings.py /path/to/folder --backup      # keep <name>.mp4.bak
    python3 repair_recordings.py /path/to/folder --dry-run      # report only
    python3 repair_recordings.py /path/to/folder --json         # one JSON report per video
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trinet_tools import repair as R  # noqa: E402


class RepairResult:
    OK = "repaired"
    ALREADY_FLAT = "already standard"
    SKIP = "skipped"
    ERROR = "error"


def _result(rep: R.Report, dry_run: bool) -> tuple[str, str]:
    if rep.case == "ok":
        return RepairResult.ALREADY_FLAT, ""
    if rep.case in ("no_index", "header_only"):
        return RepairResult.SKIP, rep.reason or rep.case
    if rep.reason:
        return RepairResult.ERROR, rep.reason
    detail = "%s: %d frames, %d fragments" % (rep.case.replace("_", " "), rep.video_frames, rep.fragments)
    if rep.seconds_lost and rep.seconds_lost >= 1:
        detail += ", about %.0f s at the end lost" % rep.seconds_lost
    if dry_run:
        detail = "would repair (%s)" % detail
    return RepairResult.OK, detail


def flatten_file(path, backup=False, dry_run=False, log=print):
    """Repair one MP4 in place (kept for callers of the old script). Returns (RepairResult, detail)."""
    if backup and not dry_run and R.classify(path) in R.REPAIRABLE:
        bak = str(path) + ".bak"
        if not os.path.exists(bak):
            try:
                shutil.copy2(path, bak)
            except OSError as e:
                return RepairResult.ERROR, "backup failed: %s" % e
    return _result(R.repair_mp4(path, dry_run=dry_run), dry_run)


def _find(folder: str, recursive: bool) -> list[Path]:
    root = Path(folder)
    if recursive:
        cands = [p for p in root.rglob("*.mp4")]
    else:
        cands = [p for p in root.iterdir() if p.suffix.lower() == ".mp4"]
    return sorted(p for p in cands if p.is_file() and not p.name.startswith("._"))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Finish Trinet recordings the camera did not finish writing (fragmented / cut short by a "
                    "power cut): one complete index, the embedded metadata, whole sidecar records.")
    ap.add_argument("folder", help="folder containing .mp4 recordings to repair")
    ap.add_argument("-r", "--recursive", action="store_true", help="also process .mp4 files in subfolders")
    ap.add_argument("--backup", action="store_true", help="keep a copy of each modified file as <name>.mp4.bak")
    ap.add_argument("--dry-run", action="store_true", help="report what would change without modifying any file")
    ap.add_argument("--json", action="store_true", help="print one JSON report per video instead of lines")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.folder):
        print("error: not a folder: %s" % args.folder, file=sys.stderr)
        return 2
    mp4s = _find(args.folder, args.recursive)
    if not mp4s:
        print("[]" if args.json else "No .mp4 files found in %s" % args.folder)
        return 0
    if args.backup and not args.dry_run:
        for p in mp4s:
            bak = p.with_name(p.name + ".bak")
            if R.classify(p) in R.REPAIRABLE and not bak.exists():
                shutil.copy2(p, bak)
    reports = R.repair_take(mp4s, dry_run=args.dry_run)

    counts = {RepairResult.OK: 0, RepairResult.ALREADY_FLAT: 0, RepairResult.SKIP: 0, RepairResult.ERROR: 0}
    rows = []
    for rep in reports:
        res, detail = _result(rep, args.dry_run)
        counts[res] += 1
        rel = os.path.relpath(rep.path, args.folder)
        rows.append({**rep.to_dict(), "file": rel})
        if not args.json:
            tag = {RepairResult.OK: "FIXED " if not args.dry_run else "WOULD-FIX",
                   RepairResult.ALREADY_FLAT: "ok    ", RepairResult.SKIP: "skip  ",
                   RepairResult.ERROR: "ERROR "}[res]
            print("  [%s] %s%s" % (tag, rel, (" — " + detail) if detail else ""))
    if args.json:
        print(json.dumps(rows, indent=1))
    else:
        print("\n%s: %d repaired, %d already standard, %d skipped, %d errors" % (
            "Dry run" if args.dry_run else "Done", counts[RepairResult.OK], counts[RepairResult.ALREADY_FLAT],
            counts[RepairResult.SKIP], counts[RepairResult.ERROR]))
    return 1 if counts[RepairResult.ERROR] else 0


if __name__ == "__main__":
    sys.exit(main())
