# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""Give recordings the right date when the camera's clock was not set.

A camera whose clock was never set (or lost its time) dates its card
recordings 1 January 1980, 1970 or 2021. This module writes a real start time
into a take after the fact:

* every MP4's creation / modification time (movie, track and media headers),
  edited in place: the fields have a fixed size, so nothing is remuxed and the
  video and audio data are untouched (works on encrypted takes too: their
  headers are not encrypted);
* the modification time of every file of the take (.mp4, .imu, .vts, .tel,
  .json, .tkey, .wav, ...), so file browsers sort and date them correctly.

The .imu and .vts sidecars carry only camera-internal (monotonic) time, never a
calendar date, so they need no change.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

MP4_EPOCH = _dt.datetime(1904, 1, 1, tzinfo=_dt.timezone.utc)
_CONTAINERS = {b"moov", b"trak", b"mdia"}           # where mvhd / tkhd / mdhd live
_TIMED = {b"mvhd", b"tkhd", b"mdhd"}


# ----------------------------------------------------------------- time input --

def parse_time(text: str, utc: bool = False, tz: Optional[str] = None) -> _dt.datetime:
    """Parse 'YYYY-MM-DD HH:MM[:SS]' (a 'T' also works, and an optional 'Z' or
    '+HH:MM' suffix). A time without a zone is local to this computer, or UTC
    with utc=True, or in the given tz offset ('+05:30', '-07:00', 'Z')."""
    s = text.strip().replace("T", " ")
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2}) (\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)\s*(Z|[+-]\d{2}:?\d{2})?", s)
    if not m:
        raise ValueError(f"expected YYYY-MM-DD HH:MM[:SS], got {text!r}")
    date, clock, zone = m.groups()
    if clock.count(":") == 1:
        clock += ":00"
    naive = _dt.datetime.fromisoformat(f"{date} {clock}")
    zone = zone or tz
    if zone:
        return naive.replace(tzinfo=_parse_zone(zone))
    if utc:
        return naive.replace(tzinfo=_dt.timezone.utc)
    return naive.astimezone()                    # this computer's local zone


def _parse_zone(z: str) -> _dt.timezone:
    if z.upper() == "Z":
        return _dt.timezone.utc
    m = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", z)
    if not m:
        raise ValueError(f"time zone must be Z or +HH:MM, got {z!r}")
    sign = 1 if m.group(1) == "+" else -1
    return _dt.timezone(sign * _dt.timedelta(hours=int(m.group(2)), minutes=int(m.group(3))))


def to_mp4_seconds(t: _dt.datetime) -> int:
    return int((t.astimezone(_dt.timezone.utc) - MP4_EPOCH).total_seconds())


def from_mp4_seconds(s: int) -> _dt.datetime:
    return MP4_EPOCH + _dt.timedelta(seconds=s)


# ---------------------------------------------------------------- MP4 headers --

@dataclass
class TimeField:
    box: str            # mvhd | tkhd | mdhd
    offset: int         # file offset of creation_time
    wide: bool          # version 1: 64-bit fields
    creation: int       # seconds since 1904
    modification: int


def _boxes(f, start: int, end: int):
    """Yield (type, box_start, payload_start, box_end) for the boxes in [start, end)."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            return
        size, typ = struct.unpack(">I4s", hdr)
        hlen = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            hlen = 16
        elif size == 0:
            size = end - pos
        if size < hlen or pos + size > end:
            return
        yield typ, pos, pos + hlen, pos + size
        pos += size


def find_time_fields(path) -> List[TimeField]:
    """Every creation/modification time in the movie, track and media headers."""
    out: List[TimeField] = []
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()

        def walk(start, end):
            for typ, _b, p, e in _boxes(f, start, end):
                if typ in _CONTAINERS:
                    walk(p, e)
                elif typ in _TIMED:
                    f.seek(p)
                    vf = f.read(4)
                    if len(vf) < 4:
                        continue
                    wide = vf[0] == 1
                    raw = f.read(16 if wide else 8)
                    c, m = struct.unpack(">QQ" if wide else ">II", raw)
                    out.append(TimeField(typ.decode(), p + 4, wide, c, m))
        walk(0, size)
    return out


def write_time_fields(path, seconds: int, fields: Optional[List[TimeField]] = None) -> int:
    """Set every creation and modification time to `seconds` (since 1904).
    Returns the number of headers written."""
    fields = find_time_fields(path) if fields is None else fields
    if not fields:
        return 0
    with open(path, "r+b") as f:
        for fl in fields:
            if not fl.wide and seconds > 0xFFFFFFFF:
                raise ValueError("date beyond 2040 needs a 64-bit header")
            f.seek(fl.offset)
            f.write(struct.pack(">QQ" if fl.wide else ">II", seconds, seconds))
    return len(fields)


# ---------------------------------------------------------------------- takes --

@dataclass
class Take:
    name: str                       # base name, e.g. take0003 or recording4_1
    files: List[Path] = field(default_factory=list)

    @property
    def mp4s(self) -> List[Path]:
        return [p for p in self.files if p.suffix.lower() == ".mp4"]

    def recorded_start(self) -> Optional[_dt.datetime]:
        """The date the camera gave this take: the earliest MP4 header time when it
        is set, else the oldest file time. None if neither is plausible."""
        best = None
        for mp4 in self.mp4s:
            for fl in find_time_fields(mp4):
                if fl.box == "mvhd" and fl.creation > 0:
                    t = from_mp4_seconds(fl.creation)
                    best = t if best is None or t < best else best
        if best is not None and best.year > 1980:
            return best
        mt = min((p.stat().st_mtime for p in self.files), default=None)
        if mt is None:
            return None
        t = _dt.datetime.fromtimestamp(mt, _dt.timezone.utc)
        return t if t.year > 1980 else None


def find_takes(paths: Iterable) -> List[Take]:
    """Group recording files into takes by base name. Accepts take files, folders
    (searched recursively) and chunked folders (recordingS_G/partNNN.*)."""
    files: List[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += [q for q in p.rglob("*") if q.is_file()]
        elif p.is_file():
            stem = _base_of(p)
            files += [q for q in p.parent.iterdir() if q.is_file() and _base_of(q) == stem]
        else:
            raise FileNotFoundError(p)
    takes: Dict[Tuple[str, str], Take] = {}
    for f in sorted(set(files)):
        if f.name.startswith(".") or f.suffix.lower() not in _TAKE_EXTS:
            continue
        if _PART_RE.fullmatch(f.name):          # chunked take: the folder is the take
            key = (str(f.parent.parent), f.parent.name)
        else:
            key = (str(f.parent), _base_of(f))
        takes.setdefault(key, Take(key[1])).files.append(f)
    return [t for _, t in sorted(takes.items()) if t.mp4s]


_TAKE_EXTS = {".mp4", ".imu", ".vts", ".tel", ".json", ".tkey", ".wav", ".mkv"}
_PART_RE = re.compile(r"part\d+(\.\d+)?\.\w+", re.I)


def _base_of(p: Path) -> str:
    name = p.name
    if name.endswith(".utc.json"):
        name = name[: -len(".utc.json")]
    else:
        name = name.rsplit(".", 1)[0]
        name = re.sub(r"\.\d{3}$", "", name)            # .002.wav continuation parts
    return re.sub(r"_[LR]$", "", name)                   # stereo eye suffix


# ---------------------------------------------------------------------- apply --

@dataclass
class Change:
    take: Take
    start: _dt.datetime
    headers: int = 0
    files: int = 0


def retime_take(take: Take, start: _dt.datetime, dry_run: bool = False,
                files_only: bool = False) -> Change:
    """Write `start` into the take's MP4 headers and set every file's time."""
    ch = Change(take, start)
    secs = to_mp4_seconds(start)
    if not files_only:
        for mp4 in take.mp4s:
            fields = find_time_fields(mp4)
            ch.headers += len(fields)
            if not dry_run:
                write_time_fields(mp4, secs, fields)
    ts = start.timestamp()
    for f in take.files:
        ch.files += 1
        if not dry_run:
            os.utime(f, (ts, ts))
    return ch
