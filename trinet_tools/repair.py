# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""Repair recordings a power cut (or a card pulled mid-take) left unfinished.

While a Trinet camera records, each MP4 is a *fragmented* MP4: a small index for the
first second (the "stub" ``moov``, with ``mvex``) followed by one ``moof`` + ``mdat``
fragment per second. A clean stop appends the embedded metadata (TMF ``mdat``) and one
complete flat ``moov``, then renames the stub ``moov`` / every ``moof`` / ``mfra`` to
``free``. A power cut stops that anywhere; this module finishes the job on a computer:

    from trinet_tools import repair
    repair.classify("take0001_L.mp4")        # ok | fragmented | cut_short | interrupted | header_only | no_index
    rep = repair.repair_mp4("take0001_L.mp4")            # in place; Report (what was done, frames kept, s lost)
    repair.repair_sidecars(["take0001_L.vts", "take0001.imu", "take0001.tel"])   # whole records only
    reports = repair.repair_take("card/DCIM/")           # every take of a folder; clears <take>.inprogress

Cases (``classify``):

* ``ok`` — a finished recording (one flat ``moov``; any renamed fragments agree with it).
* ``fragmented`` — never finalized (stub ``moov`` + live fragments), every box complete.
* ``cut_short`` — never finalized and the last box runs past the end of the file (or the
  tail is not a box at all): power was lost mid-write. Includes a torn TMF ``mdat`` after
  a clean ``mfra`` (the camera was finishing the file).
* ``interrupted`` — a complete ``moov`` was appended but the old index is still (partly)
  live, or the appended ``moov`` does not describe the fragments (the old firmware's
  doubled index).
* ``header_only`` — an index but no frames. ``no_index`` — no ``moov`` at all. Neither can
  be repaired (``Report.reason`` says why in plain words).

The repair (``repair_mp4``) never moves, re-encodes or deletes a media byte: a torn last
box becomes a ``free`` box (an ``mdat`` stays an ``mdat``) ending at the end of the file;
a new index built from the stub ``moov`` and EVERY fragment (live or already renamed) is
appended, with the TMF metadata like a camera-finished file; only then (each step
fsync'd) the old index boxes are renamed ``free``. A stop at any step leaves a file that
plays and that a second run finishes; repairing a repaired file changes nothing.
The algorithm, box by box, is in docs/repair.md (the spec the browser port follows).

Pure Python + numpy; no ffmpeg.
"""

from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import mp4 as M
from . import tmf_write as TW

CASES = ("ok", "fragmented", "cut_short", "interrupted", "header_only", "no_index")
REPAIRABLE = ("fragmented", "cut_short", "interrupted")
NS = 1_000_000_000
TAIL_CHECK_S = 15.0          # video checked for unwritten data at the end (stereo fdatasync: every 10 s)
SNAP_TICKS = 3               # audio duration jitter snapped to the constant (as the camera's finalize)
GENERATOR = "trinet-tools-repair"
CODEC_NAMES = {b"avc1": "h264", b"avc3": "h264", b"hvc1": "h265", b"hev1": "h265"}

# ISO/IEC 14496-12 flags
_SF_NON_SYNC = 0x00010000
_TFHD_BASE = 0x000001
_TFHD_SDI = 0x000002
_TFHD_DUR = 0x000008
_TFHD_SIZE = 0x000010
_TFHD_FLAGS = 0x000020
_TFHD_BASE_IS_MOOF = 0x020000
_TRUN_DATA_OFFSET = 0x000001
_TRUN_FIRST_FLAGS = 0x000004
_TRUN_DUR = 0x000100
_TRUN_SIZE = 0x000200
_TRUN_FLAGS = 0x000400
_TRUN_CTS = 0x000800

REASONS = {
    "no_index": "the camera stopped before it saved any of this video: the file has no index (no moov box)",
    "header_only": "the camera stopped before it saved any of this video: the file has an index but no frames",
}


class RepairError(ValueError):
    """A recording that cannot be repaired (the message is plain language). The file is left unchanged."""


# =========================================================================== scan
@dataclass
class Box:
    kind: bytes                      # the 4CC on disk ("free" for a renamed box)
    offset: int
    size: int                        # bytes (a torn box: what its header claims)
    hdr: int                         # 8 or 16
    child: bytes = b""               # 4CC of its first child (b"mfhd" = a renamed moof, b"mvhd" = a renamed moov)
    role: str = ""                   # see Scan

    @property
    def end(self) -> int:
        return self.offset + self.size


@dataclass
class Scan:
    """The top-level boxes of an MP4 and what each is.

    ``boxes``: every complete box, in file order, with its ``role``: ``ftyp``; ``stub`` (the
    muxer's front ``moov`` -- the first moov, live or renamed ``free``, before the first fragment;
    or, in a file without fragments, a moov that still has ``mvex``); ``final`` (the last live
    ``moov`` after the first fragment: an appended flat index); ``old_moov`` (any other live moov:
    superseded); ``index`` (the moov of a file without fragments); ``moof`` / ``moof_renamed`` (a
    ``free`` box whose payload starts with ``mfhd``); ``moov_renamed`` (``free`` + ``mvhd``);
    ``mfra``; ``mdat``; ``free``; ``other``.
    ``tail``: the last box when it runs past the end of the file (``past_eof``), its header is
    cut (``partial_header``), its type / size is not a box's (``garbage``: e.g. zeros the card
    never got), or its size field is 0 (``open_ended``: "to the end of the file", a complete box
    also listed in ``boxes``); None when the file ends on a box boundary.
    """

    path: Path
    size: int
    boxes: list[Box]
    tail: Box | None
    tail_kind: str = ""

    def role(self, *roles: str) -> list[Box]:
        return [b for b in self.boxes if b.role in roles]

    @property
    def stub(self) -> Box | None:
        s = self.role("stub")
        return s[0] if s else None

    @property
    def final(self) -> Box | None:
        s = self.role("final")
        return s[-1] if s else None

    @property
    def index(self) -> Box | None:
        s = self.role("index")
        return s[-1] if s else None

    @property
    def fragments(self) -> list[Box]:
        return self.role("moof", "moof_renamed")

    @property
    def live_fragments(self) -> list[Box]:
        return self.role("moof")

    @property
    def torn(self) -> bool:
        return self.tail is not None and self.tail_kind != "open_ended"

    def following(self, b: Box) -> Box | None:
        """The box right after ``b`` (the torn tail too)."""
        seq = self.boxes + ([self.tail] if self.torn else [])
        for x in seq:
            if x.offset == b.end:
                return x
        return None

    def data_regions(self) -> list[tuple[int, int]]:
        """[start, end) of the payload of every ``mdat`` (a torn one: to the end of the file)."""
        out = [(b.offset + b.hdr, min(b.end, self.size)) for b in self.boxes if b.kind == b"mdat"]
        if self.torn and self.tail.kind == b"mdat":
            out.append((self.tail.offset + self.tail.hdr, self.size))
        return sorted(out)


def _printable(kind: bytes) -> bool:
    return len(kind) == 4 and all(0x20 <= c <= 0x7E for c in kind)


def _read(f, off: int, n: int) -> bytes:
    f.seek(off)
    return f.read(n)


def _moov_payload(f, b: Box) -> bytes:
    """A moov box (live or renamed) as bytes, its type set back to ``moov``."""
    data = bytearray(_read(f, b.offset, b.size))
    data[4:8] = b"moov"
    return bytes(data)


def _has_mvex(f, b: Box) -> bool:
    m = _moov_payload(f, b)
    return M.find_box(m, b.hdr, len(m), b"mvex") is not None


def scan(path) -> Scan:
    """Walk the top-level boxes of ``path`` (box headers + the first child header of each)."""
    path = Path(path)
    size = path.stat().st_size
    boxes: list[Box] = []
    tail, tail_kind = None, ""
    with open(path, "rb") as f:
        o = 0
        while o < size:
            h = _read(f, o, 32)
            if len(h) < 8:
                tail, tail_kind = Box(b"", o, size - o, 8), "partial_header"
                break
            sz, kind, hdr = struct.unpack_from(">I", h, 0)[0], bytes(h[4:8]), 8
            if sz == 1:
                if len(h) < 16:
                    tail, tail_kind = Box(kind, o, size - o, 16), "partial_header"
                    break
                sz, hdr = struct.unpack_from(">Q", h, 8)[0], 16
            if not _printable(kind) or (sz != 0 and sz < hdr):
                tail, tail_kind = Box(kind if _printable(kind) else b"", o, size - o, hdr), "garbage"
                break
            child = bytes(h[hdr + 4:hdr + 8]) if len(h) >= hdr + 8 else b""
            if sz == 0:                                  # "extends to the end of the file"
                tail, tail_kind = Box(kind, o, size - o, hdr, child), "open_ended"
                boxes.append(tail)
                break
            b = Box(kind, o, sz, hdr, child)
            if o + sz > size:
                tail, tail_kind = b, "past_eof"
                break
            boxes.append(b)
            o += sz
        for b in boxes:
            if b.kind in (b"ftyp", b"moof", b"mfra", b"mdat", b"moov"):
                b.role = b.kind.decode()
            elif b.kind == b"free" and b.child == b"mfhd":
                b.role = "moof_renamed"
            elif b.kind == b"free" and b.child == b"mvhd":
                b.role = "moov_renamed"
            elif b.kind in (b"free", b"skip", b"wide"):
                b.role = "free"
            else:
                b.role = "other"
        frags = [b for b in boxes if b.role in ("moof", "moof_renamed")]
        live = [b for b in boxes if b.role == "moov"]
        for b in live:
            b.role = "old_moov"
        if frags:
            first = frags[0].offset
            front = [b for b in boxes if b.role in ("old_moov", "moov_renamed") and b.offset < first]
            if front:
                front[0].role = "stub"
            after = [b for b in live if b.offset > first]
            if after:
                after[-1].role = "final"
        elif live:
            # no fragment: the (last) moov is the index -- or still the muxer's stub (power lost in
            # the second second, before the first fragment), when it has mvex
            live[-1].role = "stub" if _has_mvex(f, live[-1]) else "index"
    return Scan(path, size, boxes, tail, tail_kind)


# =========================================================================== tables
@dataclass
class TrackTable:
    """One track's samples as the repaired index lists them (one sample per chunk)."""

    track_id: int
    handler: bytes
    timescale: int
    boxes: dict                      # tkhd mdhd hdlr mhd dinf stsd (verbatim), edits, sgpd, sbgp_index
    offsets: np.ndarray              # int64, absolute file offsets
    sizes: np.ndarray                # int64
    durations: np.ndarray            # int64, media timescale
    sync: np.ndarray                 # bool
    base_samples: int = 0            # how many came from the template (stub) moov
    timeline_fixes: int = 0          # sample durations changed so a fragment starts at its tfdt
    snapped: int = 0                 # audio durations snapped to the constant frame duration
    dropped: int = 0                 # samples left out (outside their data box / past the usable end)

    @property
    def n(self) -> int:
        return len(self.sizes)

    @property
    def media_duration(self) -> int:
        return int(self.durations.sum())

    @property
    def sample_entry(self) -> bytes:
        st = self.boxes["stsd"]
        return bytes(st[20:24]) if len(st) >= 24 else b""


@dataclass
class Tables:
    tracks: list[TrackTable]
    fragments: int                   # fragments read (live + renamed)
    usable_end: int                  # no sample ends after this file offset
    tail_bad_offset: int | None      # first video sample the tail check found unwritten (None: none)
    template: str                    # role of the moov the tracks come from: "stub" | "final" | "index"

    def track(self, handler: bytes) -> TrackTable | None:
        return next((t for t in self.tracks if t.handler == handler), None)


def _trex(m: bytes, hdr: int) -> dict[int, tuple[int, int, int, int]]:
    """mvex/trex defaults: {track_id: (sample_description_index, duration, size, flags)}."""
    out = {}
    r = M.find_box(m, hdr, len(m), b"mvex")
    if r:
        for k, o, sz, h in M.iter_boxes(m, r[0] + r[2], r[0] + r[1]):
            if k == b"trex" and sz >= h + 24:
                tid, sdi, dur, ssz, flg = struct.unpack_from(">IIIII", m, o + h + 4)
                out[tid] = (sdi, dur, ssz, flg)
    return out


def _stbl_children(m: bytes, to: int, tsz: int, thdr: int) -> dict:
    s, e = to + thdr, to + tsz
    for kind in (b"mdia", b"minf", b"stbl"):
        r = M.find_box(m, s, e, kind)
        if not r:
            return {}
        s, e = r[0] + r[2], r[0] + r[1]
    return {k: (o, sz) for k, o, sz, _h in M.iter_boxes(m, s, e)}


@dataclass
class _Moov:
    mvhd: bytes
    timescale: int
    tracks: list                     # [(mp4.Track, {"sgpd": bytes|None, "sbgp": bytes|None})]
    udta: list                       # [(type, whole box)]
    trex: dict


def _parse_moov(m: bytes, path) -> _Moov:
    hdr = 16 if struct.unpack_from(">I", m, 0)[0] == 1 else 8
    r = M.find_box(m, hdr, len(m), b"mvhd")
    if not r:
        raise RepairError(f"{Path(path).name}: the index has no movie header (mvhd)")
    mvhd = bytes(m[r[0]:r[0] + r[1]])
    movie_ts = M._fullbox_u32(m, r[0] + r[2], 12, 20)
    tracks = []
    for k, o, sz, h in M.iter_boxes(m, hdr, len(m)):
        if k != b"trak":
            continue
        try:
            t = M._parse_trak(m, o, sz, h, path)
        except M.Mp4Error as e:
            raise RepairError(str(e)) from None
        st = _stbl_children(m, o, sz, h)
        extra = {kk.decode(): bytes(m[st[kk][0]:st[kk][0] + st[kk][1]]) if kk in st else None
                 for kk in (b"sgpd", b"sbgp")}
        tracks.append((t, extra))
    udta = []
    r = M.find_box(m, hdr, len(m), b"udta")
    if r:
        udta = [(k, bytes(m[o:o + sz])) for k, o, sz, _h in M.iter_boxes(m, r[0] + r[2], r[0] + r[1])]
    return _Moov(mvhd, movie_ts, tracks, udta, _trex(m, hdr))


def read_moov(path, b: Box) -> _Moov:
    with open(path, "rb") as f:
        return _parse_moov(_moov_payload(f, b), path)


def _sbgp_index(sbgp: bytes | None, n_base: int) -> int | None:
    """The group description index when the template's sample-to-group box is one run over (at
    least) all its samples -- FFmpeg's AAC 'roll' group -- else None (sgpd / sbgp are then left out)."""
    if not sbgp or len(sbgp) < 20:
        return None
    ver = sbgp[8]
    p = 16 + (4 if ver == 1 else 0)          # after header, version/flags, grouping_type (+ parameter)
    if len(sbgp) < p + 12:
        return None
    cnt, scount, gidx = struct.unpack_from(">III", sbgp, p)
    return gidx if cnt == 1 and scount >= n_base else None


class _Acc:
    """A track's samples as they are collected (template first, then fragments in file order)."""

    def __init__(self):
        self.parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.n = 0
        self.end_dts = 0
        self.fixes = 0
        self.dropped = 0
        self.cts = False

    def add(self, offs, sizes, durs, sync, tfdt: int | None = None) -> None:
        if not len(sizes):
            return
        durs = np.array(durs, np.int64)
        if tfdt is not None and self.n and tfdt != self.end_dts:
            last = self.parts[-1][2]
            if int(last[-1]) + (tfdt - self.end_dts) > 0:
                last[-1] += tfdt - self.end_dts
                self.end_dts = tfdt
                self.fixes += 1
        self.parts.append((np.asarray(offs, np.int64), np.asarray(sizes, np.int64), durs, np.asarray(sync, bool)))
        self.n += len(sizes)
        self.end_dts += int(durs.sum())

    def arrays(self):
        if not self.parts:
            z = np.zeros(0, np.int64)
            return z, z.copy(), z.copy(), np.zeros(0, bool)
        return tuple(np.concatenate([p[i] for p in self.parts]) for i in range(4))


def _moof_samples(buf: bytes, moof_off: int, accs: dict, trex: dict, region: tuple[int, int] | None) -> None:
    """Add one fragment's samples (``buf`` = the whole moof box, live or renamed) to their tracks.
    Only samples inside ``region`` (the payload of the mdat after the moof) are kept."""
    hdr = 16 if struct.unpack_from(">I", buf, 0)[0] == 1 else 8
    prev_end = moof_off
    first_traf = True
    for k, o, sz, h in M.iter_boxes(buf, hdr, len(buf)):
        if k != b"traf":
            continue
        tfhd = tfdt = None
        truns = []
        for kk, oo, _ss, hh in M.iter_boxes(buf, o + h, o + sz):
            if kk == b"tfhd":
                tfhd = oo + hh
            elif kk == b"tfdt":
                tfdt = struct.unpack_from(">Q" if buf[oo + hh] == 1 else ">I", buf, oo + hh + 4)[0]
            elif kk == b"trun":
                truns.append(oo + hh)
        if tfhd is None:
            continue
        vf, tid = struct.unpack_from(">II", buf, tfhd)
        flags, q = vf & 0xFFFFFF, tfhd + 8
        _sdi, d_dur, d_size, d_flags = trex.get(tid, (1, 0, 0, 0))
        if flags & _TFHD_BASE:
            (base,) = struct.unpack_from(">Q", buf, q)
            q += 8
        elif flags & _TFHD_BASE_IS_MOOF or first_traf:
            base = moof_off
        else:
            base = prev_end
        if flags & _TFHD_SDI:
            q += 4
        if flags & _TFHD_DUR:
            (d_dur,) = struct.unpack_from(">I", buf, q)
            q += 4
        if flags & _TFHD_SIZE:
            (d_size,) = struct.unpack_from(">I", buf, q)
            q += 4
        if flags & _TFHD_FLAGS:
            (d_flags,) = struct.unpack_from(">I", buf, q)
            q += 4
        first_traf = False
        acc = accs.get(tid)
        run = base
        for rp in truns:
            vf, count = struct.unpack_from(">II", buf, rp)
            tver, tfl = vf >> 24, vf & 0xFFFFFF
            r = rp + 8
            if tfl & _TRUN_DATA_OFFSET:
                (doff,) = struct.unpack_from(">i", buf, r)
                r += 4
                run = base + doff
            first_flags = None
            if tfl & _TRUN_FIRST_FLAGS:
                (first_flags,) = struct.unpack_from(">I", buf, r)
                r += 4
            cols = [c for c in (_TRUN_DUR, _TRUN_SIZE, _TRUN_FLAGS, _TRUN_CTS) if tfl & c]
            if r + 4 * len(cols) * count > len(buf):
                raise RepairError(f"the fragment at byte {moof_off} lists more samples than it holds")
            tab = np.frombuffer(buf, ">u4", count * len(cols), r).reshape(count, len(cols)).astype(np.int64) \
                if count and cols else np.zeros((count, 0), np.int64)
            col = {c: tab[:, i] for i, c in enumerate(cols)}
            durs = col.get(_TRUN_DUR, np.full(count, d_dur, np.int64))
            sizes = col.get(_TRUN_SIZE, np.full(count, d_size, np.int64))
            sflags = col.get(_TRUN_FLAGS, np.full(count, d_flags, np.int64)).copy()
            if first_flags is not None and count:
                sflags[0] = first_flags
            if _TRUN_CTS in col and acc is not None:
                cts = col[_TRUN_CTS].astype(np.uint32).astype(np.int32) if tver == 1 else col[_TRUN_CTS]
                acc.cts = acc.cts or bool(np.any(cts != 0))
            offs = run + np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64) if count else \
                np.zeros(0, np.int64)
            run += int(sizes.sum())
            if acc is not None:
                inside = (offs >= region[0]) & (offs + sizes <= region[1]) if region else np.zeros(count, bool)
                acc.dropped += int(count - inside.sum())
                # tfdt is the decode time of the traf's FIRST sample: it only places that sample, when kept
                acc.add(offs[inside], sizes[inside], durs[inside], (sflags[inside] & _SF_NON_SYNC) == 0,
                        tfdt if count and inside[0] else None)
                tfdt = None
        prev_end = run


def snap_audio_durations(durations: np.ndarray) -> tuple[np.ndarray, int]:
    """The camera finalize's AAC duration snap (``mp4_flatten.c``). With n >= 16 samples:
    d0 = round(mean); c = round(mean of the samples within +-8 of d0); when >= 95 % of the
    samples are within +-3 of c, every sample within +-3 of c becomes c (a real gap from a dropped
    frame stays). Returns (durations, how many changed)."""
    d = np.asarray(durations, np.int64).copy()
    n = len(d)
    if n < 16:
        return d, 0
    d0 = (int(d.sum()) + n // 2) // n
    near8 = (d + 8 >= d0) & (d <= d0 + 8)
    n2 = int(near8.sum())
    if not n2:
        return d, 0
    c = (int(d[near8].sum()) + n2 // 2) // n2
    near = (d + SNAP_TICKS >= c) & (d <= c + SNAP_TICKS)
    if int(near.sum()) * 20 < n * 19:
        return d, 0
    change = near & (d != c)
    d[change] = c
    return d, int(change.sum())


def _nal_length_size(stsd: bytes) -> tuple[int, str] | None:
    """(NAL length size, "avc" | "hevc") from the avcC / hvcC of a video sample entry."""
    i = stsd.find(b"avcC")
    if i >= 0 and len(stsd) > i + 8:
        return (stsd[i + 8] & 3) + 1, "avc"
    i = stsd.find(b"hvcC")
    if i >= 0 and len(stsd) > i + 25:
        return (stsd[i + 25] & 3) + 1, "hevc"
    return None


def sample_framed(data: bytes, nls: int, codec: str) -> bool:
    """Is a video sample a whole chain of length-prefixed NAL units? (Data the card never got -- zeros
    or an old file's bytes -- is not.) Each NAL: length > 0, inside the sample, forbidden bit 0; AVC
    nal_unit_type != 0; HEVC nuh_temporal_id_plus1 != 0. The lengths must end exactly at the end."""
    p, n = 0, len(data)
    if n == 0:
        return False
    while p < n:
        if p + nls > n:
            return False
        ln = int.from_bytes(data[p:p + nls], "big")
        p += nls
        if ln == 0 or p + ln > n or data[p] & 0x80:
            return False
        if codec == "avc" and (data[p] & 0x1F) == 0:
            return False
        if codec == "hevc" and (ln < 2 or (data[p + 1] & 7) == 0):
            return False
        p += ln
    return True


def _tail_check(path: Path, v: TrackTable) -> int | None:
    """Offset of the first video sample of the last ``TAIL_CHECK_S`` seconds that is not a NAL-unit
    chain, or None."""
    nl = _nal_length_size(v.boxes["stsd"])
    if nl is None or not v.n:
        return None
    dts = np.concatenate(([0], np.cumsum(v.durations)[:-1]))
    start = int(np.searchsorted(dts, dts[-1] - int(TAIL_CHECK_S * v.timescale), side="left"))
    with open(path, "rb") as f:
        for i in range(start, v.n):
            if not sample_framed(_read(f, int(v.offsets[i]), int(v.sizes[i])), *nl):
                return int(v.offsets[i])
    return None


def sample_tables(path, sc: Scan | None = None, *, tail_check: bool | None = None) -> Tables:
    """THE table rebuild (docs/repair.md, "Sample tables") -- the one function the browser port
    must match. Every track of the template moov (the stub, else -- no fragments -- the index;
    the TMF track left out), with:

    1. the template's own samples (its stbl: the first second, for a stub) that lie inside an
       ``mdat`` before the first fragment (any ``mdat`` when there are none);
    2. every fragment in file order, live ``moof`` and renamed (``free`` + ``mfhd``): per traf the
       tfhd (+ mvex/trex) defaults, each trun's entries, the ISO 14496-12 base-offset rules; only
       samples inside the ``mdat`` right after the moof are kept; a traf's ``tfdt`` that does not
       continue its track changes the previous sample's duration (when that stays > 0);
    3. ``tail_check`` (default: no ``final`` moov -- the camera never closed the file): the first
       video sample of the last 15 s that is not a NAL-unit chain ends the usable data; every
       sample ending after it is dropped;
    4. audio (``smhd``) durations snapped (``snap_audio_durations``).
    An appended ``final`` moov is never the source while fragments exist.
    """
    path = Path(path)
    sc = sc or scan(path)
    frags = sc.fragments
    tmpl = sc.stub or sc.index or sc.final
    if tmpl is None:
        raise RepairError(REASONS["no_index"])
    regions = sc.data_regions()
    first_frag = frags[0].offset if frags else None
    base_regions = [r for r in regions if first_frag is None or r[1] <= first_frag]
    with open(path, "rb") as f:
        mv = _parse_moov(_moov_payload(f, tmpl), path)
        tracks = [(t, x) for t, x in mv.tracks if t.sample_entry != b"tmfd"]
        accs = {t.track_id: _Acc() for t, _x in tracks}
        base_n = {}
        for t, _x in tracks:
            o, s = t.offsets, t.sizes
            inside = np.zeros(t.n, bool)
            for a, b in base_regions:
                inside |= (o >= a) & (o + s <= b)
            sync = t.sync if t.sync is not None else np.ones(t.n, bool)
            acc = accs[t.track_id]
            acc.add(o[inside], s[inside], t.durations[inside], sync[inside])
            acc.dropped += int(t.n - inside.sum())
            acc.cts = t.has_composition_offsets
            base_n[t.track_id] = int(inside.sum())
        for b in frags:
            nxt = sc.following(b)
            region = (nxt.offset + nxt.hdr, min(nxt.end, sc.size)) if nxt is not None and nxt.kind == b"mdat" else None
            try:
                _moof_samples(_read(f, b.offset, b.size), b.offset, accs, mv.trex, region)
            except (struct.error, IndexError):
                raise RepairError(f"the fragment at byte {b.offset} cannot be read") from None
    out = []
    for t, x in tracks:
        acc = accs[t.track_id]
        if acc.cts:
            raise RepairError(f"{path.name}: the video uses reordered frames (B-frames); it cannot be repaired here")
        offs, sizes, durs, sync = acc.arrays()
        boxes = dict(tkhd=t.tkhd, mdhd=t.mdhd, hdlr=t.hdlr, mhd=t.mhd, dinf=t.dinf, stsd=t.stsd, edits=t.edits,
                     sgpd=x["sgpd"], sbgp_index=_sbgp_index(x["sbgp"], base_n[t.track_id]) if x["sgpd"] else None)
        out.append(TrackTable(t.track_id, t.handler, t.timescale, boxes, offs, sizes, durs, sync,
                              base_samples=base_n[t.track_id], timeline_fixes=acc.fixes, dropped=acc.dropped))
    usable, bad = sc.size, None
    if tail_check is None:
        tail_check = sc.final is None
    video = next((t for t in out if t.handler == b"vide"), None)
    if tail_check and video is not None:
        bad = _tail_check(path, video)
        if bad is not None:
            usable = bad
    for t in out:
        keep = t.offsets + t.sizes <= usable
        if not np.all(keep):
            t.dropped += int((~keep).sum())
            t.offsets, t.sizes, t.durations, t.sync = t.offsets[keep], t.sizes[keep], t.durations[keep], t.sync[keep]
            t.base_samples = min(t.base_samples, t.n)
        if t.boxes["mhd"][4:8] == b"smhd":
            t.durations, t.snapped = snap_audio_durations(t.durations)
    return Tables(out, len(frags), usable, bad, tmpl.role)


def tables_dict(path) -> dict:
    """``sample_tables`` as plain JSON-able lists (the browser port's oracle)."""
    tb = sample_tables(path)
    return {"fragments": tb.fragments, "usable_end": tb.usable_end, "template": tb.template,
            "tracks": [{"track_id": t.track_id, "handler": t.handler.decode("latin1"), "timescale": t.timescale,
                        "offsets": t.offsets.tolist(), "sizes": t.sizes.tolist(), "durations": t.durations.tolist(),
                        "sync": t.sync.astype(int).tolist(), "base_samples": t.base_samples,
                        "timeline_fixes": t.timeline_fixes, "snapped": t.snapped, "dropped": t.dropped}
                       for t in tb.tracks]}


def check_tables(tables: Tables, file_size: int, name: str = "") -> None:
    """Refuse (RepairError) a table that would make a broken index: a sample outside the file or
    past the usable end, the samples of a track out of order or overlapping, samples of two tracks
    overlapping, a video not starting with a keyframe, no samples at all."""
    allo, alls = [], []
    for t in tables.tracks:
        if not t.n:
            continue
        o, s = t.offsets, t.sizes
        if np.any(o < 0) or np.any(s < 0) or np.any(o + s > min(file_size, tables.usable_end)):
            raise RepairError(f"{name}: a sample lies outside the file; the file was left unchanged")
        if t.n > 1 and np.any(o[1:] < o[:-1] + s[:-1]):
            raise RepairError(f"{name}: the samples of a track are out of order; the file was left unchanged")
        if t.handler == b"vide" and not t.sync[0]:
            raise RepairError(f"{name}: the video does not start with a keyframe; the file was left unchanged")
        allo.append(o)
        alls.append(s)
    if not allo:
        raise RepairError(REASONS["header_only"])
    o, s = np.concatenate(allo), np.concatenate(alls)
    order = np.argsort(o, kind="stable")
    o, s = o[order], s[order]
    if len(o) > 1 and np.any(o[1:] < o[:-1] + s[:-1]):
        raise RepairError(f"{name}: samples of two tracks overlap; the file was left unchanged")


# =========================================================================== classify
def agrees(final: _Moov, tables: Tables) -> bool:
    """Does an appended moov describe the rebuilt samples? Per track (TMF aside): its samples are the
    first samples of the rebuild (offsets and sizes equal), and at most ``TAIL_CHECK_S`` + 2 s of
    the rebuild's media are not in it (an earlier repair's tail check). The old firmware's doubled
    index (every sample twice) does not agree."""
    ft = {t.handler: t for t, _x in final.tracks if t.sample_entry != b"tmfd"}
    if set(ft) != {t.handler for t in tables.tracks}:
        return False
    for t in tables.tracks:
        f = ft[t.handler]
        if f.n > t.n or not np.array_equal(f.offsets, t.offsets[:f.n]) or not np.array_equal(f.sizes, t.sizes[:f.n]):
            return False
        if int(t.durations[f.n:].sum()) > (TAIL_CHECK_S + 2) * t.timescale:
            return False
    return True


def _classify(path: Path, sc: Scan) -> tuple[str, Tables | None, str | None]:
    """(case, tables, why the tables could not be built)."""
    if not (sc.stub or sc.final or sc.index):
        return "no_index", None, REASONS["no_index"]
    unfinished = "interrupted" if sc.final else "cut_short" if sc.torn else "fragmented"
    try:
        tb = sample_tables(path, sc)
    except RepairError as e:
        return unfinished, None, str(e)
    if not any(t.n for t in tb.tracks):
        return "header_only", tb, REASONS["header_only"]
    if sc.index is not None:                   # a flat file: fine unless its end is cut
        lost = sum(t.dropped for t in tb.tracks)
        return ("cut_short" if sc.torn or lost else "ok"), tb, None
    if sc.final is not None:
        clean = agrees(read_moov(path, sc.final), tb) and not sc.live_fragments and \
            (sc.stub is None or sc.stub.kind != b"moov") and not sc.role("mfra", "old_moov") and \
            (not sc.torn or harmless_tail(path, sc))
        return ("ok" if clean else "interrupted"), tb, None
    return unfinished, tb, None


ZERO_TAIL_MAX = 64 << 20


def harmless_tail(path, sc: Scan) -> bool:
    """A tail after the final moov that holds nothing: zero bytes, apart from stray ``free`` words. The
    camera's 0.5.14 boot repair leaves one: it truncates the file at the last fragment, appends its
    index, then still renames the (cut-off) ``mfra`` -- a 4-byte write past the new end, so the file
    grows by a hole that ends in ``free``. Players read past it; such a file is finished (``ok``)."""
    t = sc.tail
    if t is None or sc.final is None or sc.tail_kind not in ("garbage", "partial_header") or \
            t.offset < sc.final.end or sc.size - t.offset > ZERO_TAIL_MAX:
        return False
    with open(path, "rb") as f:
        f.seek(t.offset)
        data = f.read(sc.size - t.offset)
    return not data.replace(b"free", b"").strip(b"\x00")


def classify(path) -> str:
    """One of ``CASES`` (see the module docstring)."""
    path = Path(path)
    return _classify(path, scan(path))[0]


# =========================================================================== sidecars
VTS_HEADER, IMU_HEADER, TEL_HEADER = 32, 64, 32
TEL_RECORD = 24
TAIL_JUMP_NS = 60 * NS          # a tail record more than a minute after the one before it is not real


def _record_layout(data: bytes, kind: str) -> tuple[int, int] | None:
    """(header size, record size) of a sidecar image, None when it is not one."""
    if kind == "vts" and len(data) >= VTS_HEADER and data[:8] == b"TRIVTS01":
        return VTS_HEADER, TW.vts_entry_size(struct.unpack_from("<I", data, 8)[0])
    if kind == "imu" and len(data) >= IMU_HEADER and data[:8] == b"TRIMU001":
        ver = struct.unpack_from("<I", data, 8)[0]
        return IMU_HEADER, (44 if ver == 1 else 76 if ver == 2 else 80)
    if kind == "tel" and len(data) >= TEL_HEADER and data[:7] == b"TRTEL01":
        return TEL_HEADER, TEL_RECORD
    return None


def _ts_col(kind: str) -> slice:
    return slice(4, 12) if kind == "vts" else slice(0, 8)


def whole_records(data: bytes, kind: str) -> tuple[bytes, dict]:
    """A sidecar image cut to its header + whole records, with zero / out-of-order / far-future
    records at the END dropped (unwritten or stale card data). Returns (bytes, details)."""
    lay = _record_layout(data, kind)
    if lay is None:
        return data, {"readable": False}
    hdr, rs = lay
    n = (len(data) - hdr) // rs
    partial = len(data) - hdr - n * rs
    rows = np.frombuffer(data, np.uint8, n * rs, hdr).reshape(n, rs)
    ts = rows[:, _ts_col(kind)].copy().view("<u8").reshape(n).astype(np.uint64) if n else np.zeros(0, np.uint64)
    run = np.maximum.accumulate(ts) if n else ts
    keep = n
    while keep:
        t = int(ts[keep - 1])
        prev = int(run[keep - 2]) if keep > 1 else None
        if t == 0 or not rows[keep - 1].any() or (prev is not None and (t < prev or t - prev > TAIL_JUMP_NS)):
            keep -= 1
            continue
        break
    out = data[:hdr + keep * rs]
    info = {"readable": True, "records": keep, "dropped_records": n - keep, "partial_bytes": partial}
    if kind == "tel":
        (cnt,) = struct.unpack_from("<Q", data, 16)          # record_count: u64 LE (thermal_telemetry.c)
        if cnt != keep:
            out = bytearray(out)
            struct.pack_into("<Q", out, 16, keep)
            out = bytes(out)
            info["record_count_fixed"] = cnt
    if kind == "vts" and struct.unpack_from("<I", data, 8)[0] >= 3:
        _off, _skew, _q, flags = struct.unpack_from("<qiHH", data, 16)
        info["skew_unknown"] = not (flags & 0x0008)
    return out, info


SIDECAR_KINDS = {".vts": "vts", ".imu": "imu", ".tel": "tel"}


def repair_sidecars(paths, *, dry_run: bool = False) -> list[dict]:
    """Cut ``.vts`` / ``.imu`` / ``.tel`` files to their header + whole records, drop zero /
    out-of-order records at the end and write ``.tel``'s ``record_count`` (u64 LE at offset 16).
    Sidecars of an encrypted take (a ``.tkey`` beside them, or no magic) are never touched. A ``.vts`` clock skew the
    camera did not get to stamp stays as it is (``skew_unknown``: the offset and quality are right
    from the first frame). One dict per file: what was found and done."""
    out = []
    for p in map(Path, paths):
        kind = SIDECAR_KINDS.get(p.suffix.lower())
        if kind is None or not p.is_file():
            continue
        m = _EYE.match(p.stem)
        if p.with_name(f"{m.group('base') if m else p.stem}.tkey").exists() or \
                p.with_name(f"{p.stem}.tkey").exists():
            out.append({"file": p.name, "kind": kind, "readable": False, "changed": False, "encrypted": True})
            continue                       # an encrypted take: its sidecars are ciphertext, never touched
        data = p.read_bytes()
        fixed, info = whole_records(data, kind)
        info.update(file=p.name, kind=kind, changed=fixed != data)
        if fixed != data and not dry_run and info["readable"]:
            fd = os.open(p, os.O_RDWR)
            try:
                if len(fixed) >= TEL_HEADER and fixed[:TEL_HEADER] != data[:TEL_HEADER]:
                    os.pwrite(fd, fixed[:TEL_HEADER], 0)
                os.ftruncate(fd, len(fixed))
                os.fsync(fd)
            finally:
                os.close(fd)
        out.append(info)
    return out


# =========================================================================== companions
_EYE = re.compile(r"^(?P<base>.+)_(?P<eye>[LR])$")


@dataclass
class Companions:
    """The files a camera MP4 belongs with (found by name, as the camera names them)."""

    mp4: Path
    base: str
    eye: str | None
    vts: Path | None
    imu: Path | None
    tel: Path | None
    json: Path | None
    pair: Path | None                # the other eye's MP4
    marker: Path | None              # <base>.inprogress
    tkey: Path | None = None         # <base>.tkey: the take is encrypted by the camera (docs/sd_encryption.md)

    @property
    def sidecars(self) -> list[Path]:
        return [p for p in (self.vts, self.imu, self.tel) if p is not None]


def companions(mp4) -> Companions:
    mp4 = Path(mp4)
    stem, d = mp4.stem, mp4.parent
    m = _EYE.match(stem)
    base, eye = (m.group("base"), m.group("eye")) if m else (stem, None)
    if eye and not ((d / f"{base}.imu").exists() or (d / f"{base}_{'R' if eye == 'L' else 'L'}.mp4").exists()
                    or (d / f"{base}.inprogress").exists()) and (d / f"{stem}.imu").exists():
        base, eye = stem, None              # a mono recording whose name happens to end in _L / _R

    def ex(p: Path) -> Path | None:
        return p if p.is_file() else None
    pair = ex(d / f"{base}_{'R' if eye == 'L' else 'L'}.mp4") if eye else None
    return Companions(mp4, base, eye, ex(d / f"{stem}.vts"), ex(d / f"{base}.imu"), ex(d / f"{base}.tel"),
                      ex(d / f"{base}.json"), pair, ex(d / f"{base}.inprogress"), ex(d / f"{base}.tkey"))


# ---- SD-card encryption (firmware 0.5.16, Trinet docs/sd_encryption.md) ----------------------------------------
KEY_SEI_UUID = b"TRINETSDENCKEYv1"   # the clear key SEI the camera puts before every keyframe of an encrypted take
TKEY_MAGIC = b"TKEY"                 # <base>.tkey, 272 bytes: TKEY | 01 | alg | 00 00 | key_id(8) | wrapped(256)
SIDECAR_MAGIC = {"vts": (b"TRIVTS01", 32), "imu": (b"TRIMU001", 64), "tel": (b"TRTEL01", 32)}


def _first_video_sample(path: Path, sc: Scan) -> bytes:
    tmpl = sc.stub or sc.index or sc.final
    if tmpl is None:
        return b""
    try:
        mv = read_moov(path, tmpl)
    except (RepairError, struct.error, IndexError, ValueError):
        return b""
    v = next((t for t, _x in mv.tracks if t.handler == b"vide" and t.n), None)
    if v is None:
        return b""
    with open(path, "rb") as f:
        return _read(f, int(v.offsets[0]), min(int(v.sizes[0]), 1 << 20))


def encryption(mp4, sc: Scan | None = None) -> str | None:
    """Why a camera MP4's take is encrypted by the camera, None when it is not: ``"tkey"`` (its
    ``<base>.tkey`` key file is beside it), ``"key_sei"`` (the clear key SEI, UUID
    ``TRINETSDENCKEYv1``, is in its first video sample), ``"sidecars"`` (a ``.vts`` / ``.imu`` /
    ``.tel`` of it without its magic, at least a header long: wholly encrypted). The MP4 structure
    of an encrypted take is in the clear (it can be repaired; the decryptor needs its sample
    offsets), its video slices / SEI, audio frames and sidecars are not."""
    mp4 = Path(mp4)
    c = companions(mp4)
    if c.tkey is not None:
        return "tkey"
    try:
        if KEY_SEI_UUID in _first_video_sample(mp4, sc or scan(mp4)):
            return "key_sei"
    except OSError:
        pass
    for kind, side in (("vts", c.vts), ("imu", c.imu), ("tel", c.tel)):
        if side is None:
            continue
        magic, hdr = SIDECAR_MAGIC[kind]
        try:
            with open(side, "rb") as f:
                head = f.read(8)
        except OSError:
            continue
        if side.stat().st_size >= hdr and not head.startswith(magic):
            return "sidecars"
    return None


def read_marker(path) -> str | None:
    """The boot id (32 hex) in a ``<take>.inprogress`` marker, None when it has none."""
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("boot_id="):
            v = line[8:].strip().lower()
            if re.fullmatch(r"[0-9a-f]{32}", v):
                return v
    return None


def udta_box(path, kind: bytes) -> bytes | None:
    """Body of ``moov/udta/<kind>`` of the last live moov of a file (header reads only)."""
    try:
        sc = scan(path)
    except OSError:
        return None
    moovs = [b for b in sc.boxes if b.kind == b"moov"]
    if not moovs:
        return None
    with open(path, "rb") as f:
        m = _moov_payload(f, moovs[-1])
    r = M.find_box(m, moovs[-1].hdr, len(m), b"udta")
    if not r:
        return None
    for k, o, sz, h in M.iter_boxes(m, r[0] + r[2], r[0] + r[1]):
        if k == kind:
            return bytes(m[o + h:o + sz])
    return None


def calibration_blob(source) -> bytes | None:
    """A calibration blob (TBLC) from: blob bytes, a Trinet MP4 (its ``tmfc``), a calibration JSON
    file or dict (packed: stereo ``cameras[2]`` -> v2, else v1). None when there is none / it is
    not readable."""
    from . import calib_blob as CB

    try:
        if source is None:
            return None
        if isinstance(source, (bytes, bytearray)):
            blob = bytes(source)
        elif isinstance(source, dict):
            blob = CB.pack_v2(source) if len(source.get("cameras") or []) >= 2 else CB.pack(source)
        else:
            p = Path(source)
            if p.suffix.lower() == ".mp4":
                blob = udta_box(p, b"tmfc")
            elif p.suffix.lower() == ".json":
                return calibration_blob(json.loads(p.read_text()))
            else:
                blob = p.read_bytes()
        if not blob:
            return None
        CB.unpack(blob)                     # CRC / layout check
        return blob
    except Exception:  # noqa: BLE001 - metadata is never worth refusing a repair for
        return None


def device_id_of(c: Companions) -> str | None:
    """The camera's public device id: ``.imu`` header bytes 40-55 (v3+), else the ``.json`` sidecar."""
    if c.imu is not None:
        with open(c.imu, "rb") as f:
            h = f.read(IMU_HEADER)
        if len(h) >= 56 and h[:8] == b"TRIMU001" and struct.unpack_from("<I", h, 8)[0] >= 3 and any(h[40:56]):
            return h[40:56].hex()
    if c.json is not None:
        try:
            v = json.loads(c.json.read_text()).get("device_id")
            if isinstance(v, str) and re.fullmatch(r"[0-9a-fA-F]{32}", v):
                return v.lower()
        except (OSError, ValueError):
            pass
    return None


def find_calibration(mp4, remembered: dict | None = None) -> tuple[bytes | None, str | None]:
    """(blob, where from) for a camera MP4: the other eye's embedded calibration; the card's
    calibration file beside it (``calibration_<tag>_rig_*.json`` for a stereo head, a file naming
    the device tag for a mono camera); ``remembered[device_id]`` (blob / JSON dict / file)."""
    c = companions(mp4)
    if c.pair is not None:
        b = calibration_blob(c.pair)
        if b:
            return b, "other_eye"
    dev = device_id_of(c)
    m = re.match(r"^grp\d+_([0-9a-f]{8})_", c.base)
    for tag in dict.fromkeys(t for t in ((dev or "")[:8], m.group(1) if m else None) if t):
        cands = sorted(c.mp4.parent.glob(f"calibration_{tag}_rig_*.json")) if c.eye else \
            sorted(p for p in c.mp4.parent.glob(f"*{tag}*.json") if p != c.json)
        for p in reversed(cands):
            b = calibration_blob(p)
            if b:
                return b, "card_file"
    if remembered and dev and dev in remembered:
        b = calibration_blob(remembered[dev])
        if b:
            return b, "remembered"
    return None, None


# =========================================================================== write
@dataclass
class Report:
    path: str
    case: str                        # classify() before the repair
    repaired: bool = False           # the file was changed
    ok: bool = False                 # it is (now) a finished recording
    reason: str | None = None        # why it cannot be repaired (plain words); the file is unchanged
    actions: list[str] = field(default_factory=list)
    fragments: int = 0               # fragments read (live + renamed)
    video_frames: int = 0
    audio_samples: int = 0
    video_seconds: float = 0.0
    vts_frames: int | None = None
    frames_without_video: int = 0    # .vts entries after the last frame kept
    seconds_lost: float | None = None   # the sidecars' end - the last frame kept (s)
    dropped_samples: int = 0         # listed by an index but not in the file (cut off / never written)
    torn_box_bytes: int = 0          # bytes of a cut-off last box, kept in the file as a closed box
    tmf: str = "none"                # embedded metadata track: "built" (from the sidecars) | "kept" | "none"
    calibration: str | None = None   # where tmfc came from ("kept" | "given" | "other_eye" | ...); None: none
    boot_id_source: str | None = None
    audio_snapped: int = 0
    timeline_fixes: int = 0
    encrypted: bool = False          # the camera encrypted this take (no metadata track built, sidecars untouched)
    encryption: str | None = None    # how that was seen: "tkey" | "key_sei" | "sidecars"

    def to_dict(self) -> dict:
        return asdict(self)


class _Stop(Exception):
    """Test hook: stop after a step, as a power cut would."""


def _sidecar_images(c: Companions, sidecars) -> dict:
    """{kind: bytes} of the sidecars to fold, cut to whole records (the files are not changed)."""
    if sidecars is None:
        sidecars = {"vts": c.vts, "imu": c.imu, "tel": c.tel}
    out = {}
    for kind in ("vts", "imu", "tel"):
        p = sidecars.get(kind)
        if p is None:
            continue
        data = bytes(p) if isinstance(p, (bytes, bytearray)) else Path(p).read_bytes() if Path(p).is_file() else b""
        if data:
            fixed, info = whole_records(data, kind)
            if info.get("readable"):
                out[kind] = fixed
    return out


def _vts_times(vts: bytes) -> np.ndarray:
    ver = struct.unpack_from("<I", vts, 8)[0]
    es = TW.vts_entry_size(ver)
    n = (len(vts) - VTS_HEADER) // es
    ent = np.frombuffer(vts, np.uint8, n * es, VTS_HEADER).reshape(n, es)
    sof = ent[:, 4:12].copy().view("<u8").reshape(n).astype(np.int64)
    if ver >= 2 and n and not np.any(sof):
        return ent[:, 16:24].copy().view("<u8").reshape(n).astype(np.int64) * 1000
    return sof


def _ts_end(data: bytes | None, kind: str) -> int | None:
    lay = _record_layout(data, kind) if data else None
    if lay is None:
        return None
    hdr, rs = lay
    n = (len(data) - hdr) // rs
    if not n:
        return None
    rows = np.frombuffer(data, np.uint8, n * rs, hdr).reshape(n, rs)
    return int(rows[:, _ts_col(kind)].copy().view("<u8").max())


def _losses(rep: Report, images: dict, frames: int) -> None:
    """How much the camera recorded after the last frame kept: the end of the sidecars (frame
    times, motion, log) on the camera's clock minus the time of the last kept frame."""
    vts = images.get("vts")
    if not vts:
        return
    t = _vts_times(vts)
    rep.vts_frames = len(t)
    if not len(t) or not frames:
        return
    rep.frames_without_video = max(0, len(t) - frames)
    if frames > len(t):
        rep.seconds_lost = 0.0
        return
    last = int(np.max(t[:frames]))
    ends = [e for e in (int(t.max()), _ts_end(images.get("imu"), "imu"), _ts_end(images.get("tel"), "tel")) if e]
    rep.seconds_lost = round(max(0, max(ends) - last) / NS, 3)


def _trak(boxes: dict, timescale: int, movie_ts: int, durations, sizes, offsets, sync, edits_src=None):
    """A trak box (and its duration in the movie timescale) from verbatim boxes + a sample table."""
    media_dur = int(np.sum(durations)) if len(durations) else 0
    use64 = bool(len(offsets)) and int(np.max(offsets)) > 0xFFFFFFFF
    track_dur = media_dur * movie_ts // timescale if timescale else media_dur
    edits = None
    if edits_src:                           # keep empty edits; one normal edit over the whole media
        empty = [(d, mt) for d, mt, _r in edits_src if mt == -1]
        normal = [mt for _d, mt, _r in edits_src if mt != -1]
        mt0 = normal[0] if normal else 0
        seg = max(media_dur - mt0, 0) * movie_ts // timescale if timescale else 0
        edits = empty + [(seg, mt0)]
        if len(edits) == 1 and mt0 == 0:
            edits = None                    # (the same as no edit list)
        else:
            track_dur = sum(d for d, _t in edits)
    tkhd = M.patch_duration(boxes["tkhd"], track_dur, 20, 28)
    mdhd = M.patch_duration(boxes["mdhd"], media_dur, 16, 24)
    extra = ()
    if boxes.get("sgpd") and boxes.get("sbgp_index") is not None and len(sizes):
        grouping = boxes["sgpd"][12:16]
        extra = (boxes["sgpd"], M.fullbox(b"sbgp", 0, 0, grouping, struct.pack(">III", 1, len(sizes),
                                                                                 boxes["sbgp_index"])))
    st = M.stbl(boxes["stsd"], np.asarray(durations), np.asarray(sizes), np.asarray(offsets),
                None if sync is None else np.asarray(sync), use64, extra=extra)
    minf = M.box(b"minf", boxes["mhd"], boxes["dinf"], st)
    parts = [tkhd] + ([M.elst(edits)] if edits else []) + [M.box(b"mdia", mdhd, boxes["hdlr"], minf)]
    return M.box(b"trak", *parts), track_dur


def _meta_strings(c: Companions, codec: str | None, boot_id: str | None, case: str, fragments: int,
                  meta: dict | None, encrypted: bool = False) -> TW.MetaStrings:
    """tmfm identity for a file the camera did not finish: device id (.imu header / .json), eye and
    pair file from the names, codec from the sample entry, the marker's boot id; firmware version
    and generation from the other eye's metadata when it has them; ``meta`` overrides."""
    pair_meta = None
    if c.pair is not None:
        raw = udta_box(c.pair, b"tmfm")
        try:
            pair_meta = json.loads(raw) if raw else None
        except ValueError:
            pair_meta = None
    s = TW.MetaStrings(device_id=device_id_of(c), codec=codec, eye=c.eye,
                       pair_file=(c.pair.name if c.pair is not None else f"{c.base}_{'R' if c.eye == 'L' else 'L'}.mp4")
                       if c.eye else None,
                       boot_id=boot_id, boot_id_source="marker" if boot_id else None, generator=GENERATOR)
    if pair_meta:
        for k in ("fw_version", "hw_generation"):
            if pair_meta.get(k):
                setattr(s, k, pair_meta[k])
        if not s.device_id and pair_meta.get("device_id"):
            s.device_id = pair_meta["device_id"]
        if not s.boot_id and pair_meta.get("boot_id"):
            s.boot_id, s.boot_id_source = pair_meta["boot_id"], pair_meta.get("boot_id_source")
    for k, v in (meta or {}).items():
        if k != "extra" and hasattr(s, k) and v is not None:
            setattr(s, k, v)
    s.extra = {"repair": {"case": case, "fragments": fragments, **({"encrypted": True} if encrypted else {})}}
    return s


def _inside(regions, offs: np.ndarray, sizes: np.ndarray) -> bool:
    ok = np.zeros(len(offs), bool)
    for a, b in regions:
        ok |= (offs >= a) & (offs + sizes <= b)
    return bool(ok.all())


def _new_index(path: Path, sc: Scan, tb: Tables, final: _Moov | None, c: Companions, images: dict,
               new_start: int, boot_id: str | None, calibration, meta: dict | None, case: str,
               rep: Report) -> tuple[bytes, bytes]:
    """(TMF mdat, moov) to append at ``new_start``: the rebuilt tracks, the TMF track (the camera's,
    when an appended moov has a sound one; else built from the sidecars), tmfm (the camera's, else
    built), tmfc (the camera's, else ``calibration`` / ``find_calibration``)."""
    tmpl = read_moov(path, sc.stub or sc.index or sc.final)
    udta = list(final.udta if final is not None else tmpl.udta)
    tmf_trak = None
    tmf_mdat = b""
    if final is not None:
        ft = next((t for t, _x in final.tracks if t.sample_entry == b"tmfd"), None)
        if ft is not None and ft.n and _inside(sc.data_regions(), ft.offsets, ft.sizes):
            tmf_trak = (dict(tkhd=ft.tkhd, mdhd=ft.mdhd, hdlr=ft.hdlr, mhd=ft.mhd, dinf=ft.dinf, stsd=ft.stsd),
                        ft.timescale, ft.durations, ft.sizes, ft.offsets)
            rep.tmf = "kept"
    if tmf_trak is None and (images.get("vts") or images.get("imu")):
        imu = images.get("imu") if images.get("imu") and len(images["imu"]) > IMU_HEADER else None
        try:
            chunks = TW.encode(imu, images.get("vts"), images.get("tel"))
        except ValueError:
            chunks = []
        if chunks:
            sizes = np.array([len(ch.data) for ch in chunks], np.int64)
            body = b"".join(ch.data for ch in chunks)
            big = len(body) + 8 > 0xFFFFFFFF
            hdr = 16 if big else 8
            offs = new_start + hdr + np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
            tmf_mdat = (struct.pack(">I4sQ", 1, b"mdat", len(body) + 16) if big else
                        struct.pack(">I4s", len(body) + 8, b"mdat")) + body
            tid = max((t.track_id for t in tb.tracks), default=0) + 1
            tmf_trak = (cut_tmf_boxes(tid), 1000, np.array([ch.dur_ms for ch in chunks], np.int64), sizes, offs)
            rep.tmf = "built"
    if not any(k == b"tmfm" for k, _b in udta):
        v = tb.track(b"vide")
        codec = CODEC_NAMES.get(v.sample_entry) if v is not None else None
        ms = _meta_strings(c, codec, boot_id, case, tb.fragments, meta, rep.encrypted)
        tmfm = TW.build_meta_json(ms, images.get("imu"), images.get("vts"), images.get("tel"))
        udta = [(k, b) for k, b in udta if k != b"tmfm"] + [(b"tmfm", M.box(b"tmfm", tmfm))]
        rep.boot_id_source = ms.boot_id_source
    else:
        try:
            rep.boot_id_source = json.loads(next(b[8:] for k, b in udta if k == b"tmfm")).get("boot_id_source")
        except ValueError:
            pass
    if any(k == b"tmfc" for k, _b in udta):
        rep.calibration = "kept"
    elif calibration is not False:
        blob, src = (calibration_blob(calibration), "given") if calibration is not None else find_calibration(path)
        if blob:
            udta.append((b"tmfc", M.box(b"tmfc", blob)))
            rep.calibration = src
    traks, durs, ids = [], [], []
    for t in tb.tracks:
        b, d = _trak(t.boxes, t.timescale, tmpl.timescale, t.durations, t.sizes, t.offsets, t.sync,
                     t.boxes.get("edits"))
        traks.append(b)
        durs.append(d)
        ids.append(t.track_id)
    if tmf_trak is not None:
        boxes, ts, d_ms, sizes, offs = tmf_trak
        b, d = _trak(boxes, ts, tmpl.timescale, d_ms, sizes, offs, None)
        traks.append(b)
        durs.append(d)
        ids.append(M._fullbox_u32(boxes["tkhd"], 8, 12, 20))
    mvhd = M.patch_duration(tmpl.mvhd, max(durs, default=0), 16, 24, next_track_id=max(ids, default=0) + 1)
    parts = [mvhd, *traks] + ([M.box(b"udta", *[b for _k, b in udta])] if udta else [])
    return tmf_mdat, M.box(b"moov", *parts)


def _describe(tb: Tables, rep: Report) -> None:
    v, a = tb.track(b"vide"), tb.track(b"soun")
    rep.fragments = tb.fragments
    rep.video_frames = v.n if v is not None else 0
    rep.video_seconds = round(v.media_duration / v.timescale, 3) if v is not None and v.timescale else 0.0
    rep.audio_samples = a.n if a is not None else 0
    rep.audio_snapped = sum(t.snapped for t in tb.tracks)
    rep.timeline_fixes = sum(t.timeline_fixes for t in tb.tracks)
    rep.dropped_samples = sum(t.dropped for t in tb.tracks)


def repair_mp4(path, *, marker_boot_id: str | None = None, calibration=None, sidecars: dict | None = None,
               meta: dict | None = None, dry_run: bool = False, _stop_after: int | None = None) -> Report:
    """Repair one camera MP4 in place (module docstring; docs/repair.md "Order of operations").
    Never raises for a file that cannot be repaired: ``Report.ok`` is False and ``Report.reason``
    says why, the file unchanged. A finished file is left as it is (``case == "ok"``).

    * ``marker_boot_id``: the boot id of the take's ``.inprogress`` marker (None: read from the
      marker beside the file, when there is one), stamped in a built ``tmfm`` with
      ``boot_id_source`` ``"marker"``;
    * ``calibration``: a blob / MP4 / calibration JSON (``calibration_blob``) embedded as ``tmfc``
      when the file has none (None: ``find_calibration`` beside the file; False: none);
    * ``sidecars``: {"vts" / "imu" / "tel": path or bytes} folded into the metadata track (None:
      the files beside it, by name; {}: none);
    * ``meta``: tmfm identity strings to set (``fw_version``, ``hw_generation``, ...).
    """
    path = Path(path)
    rep = Report(str(path), "no_index")
    try:
        sc = scan(path)
        case, tb, why = _classify(path, sc)
    except OSError as e:
        rep.reason = f"the file cannot be read ({e.strerror or e})"
        return rep
    rep.case = case
    if tb is not None:
        _describe(tb, rep)
    if case != "no_index":
        rep.encryption = encryption(path, sc)
        rep.encrypted = rep.encryption is not None
    if case == "ok":
        rep.ok = True
        return rep
    if tb is None or case in ("no_index", "header_only"):
        rep.reason = why
        return rep
    try:
        check_tables(tb, sc.size, path.name)
    except RepairError as e:
        rep.reason = str(e)
        return rep
    c = companions(path)
    # an encrypted take: its sidecars are ciphertext -- never folded (a plaintext fold would undo the encryption,
    # a ciphertext one is noise); tmfm gets no sidecar summaries, as the camera's own finalize does
    images = {} if rep.encrypted else _sidecar_images(c, sidecars)
    _losses(rep, images, rep.video_frames)
    if marker_boot_id is None and c.marker is not None:
        marker_boot_id = read_marker(c.marker)

    final = read_moov(path, sc.final) if sc.final is not None else None
    if final is not None:
        append = not agrees(final, tb)            # an appended index that is right is kept (renames left)
    elif sc.index is not None:
        append = rep.dropped_samples > 0           # a flat file: re-indexed only when samples were cut off
    else:
        append = True
    tail = sc.tail
    tail_len = max(sc.size - tail.offset, 8) if tail is not None else 0
    new_start = tail.offset + tail_len if tail is not None else sc.size
    if sc.torn:
        rep.torn_box_bytes = sc.size - tail.offset
    tmf_mdat = moov = b""
    if append:
        tmf_mdat, moov = _new_index(path, sc, tb, final, c, images, new_start, marker_boot_id, calibration, meta,
                                    case, rep)
    elif final is not None:
        rep.tmf = "kept" if any(t.sample_entry == b"tmfd" for t, _x in final.tracks) else "none"
        rep.calibration = "kept" if any(k == b"tmfc" for k, _b in final.udta) else None
    retire = [b for b in sc.boxes if b.kind == b"moov" and
              (b.role in ("stub", "old_moov") or (append and b.role in ("final", "index")))]
    frags = [b for b in sc.boxes if b.role in ("moof", "mfra")]
    if dry_run:
        rep.actions.append("dry run: nothing written")
        return rep

    fd = os.open(path, os.O_RDWR)
    try:
        # 1. a cut-off (or open-ended) last box: closed at the end of the file, its bytes kept
        if tail is not None and (sc.torn or append):
            kind = b"mdat" if tail.kind == b"mdat" else b"free"
            hdr = struct.pack(">I4s", tail_len, kind) if tail_len <= 0xFFFFFFFF else \
                struct.pack(">I4sQ", 1, kind, tail_len)
            write_at(fd, tail.offset, hdr)
            os.fsync(fd)
            rep.actions.append(f"cut-off last box ({tail.kind.decode('latin1') or 'unreadable'}, "
                               f"{tail_kind_words(sc)}) closed at the end of the file as {kind.decode()}")
        if _stop_after == 1:
            raise _Stop()
        # 2. the new index (after the metadata track), durable before anything is renamed
        if append:
            write_at(fd, new_start, tmf_mdat + moov)
            os.fsync(fd)
            rep.actions.append(f"new index appended ({len(moov)} bytes"
                               + (f"; metadata track, {len(tmf_mdat)} bytes" if tmf_mdat else "") + ")")
        if _stop_after == 2:
            raise _Stop()
        # 3. the old index retired: first the moov boxes, then the fragments and mfra
        for b in retire:
            write_at(fd, b.offset + 4, b"free")
        if retire:
            os.fsync(fd)
        if _stop_after == 3:
            raise _Stop()
        for b in frags:
            write_at(fd, b.offset + 4, b"free")
        if frags:
            os.fsync(fd)
        if retire or frags:
            rep.actions.append(f"old index retired ({len(retire)} index and {len(frags)} fragment boxes "
                               "renamed free)")
    finally:
        os.close(fd)
    rep.repaired = True
    rep.ok = True
    return rep


def cut_tmf_boxes(track_id: int) -> dict:
    """tkhd/mdhd/hdlr/nmhd/dinf/stsd of a TMF track, as the camera's flatten writes them."""
    from .cut import _synth_tmf_boxes

    return _synth_tmf_boxes(track_id)


def tail_kind_words(sc: Scan) -> str:
    if sc.tail is None:
        return ""
    return {"past_eof": f"{sc.tail.end - sc.size} bytes past the end", "partial_header": "its header cut",
            "garbage": "not a box", "open_ended": "size 0"}.get(sc.tail_kind, "")


def write_at(fd: int, off: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.pwrite(fd, view, off)
        view = view[n:]
        off += n


# =========================================================================== takes
def repair_take(src, *, calibrations: dict | None = None, dry_run: bool = False,
                remove_marker: bool = True) -> list[Report]:
    """Repair every camera MP4 of a folder (recursively) or of a list of files: each camera's
    sidecars first (whole records), then each MP4 (with its take's marker boot id and a calibration
    found for it), then a take's ``<take>.inprogress`` marker is removed once every video of the
    take is finished. ``calibrations``: {device_id: blob / JSON dict / file} remembered for cameras."""
    if isinstance(src, (str, os.PathLike)) and Path(src).is_dir():
        paths = sorted(p for p in Path(src).rglob("*") if not any(x.startswith((".", "_")) for x in
                                                                   p.relative_to(src).parts))
    else:
        paths = [Path(p) for p in src]
    mp4s = [p for p in paths if p.suffix == ".mp4" and p.is_file() and not p.name.startswith(".")]
    done: set[Path] = set()
    reports: list[Report] = []
    by_marker: dict[Path, list[Report]] = {}
    for p in mp4s:
        c = companions(p)
        side = [s for s in c.sidecars if s not in done]
        if side and encryption(p) is None:       # (an encrypted take's sidecars are ciphertext: never touched)
            repair_sidecars(side, dry_run=dry_run)
        done.update(side)
        cal = None
        if calibrations:
            blob, _src = find_calibration(p, calibrations)
            cal = blob if blob else None
        r = repair_mp4(p, marker_boot_id=read_marker(c.marker) if c.marker is not None else None,
                       calibration=cal, dry_run=dry_run)
        reports.append(r)
        if c.marker is not None:
            by_marker.setdefault(c.marker, []).append(r)
    for marker, reps in by_marker.items():
        if remove_marker and not dry_run and all(r.ok for r in reps):
            marker.unlink(missing_ok=True)
    return reports


# =========================================================================== CLI
def main(argv: list[str] | None = None) -> int:
    """``python -m trinet_tools.repair classify|tables|repair FILE...`` (tables: the JSON a port's
    oracle compares with; repair: the reports, as JSON)."""
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[0] not in ("classify", "tables", "repair"):
        print("usage: python -m trinet_tools.repair classify|tables|repair FILE...", file=sys.stderr)
        return 2
    out = []
    for f in argv[1:]:
        if argv[0] == "classify":
            out.append({"file": f, "case": classify(f)})
        elif argv[0] == "tables":
            out.append({"file": f, **tables_dict(f)})
        else:
            out.append(repair_mp4(f).to_dict())
    print(json.dumps(out if len(out) > 1 else out[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
