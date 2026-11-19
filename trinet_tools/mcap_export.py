# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""Convert a Trinet recording - one camera (mono or stereo) or a wrist kit, whole or a time window - to MCAP.

The file holds ROS 2 messages (CDR), so it opens in Foxglove and replays with ROS 2 tools; its exact bytes are
specified in ``docs/mcap.md`` ("trinet-mcap/1"), so Studio's browser writes the same file from the same inputs.

    from trinet_tools.mcap_export import export_files
    report = export_files(["take_folder/"], "out.mcap")                       # every camera of a kit
    report = export_files(files, "split001.mcap", t0_ns=t0, t1_ns=t1,           # a split, no cutting first
                          roles={"cae8dabe": "head"}, calibration={"cae8dabe": "rig.json"})

    python -m trinet_tools.mcap_export take_folder/ -o take.mcap [--t0-ns N --t1-ns N]
    python -m trinet_tools.mcap_export oracle FILES... [--t0-ns N] [--t1-ns N] [-o OUT|-]   # the spec, exactly

Topics (single camera / kit):

    /cam0/video  /head/cam0/video  /wrist_left/video     foxglove_msgs/msg/CompressedVideo (h264 | h265)
    .../camera_info                                      sensor_msgs/msg/CameraInfo, at every keyframe
    .../frame_info                                       trinet_msgs/msg/FrameInfo, every frame
    /imu  /head/imu  /wrist_left/imu                     sensor_msgs/msg/Imu
    /imu/mag  /head/imu/mag ...                          sensor_msgs/msg/MagneticField (live magnetometer)
    /tf_static                                           tf2_msgs/msg/TFMessage, one per device

Every time is on the take's master clock (the head camera's clock in a kit), in ns. Video is copied, never
re-encoded: each frame's NAL units become one Annex B access unit (start codes instead of lengths; the parameter
sets before a keyframe that has none), with no external tool. Pure Python + NumPy; memory stays constant (one open
4 MiB chunk) whatever the length of the recording.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import re
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import calib_blob
from . import cut as CUT
from . import mcap_writer as W
from . import mp4 as M
from .reader import read_vts

NS = 1_000_000_000
FORMAT = "trinet-mcap/1"
KEY_SEI_UUID = b"TRINETSDENCKEYv1"
CODECS = {b"avc1": "h264", b"avc3": "h264", b"hvc1": "h265", b"hev1": "h265"}
ROLE_RANK = {"head": 0, "wrist_left": 1, "wrist_right": 2}
ROLE_RE = re.compile(r"^[a-z0-9_]+$")
IMU_HEADER = 64
IMU_BLOCK = 8192             # IMU samples packed at a time
TIMING_FRAME_CENTERED, TIMING_READOUT_VALID, TIMING_PHASE_UNLOCKED = 0x08, 0x04, 0x10

S_VIDEO = "foxglove_msgs/msg/CompressedVideo"
S_INFO = "sensor_msgs/msg/CameraInfo"
S_FRAME = "trinet_msgs/msg/FrameInfo"
S_IMU = "sensor_msgs/msg/Imu"
S_MAG = "sensor_msgs/msg/MagneticField"
S_TF = "tf2_msgs/msg/TFMessage"


class ExportError(ValueError):
    """A recording that cannot be exported as asked (the message is plain language)."""


# --------------------------------------------------------------------------------------------- message definitions
_SEP = "=" * 80 + "\n"
_TIME = "MSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n"
_HEADER = "MSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n"
_VEC3 = "MSG: geometry_msgs/Vector3\nfloat64 x\nfloat64 y\nfloat64 z\n"
_QUAT = "MSG: geometry_msgs/Quaternion\nfloat64 x\nfloat64 y\nfloat64 z\nfloat64 w\n"


def _msgdef(body: str, *deps: str) -> str:
    return body + "".join(_SEP + d for d in deps)


MSGDEFS = {
    S_VIDEO: _msgdef("builtin_interfaces/Time timestamp\nstring frame_id\nuint8[] data\nstring format\n", _TIME),
    S_INFO: _msgdef(
        "std_msgs/Header header\nuint32 height\nuint32 width\nstring distortion_model\n"
        "float64[] d\nfloat64[9] k\nfloat64[9] r\nfloat64[12] p\nuint32 binning_x\n"
        "uint32 binning_y\nsensor_msgs/RegionOfInterest roi\n",
        _HEADER, _TIME,
        "MSG: sensor_msgs/RegionOfInterest\nuint32 x_offset\nuint32 y_offset\n"
        "uint32 height\nuint32 width\nbool do_rectify\n"),
    S_FRAME: _msgdef(
        "# Per-frame timing for one camera. header.stamp is the frame time used on\n"
        "# /camN/video. For a rolling shutter, row r was exposed at\n"
        "#   header.stamp + (r - r_ref) * readout_time_us / height\n"
        "# with r_ref = height/2 when frame_centered, else 0 (top row).\n"
        "std_msgs/Header header\nuint32 frame_number\nuint32 exposure_us\n"
        "uint32 readout_time_us\nbool rolling_shutter\nbool frame_centered\n"
        "bool phase_locked\nuint64 device_sof_ns\n",
        _HEADER, _TIME),
    S_IMU: _msgdef(
        "std_msgs/Header header\ngeometry_msgs/Quaternion orientation\n"
        "float64[9] orientation_covariance\ngeometry_msgs/Vector3 angular_velocity\n"
        "float64[9] angular_velocity_covariance\ngeometry_msgs/Vector3 linear_acceleration\n"
        "float64[9] linear_acceleration_covariance\n",
        _HEADER, _TIME, _QUAT, _VEC3),
    S_MAG: _msgdef(
        "std_msgs/Header header\ngeometry_msgs/Vector3 magnetic_field\n"
        "float64[9] magnetic_field_covariance\n",
        _HEADER, _TIME, _VEC3),
    S_TF: _msgdef(
        "geometry_msgs/TransformStamped[] transforms\n",
        "MSG: geometry_msgs/TransformStamped\nstd_msgs/Header header\n"
        "string child_frame_id\ngeometry_msgs/Transform transform\n",
        _HEADER, _TIME,
        "MSG: geometry_msgs/Transform\ngeometry_msgs/Vector3 translation\n"
        "geometry_msgs/Quaternion rotation\n",
        _VEC3, _QUAT),
}


# --------------------------------------------------------------------------------------------- times (spec 2.)
def monotone(m: np.ndarray, carry: int = 0, start: int = 0) -> tuple[np.ndarray, int]:
    """``s[0] = max(m[0], 0)``, ``s[j] = max(m[j], s[j-1] + 1)`` (spec 2.1), for a block whose first element has
    global index ``start``; ``carry`` = the running max of ``s[j] - j`` before the block (0 at the start)."""
    m = np.asarray(m, dtype=np.int64)
    if not len(m):
        return m, carry
    idx = np.arange(start, start + len(m), dtype=np.int64)
    a = np.maximum.accumulate(np.maximum(m - idx, np.int64(carry)))
    return a + idx, int(a[-1])


class ClockMap:
    """Device clock -> master clock through a video's frames (spec 2.2)."""

    def __init__(self, local: np.ndarray, g: np.ndarray):
        x, off = [], []
        last = None
        for t, gg in zip(local.tolist(), g.tolist()):
            if t > 0 and (last is None or t > last):
                x.append(t)
                off.append(gg - t)
                last = t
        self.x = np.array(x, dtype=np.int64)
        self.off = np.array(off, dtype=np.int64)

    def offset(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.int64)
        x, off = self.x, self.off
        if not len(x):
            return np.zeros(len(t), np.int64)
        out = np.empty(len(t), np.int64)
        lo, hi = t <= x[0], t >= x[-1]
        out[lo] = off[0]
        out[hi & ~lo] = off[-1]
        mid = ~(lo | hi)
        if np.any(mid):
            tm = t[mid]
            j = np.searchsorted(x, tm, side="right") - 1
            d_off = off[j + 1] - off[j]
            dt = tm - x[j]
            span = x[j + 1] - x[j]
            big = (d_off != 0) & (np.abs(d_off) > (np.int64(1) << 62) // np.maximum(dt, 1))
            r = off[j] + (d_off * np.where(big, 0, dt)) // span
            if np.any(big):     # (exact integers where a 64-bit product could overflow)
                for k in np.flatnonzero(big):
                    r[k] = int(off[j[k]]) + (int(d_off[k]) * int(dt[k])) // int(span[k])
            out[mid] = r
        return out

    def master(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.int64)
        return t + self.offset(t)


# --------------------------------------------------------------------------------------------- video (spec 3.4)
def _children(b: bytes, start: int, end: int):
    o = start
    while o + 8 <= end:
        (sz,) = struct.unpack_from(">I", b, o)
        if sz < 8 or o + sz > end:
            break
        yield b[o + 4:o + 8], o, sz
        o += sz


def codec_config(stsd: bytes) -> tuple[str, int, int, int, list[bytes], bytes]:
    """(codec, width, height, NAL length size, parameter sets, sample entry fourcc) of a video ``stsd`` box."""
    entry_size = struct.unpack_from(">I", stsd, 16)[0] if len(stsd) >= 20 else 0
    entry = stsd[16:16 + entry_size]
    fourcc = entry[4:8]
    codec = CODECS.get(fourcc)
    if codec is None or len(entry) < 86:
        raise ExportError(f"the video codec ({fourcc.decode('latin1', 'replace')}) is not H.264 or H.265")
    width, height = struct.unpack_from(">HH", entry, 32)
    want = b"avcC" if codec == "h264" else b"hvcC"
    cfg = None
    for kind, o, sz in _children(entry, 86, len(entry)):
        if kind == want:
            cfg = entry[o + 8:o + sz]
            break
    if cfg is None:
        return codec, width, height, 4, [], fourcc
    ps: list[bytes] = []
    if codec == "h264":
        size = (cfg[4] & 3) + 1 if len(cfg) > 4 else 4
        p = 6
        if len(cfg) > 5:
            for _ in range(cfg[5] & 0x1F):
                if p + 2 > len(cfg):
                    break
                (n,) = struct.unpack_from(">H", cfg, p)
                if p + 2 + n > len(cfg):
                    p = len(cfg) + 1
                    break
                ps.append(bytes(cfg[p + 2:p + 2 + n]))
                p += 2 + n
            if p < len(cfg):
                n_pps = cfg[p]
                p += 1
                for _ in range(n_pps):
                    if p + 2 > len(cfg):
                        break
                    (n,) = struct.unpack_from(">H", cfg, p)
                    if p + 2 + n > len(cfg):
                        break
                    ps.append(bytes(cfg[p + 2:p + 2 + n]))
                    p += 2 + n
    else:
        size = (cfg[21] & 3) + 1 if len(cfg) > 21 else 4
        p = 23
        n_arrays = cfg[22] if len(cfg) > 22 else 0
        stop = False
        for _ in range(n_arrays):
            if stop or p + 3 > len(cfg):
                break
            (count,) = struct.unpack_from(">H", cfg, p + 1)
            p += 3
            for _ in range(count):
                if p + 2 > len(cfg):
                    stop = True
                    break
                (n,) = struct.unpack_from(">H", cfg, p)
                if p + 2 + n > len(cfg):
                    stop = True
                    break
                ps.append(bytes(cfg[p + 2:p + 2 + n]))
                p += 2 + n
    return codec, width, height, size, ps, fourcc


START = b"\x00\x00\x00\x01"
_NEED = {"h264": {7, 8}, "h265": {32, 33, 34}}


def nal_type(codec: str, nal: bytes) -> int:
    return nal[0] & 0x1F if codec == "h264" else (nal[0] >> 1) & 0x3F


def annexb(sample: bytes, size: int, codec: str, sync: bool, ps: list[bytes]) -> bytes:
    """One MP4 sample (length-prefixed NAL units) as an Annex B access unit (spec 3.4)."""
    nals = []
    o, n_all = 0, len(sample)
    mv = memoryview(sample)
    while o + size <= n_all:
        n = int.from_bytes(mv[o:o + size], "big")
        o += size
        nal = mv[o:min(o + n, n_all)]
        o += n
        if len(nal):
            nals.append(nal)
    if sync and ps:
        have = {nal_type(codec, x) for x in nals}
        if not _NEED[codec] <= have:
            nals = [memoryview(p) for p in ps if p] + nals
    parts = []
    for x in nals:
        parts.append(START)
        parts.append(x)
    return b"".join(parts)


# --------------------------------------------------------------------------------------------- calibration (spec 4.)
def _num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _matrix(v):
    if not isinstance(v, list) or len(v) < 3:
        return None
    rows = []
    for r in v[:3]:
        if not isinstance(r, list) or len(r) < 4:
            return None
        vals = [_num(x) for x in r[:4]]
        if any(x is None for x in vals):
            return None
        rows.append(vals)
    return rows + [[0, 0, 0, 1]]


def _camera(intr, timeshift) -> dict | None:
    if not isinstance(intr, dict):
        return None
    model = intr.get("model", "radtan")
    if not isinstance(model, str):
        return None
    size = intr.get("image_size")
    if not isinstance(size, list) or len(size) != 2:
        return None
    wh = []
    for s in size:
        f = _num(s)
        if f is None or f < 0 or f != int(f):
            return None
        wh.append(int(f))
    vals = {k: _num(intr.get(k)) for k in ("fx", "fy", "cx", "cy")}
    if any(v is None for v in vals.values()):
        return None
    dist = intr.get("distortion", [])
    if not isinstance(dist, list) or any(_num(x) is None for x in dist):
        return None
    return {"model": model, "image_size": wh, "fx": vals["fx"], "fy": vals["fy"], "cx": vals["cx"],
            "cy": vals["cy"], "distortion": [float(x) for x in dist], "timeshift_cam_imu_s": _num(timeshift)}


def normalise_calibration(obj) -> dict | None:
    """The normalised calibration of a parsed calibration JSON object or an unpacked TBLC blob (spec 4.), None when
    it is not one."""
    if not isinstance(obj, dict):
        return None
    cams = []
    ext = obj.get("extrinsics") if isinstance(obj.get("extrinsics"), dict) else {}
    if isinstance(obj.get("cameras"), list):
        for c in obj["cameras"]:
            cam = _camera(c.get("intrinsics") if isinstance(c, dict) else None,
                          c.get("timeshift_cam_imu_s") if isinstance(c, dict) else None)
            if cam is None:
                return None
            cams.append(cam)
    elif isinstance(obj.get("intrinsics"), dict):
        ts = obj["timeshift_cam_imu_s"] if "timeshift_cam_imu_s" in obj else ext.get("timeshift_cam_imu_s")
        cam = _camera(obj["intrinsics"], ts)
        if cam is None:
            return None
        cams.append(cam)
    if not cams:
        return None
    if "T_cam0_imu" in obj:
        t_ci = _matrix(obj["T_cam0_imu"])
    elif "T_cam_imu" in obj:
        t_ci = _matrix(obj["T_cam_imu"])
    elif "T_cam_imu" in ext and ext.get("valid") is not False:
        t_ci = _matrix(ext["T_cam_imu"])
    else:
        t_ci = None
    t_10 = _matrix(obj.get("T_cam1_cam0"))
    imu = None
    if isinstance(obj.get("imu"), dict):
        im = obj["imu"]
        nm = im.get("noise_model") if isinstance(im.get("noise_model"), dict) else {}
        imu = {}
        for k in ("gyro_noise_density", "accel_noise_density", "gyro_random_walk", "accel_random_walk"):
            v = _num(im.get(k))
            imu[k] = v if v is not None else _num(nm.get(k))
    return {"cameras": cams, "T_cam0_imu": t_ci, "T_cam1_cam0": t_10, "imu": imu}


def read_calibration_file(path) -> tuple[dict | None, str | None]:
    """(normalised calibration, file text) of a calibration JSON file; (None, None) when it is not one."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None, None
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        text = raw.decode("utf-8")
        obj = json.loads(text)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None, None
    return normalise_calibration(obj), text


def blob_calibration(blob: bytes | None) -> dict | None:
    if not blob or len(blob) not in (calib_blob.BLOB_SIZE, calib_blob.BLOB_SIZE_V2) or blob[:4] != b"TBLC":
        return None
    try:
        return normalise_calibration(calib_blob.unpack(bytes(blob)))
    except (ValueError, struct.error):
        return None


# --------------------------------------------------------------------------------------------- the plan
@dataclass
class Video:
    files: CUT.VideoFiles
    index: int                          # 0 = _L / mono, 1 = _R
    movie: M.Movie
    track: M.Track
    codec: str
    width: int
    height: int
    nal_size: int
    ps: list[bytes]
    local: np.ndarray                   # device clock per frame
    g: np.ndarray                       # master clock per frame (spec 2.1; + the legacy timeshift option)
    g_clock: np.ndarray                 # master clock per frame (the device -> master map, never shifted)
    s: np.ndarray                       # stamps
    nf: int
    k0: int = 0
    k1: int = 0
    frame_numbers: np.ndarray | None = None
    exposure: np.ndarray | None = None
    readout: np.ndarray | None = None
    flags: np.ndarray | None = None
    shutter: str = "unknown"
    readout_us: int = 0
    centered: bool = False
    vts_header: object = None
    topic: str = ""
    frame_id: str = ""

    @property
    def frames(self) -> int:
        return max(self.k1 - self.k0, 0)

    @property
    def sync(self) -> np.ndarray:
        s = self.track.sync
        return np.ones(self.track.n, bool) if s is None else s


@dataclass
class Device:
    cam: CUT.CameraFiles
    role: str
    videos: list[Video]
    stereo: bool
    imu: Path | None = None
    imu_version: int = 0
    imu_rate: int = 0
    imu_flags: int = 0
    imu_device_id: bytes = b""
    mag: bool = False
    calib: dict | None = None
    calib_source: str = "none"          # file | embedded | none
    calib_file: Path | None = None
    calib_text: str | None = None
    meta: dict | None = None            # the first video's tmfm JSON
    prefix: str = ""                    # "" (single) / "/<role>"
    imu_frame: str = "imu"
    clock: ClockMap | None = None

    @property
    def tag(self) -> str | None:
        return self.cam.device_tag

    def cam_frame(self, c: int) -> str:
        return f"{self.prefix[1:]}/cam{c}" if self.prefix else f"cam{c}"


@dataclass
class Plan:
    devices: list[Device]
    kit: bool
    t0: int | None
    t1: int | None
    w0: int | None = None
    w1: int | None = None
    local_clock: bool = False
    notes: list[str] = field(default_factory=list)


def _lookup(d: dict | None, dev: CUT.CameraFiles):
    if not d:
        return None
    for k in (dev.device_tag, dev.base):
        if k and k in d:
            return d[k]
    return None


def _encrypted(vf: CUT.VideoFiles, cam: CUT.CameraFiles, movie: M.Movie, track: M.Track) -> bool:
    m = re.match(r"^(?P<base>.+)_[LR]$", vf.mp4.stem)
    for stem in {vf.mp4.stem, m.group("base") if m else vf.mp4.stem, cam.base}:
        if (vf.mp4.parent / f"{stem}.tkey").exists():
            return True
    if track.n:
        with open(vf.mp4, "rb") as f:
            f.seek(int(track.offsets[0]))
            if KEY_SEI_UUID in f.read(int(track.sizes[0])):
                return True
    for p, magic, header in ((vf.vts, b"TRIVTS01", 32), (cam.imu, b"TRIMU001", IMU_HEADER)):
        if p is not None and p.stat().st_size >= header:
            with open(p, "rb") as f:
                if f.read(8) != magic:          # (a sidecar at least a header long without its magic: ciphertext)
                    return True
    return False


def _shutter(v: Video) -> None:
    ro, fl = v.readout, v.flags
    if ro is not None and len(ro) and np.any(ro > 0):
        v.shutter = "rolling"
        v.readout_us = int(ro[np.flatnonzero(ro > 0)[0]])
        v.centered = bool(int(fl[0]) & TIMING_FRAME_CENTERED) if fl is not None and len(fl) else False
    elif fl is not None and len(fl) and int(fl[0]) & TIMING_READOUT_VALID and ro is not None and np.all(ro == 0):
        v.shutter = "global"


def _plan_video(vf: CUT.VideoFiles, cam: CUT.CameraFiles, index: int, t0, t1, local_clock: bool,
                timeshift_ns: int = 0) -> Video:
    name = vf.mp4.name
    try:
        movie = M.read_movie(vf.mp4)
    except M.Mp4Error as e:
        raise ExportError(str(e)) from None
    vids = [t for t in movie.tracks if t.handler == b"vide"]
    if len(vids) != 1:
        raise ExportError(f"{name}: expected one video track, found {len(vids)}")
    tr = vids[0]
    if tr.has_composition_offsets:
        raise ExportError(f"{name}: the video uses B-frames (reordered frames), which MCAP players can't show")
    if _encrypted(vf, cam, movie, tr):
        raise ExportError(f"{name}: this recording is encrypted by the camera; decrypt it first")
    try:
        codec, w, h, size, ps, _fourcc = codec_config(tr.stsd)
    except ExportError as e:
        raise ExportError(f"{name}: {e}") from None
    if vf.vts is None:
        raise ExportError(f"{name}: its frame-time file (.vts) is missing")
    try:
        vd = read_vts(str(vf.vts))
    except (ValueError, OSError, struct.error) as e:
        raise ExportError(f"{vf.vts.name}: the frame-time file can't be read ({e})") from None
    local = vd.best_timestamps_ns.astype(np.int64)
    g_clock = local.copy() if local_clock else vd.global_sof_ns().astype(np.int64)
    g = g_clock + np.int64(timeshift_ns) if timeshift_ns else g_clock
    nf = min(tr.n, len(g))
    s, _ = monotone(g)
    v = Video(vf, index, movie, tr, codec, int(w), int(h), size, ps, local, g, g_clock, s, nf,
              frame_numbers=vd.frame_numbers, exposure=vd.exposure_us, readout=vd.readout_time_us,
              flags=vd.timing_flags, vts_header=vd.header)
    _shutter(v)
    if nf == 0:
        return v
    if t0 is None and t1 is None:
        v.k0, v.k1 = 0, nf
        return v
    lo = -(1 << 63) if t0 is None else int(t0)
    hi = (1 << 63) - 1 if t1 is None else int(t1)
    run = np.maximum.accumulate(g[:nf])
    keys = np.flatnonzero(v.sync[:nf])
    if not len(keys):
        raise ExportError(f"{name}: the video has no keyframe")
    before = keys[run[keys] <= lo]
    k0 = int(before[-1]) if len(before) else int(keys[0])
    k1 = int(np.searchsorted(run, hi, side="left"))
    if int(np.searchsorted(run, lo, side="left")) >= k1:
        return v
    v.k0, v.k1 = k0, max(k1, k0)
    return v


def _roles(cams: list[CUT.CameraFiles], roles: dict | None) -> list[str]:
    out: list[str | None] = []
    for cam in cams:
        r = _lookup(roles, cam)
        if r is None:
            folder = cam.videos[0].mp4.parent.name.lower()
            r = "head" if "head" in folder else "wrist_left" if "left" in folder else \
                "wrist_right" if "right" in folder else None
        out.append(r)
    n = 0
    for i, cam in enumerate(cams):
        if out[i] is None:
            stereo = any(v.eye for v in cam.videos)
            if stereo and "head" not in out:
                out[i] = "head"
            else:
                n += 1
                out[i] = f"camera_{cam.device_tag}" if cam.device_tag else f"camera_{n}"
    for r in out:
        if not ROLE_RE.match(r):
            raise ExportError(f"the camera role {r!r} is not a name of lower-case letters, digits and _")
    for r in out:
        if out.count(r) > 1:
            raise ExportError(f"two cameras have the role {r}")
    return out


def _read_imu_header(dev: Device) -> None:
    p = dev.cam.imu
    if p is None:
        return
    with open(p, "rb") as f:
        h = f.read(IMU_HEADER)
    if len(h) < IMU_HEADER or h[:8] != b"TRIMU001":
        return
    dev.imu = p
    dev.imu_version, dev.imu_rate = struct.unpack_from("<II", h, 8)
    dev.imu_flags = struct.unpack_from("<I", h, 36)[0]
    dev.imu_device_id = h[40:56]
    dev.mag = dev.imu_version >= 5 and bool(dev.imu_flags & 0x2)


def _calibrate(dev: Device, calibration: dict | None) -> None:
    need = 2 if dev.stereo else 1
    explicit = _lookup(calibration, dev.cam)
    if explicit is not None:
        cal, text = read_calibration_file(explicit)
        if cal is None:
            raise ExportError(f"{Path(explicit).name}: not a calibration file this tool can read")
        dev.calib, dev.calib_source, dev.calib_file, dev.calib_text = cal, "file", Path(explicit), text
        return
    for p in dev.cam.extras:
        cal, text = read_calibration_file(p)
        if cal is not None and len(cal["cameras"]) >= need:
            dev.calib, dev.calib_source, dev.calib_file, dev.calib_text = cal, "file", p, text
            return
    cal = blob_calibration(dev.videos[0].movie.udta(b"tmfc"))
    if cal is not None:
        dev.calib, dev.calib_source = cal, "embedded"


def _tmfm(movie: M.Movie) -> dict | None:
    raw = movie.udta(b"tmfm")
    if not raw:
        return None
    try:
        d = json.loads(bytes(raw).decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    return d if isinstance(d, dict) else None


def plan(files, t0_ns: int | None = None, t1_ns: int | None = None, roles: dict | None = None,
         calibration: dict | None = None, *, local_clock: bool = False, apply_timeshift: bool = False) -> Plan:
    """What an export of these files holds (spec 1.-4.). ``files``: a folder (searched recursively), a path or a
    list of paths."""
    if t0_ns is not None and t1_ns is not None and int(t1_ns) <= int(t0_ns):
        raise ExportError("the window ends before it starts")
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    paths: list[Path] = []
    for p in files:
        p = Path(p)
        if p.is_dir():
            paths += sorted(q for q in p.rglob("*") if q.is_file())
        else:
            paths.append(p)
    cams = CUT.group_files(paths)
    if not cams:
        raise ExportError("no Trinet recording found (no .mp4 with its .vts)")
    role_names = _roles(cams, roles)
    devs = []
    for cam, role in zip(cams, role_names):
        stereo = any(v.eye for v in cam.videos)
        dev = Device(cam, role, [], stereo)
        devs.append(dev)
    devs.sort(key=lambda d: (ROLE_RANK.get(d.role, 3), d.role.encode()))
    kit = len(devs) > 1
    for dev in devs:
        dev.prefix = f"/{dev.role}" if kit else ""
        dev.imu_frame = f"{dev.role}/imu" if kit else "imu"
        # timeshift (legacy option, not in the spec): the camera's calibrated shift, t_imu = t_cam + ts
        for vf in dev.cam.videos:
            idx = 1 if vf.eye == "R" else 0
            dev.videos.append(_plan_video(vf, dev.cam, idx, t0_ns, t1_ns, local_clock))
        _read_imu_header(dev)
        _calibrate(dev, calibration)
        if apply_timeshift and dev.calib:
            for i, vf in enumerate(dev.cam.videos):
                cams_cal = dev.calib["cameras"]
                c = dev.videos[i].index
                ts = cams_cal[c]["timeshift_cam_imu_s"] if c < len(cams_cal) else None
                if ts:
                    dev.videos[i] = _plan_video(vf, dev.cam, c, t0_ns, t1_ns, local_clock,
                                                math.floor(ts * 1e9 + 0.5))
        dev.meta = _tmfm(dev.videos[0].movie)
        dev.clock = ClockMap(dev.videos[0].local, dev.videos[0].g_clock)
        for v in dev.videos:
            base = (f"{dev.prefix}/cam{v.index}" if dev.stereo else dev.prefix) if kit else f"/cam{v.index}"
            v.topic = base
            v.frame_id = dev.cam_frame(v.index)
    out = Plan(devs, kit, None if t0_ns is None else int(t0_ns), None if t1_ns is None else int(t1_ns),
               local_clock=local_clock)
    live = [v for d in devs for v in d.videos if v.frames]
    if not live:
        raise ExportError("no camera has a frame in this time window" if (t0_ns is not None or t1_ns is not None)
                          else "the recording has no video frames")
    if out.t0 is not None or out.t1 is not None:
        firsts = [int(v.s[v.k0]) for v in live]
        out.w0 = min(firsts + ([out.t0] if out.t0 is not None else [])) if out.t0 is not None else None
        out.w1 = out.t1
    for d in devs:
        for v in d.videos:
            if v.nf < v.track.n:
                out.notes.append(f"{v.files.mp4.name}: the video has {v.track.n} frames, its .vts {len(v.g)}; "
                                 f"the last {v.track.n - v.nf} have no time and are left out")
    return out


# --------------------------------------------------------------------------------------------- metadata (spec 5.)
def _device_record(d: Device) -> dict[str, str]:
    v0 = d.videos[0]
    h = v0.vts_header
    rec = {"base": d.cam.base, "role": d.role, "files": ",".join(v.files.mp4.name for v in d.videos),
           "codec": v0.codec, "width": str(v0.width), "height": str(v0.height),
           "frames": ",".join(str(v.frames) for v in d.videos),
           "first_frame": ",".join(str(v.k0 if v.frames else 0) for v in d.videos),
           "shutter": v0.shutter, "readout_time_us": str(v0.readout_us),
           "frame_centered": "true" if v0.centered else "false",
           "calibration": d.calib_source, "topic_prefix": d.prefix}
    if h.version >= 3:
        rec["sync"] = "master" if h.sync_flags & 0x2 else "synced" if h.sync_flags & 0x1 else "not synced"
        rec["sync_quality_us"] = str(h.sync_quality_us)
        rec["master_clock_offset_ns"] = str(h.master_clock_offset_ns)
    else:
        rec["sync"] = "not synced"
    meta = d.meta or {}
    dev_id = meta.get("device_id")
    if isinstance(dev_id, str) and dev_id:
        rec["device_id"] = dev_id
    elif d.imu is not None and any(d.imu_device_id):
        rec["device_id"] = d.imu_device_id.hex()
    if d.tag:
        rec["device_tag"] = d.tag
    for k in ("fw_version", "hw_generation"):
        if isinstance(meta.get(k), str) and meta[k]:
            rec[k] = meta[k]
    if d.imu is not None:
        rec["imu_rate_hz"] = str(d.imu_rate)
        rec["magnetometer"] = "true" if d.mag else "false"
    if d.calib_file is not None:
        rec["calibration_file"] = d.calib_file.name
    return rec


def _calib_record(d: Device) -> dict[str, str]:
    rec = {"source": d.calib_source, "json": W.canonical_json(d.calib)}
    if d.calib_source == "file":
        rec["file"] = d.calib_file.name
        if d.calib_text is not None:
            rec["file_text"] = d.calib_text
    return rec


def metadata_records(p: Plan) -> list[tuple[str, dict[str, str]]]:
    common = {"format": FORMAT, "clock": "device" if p.local_clock else "master"}
    if p.t0 is not None:
        common["t0_ns"] = str(p.t0)
    if p.t1 is not None:
        common["t1_ns"] = str(p.t1)
    if not p.kit:
        d = p.devices[0]
        out = [("trinet", {**_device_record(d), **common})]
        if d.calib:
            out.append(("trinet_calibration", _calib_record(d)))
        return out
    kit = {**common, "devices": ",".join(d.role for d in p.devices)}
    for d in p.devices:
        r = _device_record(d)
        for k in ("base", "device_tag", "sync", "sync_quality_us", "topic_prefix"):
            if k in r:
                kit[f"{d.role}.{k}"] = r[k]
    out = [("trinet_kit", kit)]
    for d in p.devices:
        out.append((f"trinet_{d.role}", _device_record(d)))
        if d.calib:
            out.append((f"trinet_calibration_{d.role}", _calib_record(d)))
    return out


# --------------------------------------------------------------------------------------------- streams (spec 3.)
def _video_stream(v: Video, cid: int, fd: int):
    tr = v.track
    sync = v.sync
    seq = 0
    for i in range(v.k0, v.k1):
        sample = os.pread(fd, int(tr.sizes[i]), int(tr.offsets[i]))
        if len(sample) != int(tr.sizes[i]):
            raise ExportError(f"{v.files.mp4.name}: the video file ends early (frame {i})")
        au = annexb(sample, v.nal_size, v.codec, bool(sync[i]), v.ps)
        yield int(v.s[i]), cid, seq, W.compressed_video(int(v.s[i]), v.frame_id, au, v.codec)
        seq += 1


def _frame_info_stream(v: Video, cid: int):
    hv = v.vts_header.version
    rolling = v.shutter == "rolling"
    centered = v.centered
    for seq, i in enumerate(range(v.k0, v.k1)):
        expo = int(v.exposure[i]) if hv >= 4 and v.exposure is not None else 0
        ro = int(v.readout[i]) if hv >= 4 and v.readout is not None else 0
        locked = not (int(v.flags[i]) & TIMING_PHASE_UNLOCKED) if hv >= 4 and v.flags is not None else True
        t = int(v.s[i])
        yield t, cid, seq, W.frame_info(t, v.frame_id, int(v.frame_numbers[i]), expo, ro, rolling, centered,
                                        locked, int(v.local[i]))


def _camera_info_stream(v: Video, cam: dict, cid: int):
    model = "equidistant" if cam["model"] == "equidistant" else "plumb_bob"
    d = list(cam["distortion"])
    if model == "plumb_bob":
        d = (d + [0.0] * 5)[:5]
    w, h = cam["image_size"]
    sync = v.sync
    seq = 0
    for i in range(v.k0, v.k1):
        if sync[i]:
            t = int(v.s[i])
            yield t, cid, seq, W.camera_info(t, v.frame_id, w, h, model, d, cam["fx"], cam["fy"], cam["cx"],
                                             cam["cy"])
            seq += 1


def _imu_rows(dev: Device):
    """(first index, rows (n, sample size) uint8) blocks of the device's .imu."""
    ss = 44 if dev.imu_version == 1 else 76 if dev.imu_version == 2 else 80
    n = (dev.imu.stat().st_size - IMU_HEADER) // ss
    if n <= 0:
        return
    with open(dev.imu, "rb", buffering=0) as f:       # (read block by block: memory stays the same for any length)
        for a in range(0, n, IMU_BLOCK):
            b = min(a + IMU_BLOCK, n)
            raw = os.pread(f.fileno(), (b - a) * ss, IMU_HEADER + a * ss)
            if len(raw) != (b - a) * ss:
                return
            yield a, np.frombuffer(raw, np.uint8).reshape(b - a, ss)


def _in_window(t: np.ndarray, w0, w1) -> np.ndarray:
    keep = np.ones(len(t), bool)
    if w0 is not None:
        keep &= t >= w0
    if w1 is not None:
        keep &= t < w1
    return keep


def _imu_cov(dev: Device):
    imu = (dev.calib or {}).get("imu") or {}
    rate = dev.imu_rate

    def cov(nd):
        if nd is None or rate == 0:
            return [0.0] * 9
        v = (nd * nd) * rate
        return [v, 0.0, 0.0, 0.0, v, 0.0, 0.0, 0.0, v]

    return cov(imu.get("gyro_noise_density")), cov(imu.get("accel_noise_density"))


def _imu_stream(dev: Device, cid: int, w0, w1):
    gc, ac = _imu_cov(dev)
    enc = W.ImuEncoder(dev.imu_frame, gc, ac)
    carry, seq = 0, 0
    for a, rows in _imu_rows(dev):
        t = rows[:, :8].copy().view("<u8").reshape(-1).astype(np.int64)
        f = rows[:, 8:32].copy().view("<f4").reshape(-1, 6)
        u, carry = monotone(dev.clock.master(t), carry, a)
        keep = np.flatnonzero(_in_window(u, w0, w1))
        if not len(keep):
            if w1 is not None and len(u) and u[-1] >= w1:
                return
            continue
        payloads = enc.many(u[keep], f[keep, 3:6], f[keep, 0:3])
        for k, pl in zip(u[keep].tolist(), payloads):
            yield k, cid, seq, pl
            seq += 1
        if w1 is not None and u[-1] >= w1:
            return


def _mag_stream(dev: Device, cid: int, w0, w1):
    carry, seq, k = 0, 0, 0
    prev_age, prev_mag = None, None
    for _a, rows in _imu_rows(dev):
        t = rows[:, :8].copy().view("<u8").reshape(-1).astype(np.int64)
        mag_b = rows[:, 32:44]
        age = rows[:, 76:80].copy().view("<f4").reshape(-1)
        have = age > 0
        prev_have = np.empty(len(age), bool)
        prev_have[1:] = age[:-1] > 0
        prev_have[0] = bool(prev_age > 0) if prev_age is not None else False
        changed = np.empty(len(age), bool)
        changed[1:] = np.any(mag_b[1:] != mag_b[:-1], axis=1)
        changed[0] = True if prev_mag is None else bool(np.any(mag_b[0] != prev_mag))
        new = have & (~prev_have | changed)
        if prev_age is None:
            new[0] = bool(have[0])
        prev_age, prev_mag = float(age[-1]), mag_b[-1].copy()
        idx = np.flatnonzero(new)
        if not len(idx):
            continue
        age_ns = np.trunc(age[idx].astype(np.float64) * 1000.0).astype(np.int64)
        mm = dev.clock.master(t[idx] - age_ns)
        v, carry = monotone(mm, carry, k)
        k += len(idx)
        mag = rows[idx, 32:44].copy().view("<f4").reshape(-1, 3).astype(np.float64)
        keep = np.flatnonzero(_in_window(v, w0, w1))
        for j in keep.tolist():
            tt = int(v[j])
            yield tt, cid, seq, W.magnetic_field(tt, dev.imu_frame, float(mag[j, 0]) / 1e6, float(mag[j, 1]) / 1e6,
                                                  float(mag[j, 2]) / 1e6)
            seq += 1
        if w1 is not None and len(v) and v[-1] >= w1:
            return


def _transforms(dev: Device, t: int) -> list:
    cal = dev.calib
    if not cal:
        return []
    out = []
    if cal.get("T_cam0_imu") is not None:
        T = cal["T_cam0_imu"]
        out.append((t, dev.cam_frame(0), dev.imu_frame, (T[0][3], T[1][3], T[2][3]), W.quaternion(T)))
    if dev.stereo and cal.get("T_cam1_cam0") is not None:
        T = W.rigid_inverse(cal["T_cam1_cam0"])
        out.append((t, dev.cam_frame(0), dev.cam_frame(1), (T[0][3], T[1][3], T[2][3]), W.quaternion(T)))
    return out


# --------------------------------------------------------------------------------------------- writing
def write(p: Plan, stream, metadata: list | None = None, progress=None) -> dict:
    """Writes the MCAP of plan ``p`` to a binary stream. Returns the report."""
    w = W.McapWriter(stream)
    for name, rec in metadata_records(p) + [(n, dict(r)) for n, r in (metadata or [])]:
        w.add_metadata(name, rec)
    schema_ids: dict[str, int] = {}
    topics: dict[int, str] = {}
    video_cids: set[int] = set()

    def channel(topic: str, schema: str) -> int:
        if schema not in schema_ids:
            schema_ids[schema] = w.add_schema(schema, "ros2msg", MSGDEFS[schema].encode())
        cid = w.add_channel(topic, schema_ids[schema], "cdr")
        topics[cid] = topic
        if schema == S_VIDEO:
            video_cids.add(cid)
        return cid

    tf_devs = [d for d in p.devices if _transforms(d, 0)]
    tf_cid = channel("/tf_static", S_TF) if tf_devs else None
    fds = []
    streams = []
    report = {"format": FORMAT, "kit": p.kit, "t0_ns": p.t0, "t1_ns": p.t1, "w0_ns": p.w0, "devices": [],
              "notes": list(p.notes)}
    try:
        for d in p.devices:
            dr = {"role": d.role, "base": d.cam.base, "device_tag": d.tag, "calibration": d.calib_source,
                  "calibration_file": d.calib_file.name if d.calib_file else None, "videos": []}
            for v in d.videos:
                cid_v = channel(f"{v.topic}/video", S_VIDEO)
                cams = (d.calib or {}).get("cameras") or []
                cid_i = channel(f"{v.topic}/camera_info", S_INFO) if v.index < len(cams) else None
                cid_f = channel(f"{v.topic}/frame_info", S_FRAME)
                if v.frames:
                    fd = os.open(v.files.mp4, os.O_RDONLY)
                    fds.append(fd)
                    streams.append(_video_stream(v, cid_v, fd))
                    if cid_i:
                        streams.append(_camera_info_stream(v, cams[v.index], cid_i))
                    streams.append(_frame_info_stream(v, cid_f))
                dr["videos"].append({"file": v.files.mp4.name, "eye": v.files.eye, "codec": v.codec,
                                     "frames": v.frames, "of_frames": v.nf, "first_frame": v.k0 if v.frames else None,
                                     "first_ns": int(v.s[v.k0]) if v.frames else None,
                                     "last_ns": int(v.s[v.k1 - 1]) if v.frames else None})
            if d.imu is not None:
                cid_m = channel(f"{d.prefix}/imu", S_IMU)
                streams.append(_imu_stream(d, cid_m, p.w0, p.w1))
                if d.mag:
                    streams.append(_mag_stream(d, channel(f"{d.prefix}/imu/mag", S_MAG), p.w0, p.w1))
            report["devices"].append(dr)
        # the first message of each stream: T_start, the /tf_static time (spec 3.3)
        heads = []
        for s in streams:
            first = next(s, None)
            if first is not None:
                heads.append((first, s))
        t_start = min(h[0] for h, _s in heads)
        merged = [_chain(h, s) for h, s in heads]
        if tf_cid is not None:
            tfm = [(t_start, tf_cid, k, W.tf_message(_transforms(d, t_start))) for k, d in enumerate(tf_devs)]
            merged.insert(0, iter(tfm))
        w.start_messages()
        total_frames = sum(v.frames for d in p.devices for v in d.videos) or 1
        done_frames = 0
        for t, cid, seq, payload in heapq.merge(*merged, key=lambda e: (e[0], e[1], e[2])):
            w.add_message(cid, t, payload, seq)
            if progress is not None and cid in video_cids:
                done_frames += 1
                if done_frames % 300 == 0:
                    progress(done_frames, total_frames)
        res = w.finish()
    finally:
        for fd in fds:
            os.close(fd)
    report.update(res)
    report["t_start_ns"] = t_start
    report["messages_per_topic"] = {topics[c]: n for c, n in sorted(w.counts.items())}
    report["topics"] = [topics[c] for c in sorted(topics)]
    return report


def _chain(first, s):
    yield first
    yield from s


def export_files(files, out, *, t0_ns: int | None = None, t1_ns: int | None = None, roles: dict | None = None,
                 calibration: dict | None = None, metadata: list | None = None, local_clock: bool = False,
                 apply_timeshift: bool = False, progress=None) -> dict:
    """Export ``files`` (a folder, a path or a list of paths) to the MCAP file ``out`` (written as ``out.part``
    and renamed when complete), or to a binary stream. Returns the report."""
    p = plan(files, t0_ns, t1_ns, roles, calibration, local_clock=local_clock, apply_timeshift=apply_timeshift)
    return export_plan(p, out, metadata, progress)


def export_plan(p: Plan, out, metadata: list | None = None, progress=None) -> dict:
    """``export_files`` of a plan made before (``plan``)."""
    tic = time.time()
    if hasattr(out, "write"):
        rep = write(p, out, metadata, progress)
    else:
        out = Path(out)
        tmp = out.with_name(out.name + ".part")
        try:
            with open(tmp, "wb", buffering=1 << 20) as f:
                rep = write(p, f, metadata, progress)
            os.replace(tmp, out)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        rep["file"] = str(out)
    rep["seconds"] = round(time.time() - tic, 3)
    return rep


# --------------------------------------------------------------------------------------------- command line
def _kv(items, what: str) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--{what} wants KEY=VALUE, not {it!r}")
        k, v = it.split("=", 1)
        out[k.strip().lower() if what == "role" and re.fullmatch(r"[0-9A-Fa-f]{8}", k.strip()) else k.strip()] = \
            v.strip()
    return out


def _metadata_args(items) -> list:
    out = []
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--metadata wants NAME=JSON, not {it!r}")
        name, js = it.split("=", 1)
        if js.startswith("@"):
            js = Path(js[1:]).read_text()
        d = json.loads(js)
        if not isinstance(d, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in d.items()):
            raise SystemExit("--metadata wants a JSON object of strings")
        out.append((name, d))
    return out


def legacy_files(recording: str) -> list[Path]:
    """The files of one recording named the old way (``scripts/to_mcap.py``): an ``.mp4`` / sidecar of it or
    ``dir/basename``. A video whose ``.vts`` / ``.imu`` sidecar is missing gets the copy embedded in it (TMF),
    written with links to its files in a temporary folder."""
    p = Path(recording)
    stem = p.stem if p.suffix else p.name
    base = stem[:-2] if stem.endswith(("_L", "_R")) else stem
    folder = p.parent
    if not folder.is_dir():
        raise ExportError(f"{folder} is not a folder")
    found = sorted(q for q in folder.iterdir() if q.is_file() and q.stem in (base, f"{base}_L", f"{base}_R"))
    mp4s = [q for q in found if q.suffix.lower() == ".mp4"]
    if not mp4s:
        raise ExportError(f"no video of {base} in {folder}")
    missing = [q for q in mp4s if not q.with_suffix(".vts").exists()] + \
        ([] if (folder / f"{base}.imu").exists() else [mp4s[0]])
    if not missing:
        return found
    import tempfile  # noqa: PLC0415

    from .tmf import read_tmf  # noqa: PLC0415

    tmp = Path(tempfile.mkdtemp(prefix="trinet_mcap_"))
    for q in found:
        (tmp / q.name).symlink_to(q.resolve())
    for q in mp4s:
        rec = read_tmf(q)
        if not q.with_suffix(".vts").exists() and rec.vts_bytes():
            (tmp / f"{q.stem}.vts").write_bytes(rec.vts_bytes())
        if not (tmp / f"{base}.imu").exists() and rec.imu_bytes():
            (tmp / f"{base}.imu").write_bytes(rec.imu_bytes())
    return sorted(tmp.iterdir())


def _print_summary(p: Plan) -> None:
    for d in p.devices:
        print(f"  {d.role:12s} {d.cam.base}: " + ", ".join(
            f"{v.files.mp4.name} {v.codec} {v.width}x{v.height} {v.frames}/{v.nf} frames {v.shutter} shutter"
            for v in d.videos) + f"; calibration {d.calib_source}"
              + (f" ({d.calib_file.name})" if d.calib_file else "")
              + (f", imu {d.imu_rate} Hz" if d.imu else "") + (", magnetometer" if d.mag else ""), file=sys.stderr)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    oracle = bool(argv) and argv[0] == "oracle"
    if argv and argv[0] in ("oracle", "export"):
        argv = argv[1:]
    ap = argparse.ArgumentParser(prog="python -m trinet_tools.mcap_export" + (" oracle" if oracle else ""),
                                 description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="the recording: a folder (a kit), its files, or one camera's .mp4 / "
                                             "sidecar / dir/basename")
    ap.add_argument("-o", "--output", help="output .mcap ('-' = standard output)")
    ap.add_argument("--t0-ns", type=int, help="window start on the master clock (ns)")
    ap.add_argument("--t1-ns", type=int, help="window end on the master clock (ns)")
    ap.add_argument("--role", action="append", help="DEVICE=ROLE (DEVICE: device tag or base name; ROLE: head, "
                                                    "wrist_left, wrist_right, ...)")
    ap.add_argument("--calibration", action="append",
                    help="[DEVICE=]FILE: a camera's calibration JSON (without DEVICE: the recording's one camera)")
    ap.add_argument("--metadata", action="append", help="NAME=JSON (or NAME=@file.json): an extra metadata record")
    if not oracle:
        ap.add_argument("--local-clock", action="store_true",
                        help="keep each camera's own clock instead of the take's master clock")
        ap.add_argument("--apply-timeshift", action="store_true",
                        help="shift camera times by the calibrated camera-IMU timeshift (t_imu = t_cam + ts)")
        ap.add_argument("--compression", choices=["zstd", "lz4", "none"], default="none",
                        help="accepted for compatibility: chunks are always uncompressed (the video is compressed "
                             "already)")
    a = ap.parse_args(argv)
    files = a.files
    tmp = None
    try:
        if not oracle and len(files) == 1 and not Path(files[0]).is_dir():
            files = legacy_files(files[0])
            if files and files[0].parent.name.startswith("trinet_mcap_"):
                tmp = files[0].parent              # (links + sidecars from the video's TMF: removed after)
        roles = _kv(a.role, "role")
        cal: dict = {}
        lone = None
        for it in a.calibration or []:
            k, _sep, v = it.partition("=")
            if v and not Path(it).exists():
                cal[k] = v
            else:
                lone = it
        kw = {} if oracle else {"local_clock": a.local_clock, "apply_timeshift": a.apply_timeshift}
        p = plan(files, a.t0_ns, a.t1_ns, roles, cal, **kw)
        if lone is not None:
            if len(p.devices) != 1:
                raise ExportError("--calibration FILE without a camera needs a recording of one camera; use "
                                  "--calibration DEVICE=FILE")
            cal[p.devices[0].tag or p.devices[0].cam.base] = lone
            p = plan(files, a.t0_ns, a.t1_ns, roles, cal, **kw)
        meta = _metadata_args(a.metadata)
        out = a.output
        if out is None:
            if oracle:
                out = "-"
            else:
                first = Path(a.files[0])
                folder = first if first.is_dir() else first.parent
                out = str(folder / f"{folder.name if p.kit and first.is_dir() else p.devices[0].cam.base}.mcap")
        if not oracle:
            print(f"recording: {len(p.devices)} camera{'s' if len(p.devices) > 1 else ''}", file=sys.stderr)
            _print_summary(p)
            if a.compression != "none":
                print("  note: chunks are written uncompressed (--compression is accepted for compatibility)",
                      file=sys.stderr)

        def prog(i, n):
            print(f"\r  writing  {i}/{n} frames", end="", file=sys.stderr, flush=True)

        if out == "-":
            rep = export_plan(p, sys.stdout.buffer, meta)
            sys.stdout.buffer.flush()
        else:
            rep = export_plan(p, out, meta, None if oracle else prog)
    except (ExportError, CUT.CutError, M.Mp4Error) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        if tmp is not None:
            import shutil  # noqa: PLC0415

            shutil.rmtree(tmp, ignore_errors=True)
    if oracle:
        print(json.dumps(rep), file=sys.stderr)
    else:
        print(f"\r  wrote {out} ({rep['bytes'] / 1e6:.1f} MB, {rep['messages']} messages, {rep['chunks']} chunks) "
              f"in {rep['seconds']:.1f} s", file=sys.stderr)
        for n in rep.get("notes") or []:
            print(f"  note: {n}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
