# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""MCAP export (``trinet_tools.mcap_export`` / ``mcap_writer``) against its specification, ``docs/mcap.md``.

Every file is read back by ``tests/mcap_read.py`` (written from the MCAP specification, not from the writer: every
record, CRC and index checked) and its contents compared with what the spec says, computed here independently
(plain Python integers). Synthetic recordings cover the rules (always run); the wrist-kit samples
(``$TRINET_SAMPLES`` or ~/PanoculonLabs/Data/wrist_kit) cover real camera files.
"""

from __future__ import annotations

import bisect
import io
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests import mcap_read as MR
from tests import synth_mp4 as S
from trinet_tools import calib_blob
from trinet_tools import cut as C
from trinet_tools import mcap_export as X
from trinet_tools import mcap_writer as W
from trinet_tools import mp4 as M
from trinet_tools.reader import read_vts

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = Path(os.environ.get("TRINET_SAMPLES", Path.home() / "PanoculonLabs" / "Data" / "wrist_kit"))
HAVE_SAMPLES = (SAMPLES / "sample1").is_dir() and (SAMPLES / "sample2").is_dir()
NS = 1_000_000_000


def export_bytes(files, **kw) -> bytes:
    buf = io.BytesIO()
    X.export_files(files, buf, **kw)
    return buf.getvalue()


# ============================================================================================== independent rules
def stamps(g) -> list[int]:
    out, prev = [], -1
    for x in (int(v) for v in g):
        prev = max(x, prev + 1)
        out.append(prev)
    return out


def clock(local, g):
    xs, offs = [], []
    for t, gg in zip((int(v) for v in local), (int(v) for v in g)):
        if t > 0 and (not xs or t > xs[-1]):
            xs.append(t)
            offs.append(gg - t)

    def master(t: int) -> int:
        if not xs:
            return t
        if t <= xs[0]:
            return t + offs[0]
        if t >= xs[-1]:
            return t + offs[-1]
        j = bisect.bisect_right(xs, t) - 1
        return t + offs[j] + ((offs[j + 1] - offs[j]) * (t - xs[j])) // (xs[j + 1] - xs[j])

    return master


def to_annexb(sample: bytes, size: int, codec: str, key: bool, ps: list[bytes]) -> bytes:
    nals, o = [], 0
    while o + size <= len(sample):
        n = int.from_bytes(sample[o:o + size], "big")
        o += size
        if n:
            nals.append(sample[o:o + n])
        o += n
    typ = (lambda b: b[0] & 0x1F) if codec == "h264" else (lambda b: (b[0] >> 1) & 0x3F)
    need = {7, 8} if codec == "h264" else {32, 33, 34}
    if key and not need <= {typ(x) for x in nals if x}:
        nals = ps + nals
    return b"".join(b"\x00\x00\x00\x01" + x for x in nals if x)


# ============================================================================================== synthetic cameras
SPS264 = bytes.fromhex("6764002aac2b40780227e5c05a808080a0000003002000000783c60ca8")
PPS264 = bytes.fromhex("68ee3cb0")
VPS265 = bytes.fromhex("40010c01ffff016000000300b0000003000003005dac09")
SPS265 = bytes.fromhex("420101016000000300b0000003000003005da00280802d16")
PPS265 = bytes.fromhex("4401c172b46240")


def avcc_entry(size: int = 4) -> bytes:
    avcc = M.box(b"avcC", bytes((1, 0x64, 0, 0x2A, 0xFC | (size - 1), 0xE1)), struct.pack(">H", len(SPS264)),
                 SPS264, bytes((1,)), struct.pack(">H", len(PPS264)), PPS264)
    return _visual(b"avc1", avcc)


def hvcc_entry(size: int = 4) -> bytes:
    arrays = b"".join(bytes((0x80 | t,)) + struct.pack(">HH", 1, len(n)) + n
                      for t, n in ((32, VPS265), (33, SPS265), (34, PPS265)))
    hvcc = M.box(b"hvcC", bytes((1,)) + bytes(20) + bytes((0xFC | (size - 1), 3)) + arrays)
    return _visual(b"hvc1", hvcc)


def _visual(fourcc: bytes, cfg: bytes, w: int = 1280, h: int = 720) -> bytes:
    entry = M.box(fourcc, bytes(6), struct.pack(">H", 1), bytes(16), struct.pack(">HH", w, h),
                  struct.pack(">II", 0x480000, 0x480000), bytes(4), struct.pack(">H", 1), bytes(32),
                  struct.pack(">Hh", 24, -1), cfg)
    return M.fullbox(b"stsd", 0, 0, struct.pack(">I", 1), entry)


def nal_sample(rng, codec: str, key: bool, inband: bool, size: int = 4) -> bytes:
    if codec == "h264":
        ps, slice_hdr = [SPS264, PPS264], bytes((0x65,)) if key else bytes((0x41,))
    else:
        ps, slice_hdr = [VPS265, SPS265, PPS265], bytes((0x26, 0x01)) if key else bytes((0x02, 0x01))
    nals = (ps if key and inband else []) + [slice_hdr + rng.integers(0, 255, int(rng.integers(200, 2000)),
                                                                      dtype=np.uint8).tobytes()]
    return b"".join(len(n).to_bytes(size, "big") + n for n in nals)


def write_camera_mp4(path: Path, n: int, codec: str = "h264", gop: int = 30, inband: bool = True, seed: int = 0,
                     tmfm: dict | None = None, tmfc: bytes | None = None, ctts: bool = False, size: int = 4) -> list:
    """A flat camera-like MP4 whose video samples are real NAL chains. Returns the samples."""
    rng = np.random.default_rng(seed)
    samples = [nal_sample(rng, codec, i % gop == 0, inband, size) for i in range(n)]
    ftyp = M.box(b"ftyp", b"isom", struct.pack(">I", 0x200), b"isomiso2avc1mp41")
    mdat_body = b"".join(samples)
    off0 = len(ftyp) + 8
    offs = np.concatenate(([0], np.cumsum([len(s) for s in samples])[:-1])) + off0
    sync = np.zeros(n, bool)
    sync[::gop] = True
    stsd = avcc_entry(size) if codec == "h264" else hvcc_entry(size)
    tv = S._trak(1, b"vide", 15360, stsd, np.full(n, 512), [len(s) for s in samples], offs, sync, b"VideoHandler")
    if ctts:
        ct = M.fullbox(b"ctts", 0, 0, struct.pack(">I", 1), struct.pack(">II", n, 512))
        i = tv.index(b"stsc") - 4
        tv = bytearray(tv[:i] + ct + tv[i:])
        S._fix_sizes(tv, len(ct))
        tv = bytes(tv)
    mvhd = M.fullbox(b"mvhd", 0, 0, struct.pack(">IIII", 0, 0, 1000, n * 33), struct.pack(">IH", 0x10000, 0x100),
                     bytes(10), struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000), bytes(24),
                     struct.pack(">I", 2))
    udta = b""
    parts = ([M.box(b"tmfm", json.dumps(tmfm).encode())] if tmfm else []) + ([M.box(b"tmfc", tmfc)] if tmfc else [])
    if parts:
        udta = M.box(b"udta", *parts)
    path.write_bytes(ftyp + M.box(b"mdat", mdat_body) + M.box(b"moov", mvhd, tv, udta))
    return samples


def imu_v(t0: int, t1: int, version: int, rate: int = 400, seed: int = 3, mag_every: int = 8,
          device_id: bytes = bytes(range(1, 17))) -> bytes:
    """A .imu of any version; v5 with a magnetometer (a new reading every ``mag_every`` samples)."""
    rng = np.random.default_rng(seed)
    ts = np.arange(t0, t1, NS // rate, dtype=np.int64)
    ss = 44 if version == 1 else 76 if version == 2 else 80
    flags = 0x6 if version >= 5 else 0x1 if version >= 3 else 0
    hdr = struct.pack("<8sIIHHQQI", b"TRIMU001", version, rate, 2, 2, t0, 0, flags) + device_id
    hdr += bytes(64 - len(hdr))
    rows = np.zeros((len(ts), ss), np.uint8)
    rows[:, :8] = ts.astype("<u8").view(np.uint8).reshape(-1, 8)
    vals = rng.standard_normal((len(ts), (ss - 8) // 4)).astype("<f4")
    if version >= 5:
        k = np.arange(len(ts))
        held = (k // mag_every) * mag_every
        vals[:, 6:9] = vals[held, 6:9]                      # a reading repeated until the next one
        vals[:, 17] = (k - held) * 2500.25 + 700.5          # its age (us)
        vals[:5, 17] = 0.0                                  # no reading yet
    rows[:, 8:] = vals.view(np.uint8).reshape(len(ts), ss - 8)
    return hdr + rows.tobytes()


def make_device(folder: Path, base: str, *, stereo: bool, codec: str = "h264", n: int = 150, t0: int = 100 * NS,
                offset: int = 0, vts_version: int = 5, imu_version: int = 5, gop: int = 30, inband: bool = True,
                seed: int = 0, stale: int = 0, tmfm: dict | None = None, tmfc: bytes | None = None,
                drift: bool = False, period: int = 33_366_700) -> dict:
    """One camera's files: video(s) with real NAL chains, .vts (``offset`` local -> master), .imu."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sof = t0 + np.arange(n, dtype=np.int64) * period + rng.integers(-20_000, 20_000, n)
    if stale:
        sof[:stale] = sof[stale]                                       # stale start-up entries (repeats)
    foff = offset + (np.cumsum(rng.integers(-500, 500, n)) if drift else np.zeros(n, np.int64))
    out = {"samples": {}, "sof": sof, "foff": foff}
    eyes = ("_L", "_R") if stereo else ("",)
    for k, eye in enumerate(eyes):
        s = sof if k == 0 else sof + 1000
        flags = 3 if offset == 0 else 1
        vts = S.vts_bytes(s, vts_version, offset, 0, flags, frame_offsets=foff if vts_version >= 5 else None)
        (folder / f"{base}{eye}.vts").write_bytes(vts)
        out["samples"][eye] = write_camera_mp4(folder / f"{base}{eye}.mp4", n, codec, gop, inband, seed + k,
                                               tmfm=tmfm, tmfc=tmfc)
    (folder / f"{base}.imu").write_bytes(imu_v(int(sof[0]) - NS // 2, int(sof[-1]) + NS // 2, imu_version,
                                               seed=seed + 7))
    return out


def make_test_kit(root: Path, *, codec: str = "h264", n: int = 150) -> dict:
    head = make_device(root / "Stereo-Head", "grp123456_cae8dabe_take0001", stereo=True, codec=codec, n=n,
                       t0=500 * NS, stale=3, seed=1, tmfm={"device_id": "cae8dabe" + "1" * 24, "fw_version": "0.5.16",
                                                          "hw_generation": "v6"})
    left = make_device(root / "Mono-Left", "grp123456_23890f5f_1", stereo=False, codec=codec, n=n, t0=900 * NS,
                       offset=-400 * NS + 11 * 33_366_700 + 123_457, seed=2, drift=True, gop=25)
    right = make_device(root / "Mono-Right", "grp123456_990dd5dd_1", stereo=False, codec=codec, n=n, t0=300 * NS,
                        offset=200 * NS + 7 * 33_366_700 - 98_765, seed=3, drift=True, gop=35)
    return {"head": head, "wrist_left": left, "wrist_right": right}


# ============================================================================================== the spec itself
def test_spec_schemas_are_the_code():
    doc = (ROOT / "docs" / "mcap.md").read_text()
    blocks = dict(re.findall(r"<!-- schema (\S+) -->\n```\n(.*?)\n```", doc, re.S))
    assert set(blocks) == set(X.MSGDEFS)
    for name, text in blocks.items():
        assert text + "\n" == X.MSGDEFS[name], name


def test_spec_constants_are_the_code():
    doc = (ROOT / "docs" / "mcap.md").read_text()
    assert "library `trinet-mcap/1`" in doc and W.LIBRARY == "trinet-mcap/1" and X.FORMAT == "trinet-mcap/1"
    assert "4 194 304 bytes" in doc and W.CHUNK_TARGET == 4_194_304


# ============================================================================================== writer
def test_writer_layout_chunks_by_the_size_rule_and_indexes_everything():
    buf = io.BytesIO()
    w = W.McapWriter(buf, chunk_target=600)
    w.add_metadata("b_second", {"z": "1", "a": "2", "é": "3"})
    w.add_metadata("a_first", {})
    s1 = w.add_schema("x/msg/A", "ros2msg", b"int32 a\n")
    s2 = w.add_schema("x/msg/B", "ros2msg", b"")
    c1 = w.add_channel("/a", s1)
    c2 = w.add_channel("/b", s2)
    c3 = w.add_channel("/never", s1)
    sizes = [10, 300, 250, 5, 700, 1, 1, 1]
    for i, n in enumerate(sizes):
        w.add_message(c1 if i % 3 else c2, 1000 + i, bytes([i]) * n, i)
    res = w.finish()
    b = buf.getvalue()
    assert res["bytes"] == len(b) and res["messages"] == len(sizes)
    f = MR.read(b)
    assert f.header == ("ros2", "trinet-mcap/1")
    assert [m[2] for m in f.metadata] == ["b_second", "a_first"]
    assert list(f.metadata[0][3]) == ["a", "z", "é"]                 # byte order of the keys
    assert f.order == [0x0C, 0x0C, 0x03, 0x03, 0x04, 0x04, 0x04] + [0x06] * len(f.chunks) + [0x0F]
    # the chunks closed after the message that brought them to >= 600 bytes of records
    rec = [31 + n for n in sizes]
    expect, cur = [], []
    for r in rec:
        cur.append(r)
        if sum(cur) >= 600:
            expect.append(len(cur))
            cur = []
    if cur:
        expect.append(len(cur))
    assert [sum(len(v) for v in c["index"].values()) for c in f.chunks] == expect
    assert f.stats["counts"] == [(c1, 5), (c2, 3)] and c3 not in dict(f.stats["counts"])
    assert [m[4] for m in f.messages] == [bytes([i]) * n for i, n in enumerate(sizes)]


def test_writer_with_no_message_is_still_a_valid_file():
    buf = io.BytesIO()
    w = W.McapWriter(buf)
    w.add_channel("/x", w.add_schema("x/msg/A", "ros2msg", b"int32 a\n"))
    w.finish()
    f = MR.read(buf.getvalue())
    assert f.messages == [] and f.chunks == [] and f.stats["t0"] == 0


def test_imu_block_encoder_writes_what_the_generic_cdr_encoder_writes():
    rng = np.random.default_rng(0)
    for fid in ("imu", "head/imu", "wrist_left/imu", "a", "abcdefg"):
        e = W.ImuEncoder(fid, [1e-7, 0, 0, 0, 2e-7, 0, 0, 0, 3e-7], [0.5] * 9)
        t = np.array([0, 1, NS - 1, NS, 123 * NS + 456, (1 << 31) * NS - 1], np.int64)
        g = rng.standard_normal((len(t), 3)).astype(np.float32)
        a = rng.standard_normal((len(t), 3)).astype(np.float32)
        many = e.many(t, g, a)
        for i in range(len(t)):
            assert many[i] == e.one(int(t[i]), g[i], a[i])
            d = MR.imu(many[i])
            assert d["t"] == int(t[i]) and d["frame_id"] == fid and d["gyro"] == [float(x) for x in g[i]]
    assert W.ImuEncoder("imu", [0.0] * 9, [0.0] * 9).size == 316          # the spec's example


@pytest.mark.parametrize("v,s", [(0, "0"), (-0.0, "0"), (1.0, "1"), (-12, "-12"), (0.1, "0.1"), (1e-7, "1e-7"),
                                 (1.5e-7, "1.5e-7"), (0.000001, "0.000001"), (1e21, "1e+21"), (1e20, "100000000000000000000"),
                                 (123456789012345680000.0, "123456789012345680000"), (2 ** 60, "1152921504606847000"),
                                 (5e-324, "5e-324"), (627.7090911865234, "627.7090911865234"),
                                 (float("inf"), "null"), (0.30000000000000004, "0.30000000000000004")])
def test_numbers_are_written_as_javascript_writes_them(v, s):
    assert W.js_number(v) == s


def test_canonical_json_is_json_stringify():
    v = {"b": [1, 2.5, None, True, False], "a": "x\n\"\\é\x01 ", "c": {}}
    assert W.canonical_json(v) == '{"b":[1,2.5,null,true,false],"a":"x\\n\\"\\\\é\\u0001 ","c":{}}'


def _rot(axis: str, deg: float):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return {"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
            "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]


def _mat_of_quat(x, y, z, w):
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


@pytest.mark.parametrize("axis,deg", [("x", 0), ("x", 90), ("y", 179.9), ("z", 180), ("x", 180), ("y", 180),
                                      ("z", -135), ("y", 45)])
def test_quaternion_of_a_rotation(axis, deg):
    R = _rot(axis, deg)
    q = W.quaternion(R)
    assert abs(sum(v * v for v in q) - 1) < 1e-15 and q[3] >= 0
    assert np.allclose(_mat_of_quat(*q), R, atol=1e-12)


def test_rigid_inverse_and_the_stereo_transform():
    rng = np.random.default_rng(5)
    for _ in range(20):
        q = rng.standard_normal(4)
        q /= np.linalg.norm(q)
        T = np.eye(4)
        T[:3, :3] = _mat_of_quat(*q)
        T[:3, 3] = rng.standard_normal(3)
        inv = np.array(W.rigid_inverse(T.tolist()))
        assert np.allclose(inv @ T, np.eye(4), atol=1e-12)


# ============================================================================================== video
@pytest.mark.parametrize("codec", ["h264", "h265"])
@pytest.mark.parametrize("size", [4, 2])
def test_annex_b_access_units(codec, size, tmp_path):
    stsd = avcc_entry(size) if codec == "h264" else hvcc_entry(size)
    got_codec, w, h, got_size, ps, _ = X.codec_config(stsd)
    assert (got_codec, w, h, got_size) == (codec, 1280, 720, size)
    assert ps == ([SPS264, PPS264] if codec == "h264" else [VPS265, SPS265, PPS265])
    rng = np.random.default_rng(1)
    key_in = nal_sample(rng, codec, True, True, size)
    key_out = nal_sample(rng, codec, True, False, size)
    delta = nal_sample(rng, codec, False, False, size)
    for sample, key in ((key_in, True), (key_out, True), (delta, False)):
        au = X.annexb(sample, size, codec, key, ps)
        assert au == to_annexb(sample, size, codec, key, ps)
        assert au.startswith(b"\x00\x00\x00\x01")
    assert X.annexb(key_out, size, codec, True, ps).startswith(b"\x00\x00\x00\x01" + ps[0])
    assert X.annexb(key_in, size, codec, True, ps).count(ps[0]) == 1          # in-band: nothing added
    # a zero-length NAL is dropped; a NAL running past the sample is cut at its end
    z = (0).to_bytes(size, "big") + (3).to_bytes(size, "big") + b"\x41ab" + (50).to_bytes(size, "big") + b"\x41xyz"
    assert X.annexb(z, size, codec, False, ps) == b"\x00\x00\x00\x01\x41ab\x00\x00\x00\x01\x41xyz"


# ============================================================================================== synthetic kits
def check_file(b: bytes) -> MR.Mcap:
    """The spec's file-wide rules."""
    f = MR.read(b)
    assert f.header == ("ros2", "trinet-mcap/1")
    n_meta = len(f.metadata)
    assert f.order[:n_meta] == [0x0C] * n_meta
    rest = f.order[n_meta:]
    assert rest == [0x03] * len(f.schemas) + [0x04] * len(f.channels) + [0x06] * len(f.chunks) + [0x0F]
    assert list(f.channels) == list(range(1, len(f.channels) + 1))
    assert list(f.schemas) == list(range(1, len(f.schemas) + 1))
    first_use = []
    for cid in f.channels:
        if f.channels[cid][0] not in first_use:
            first_use.append(f.channels[cid][0])
    assert first_use == list(f.schemas)                       # schema ids in order of first use
    for cid, (sid, topic, enc, meta) in f.channels.items():
        assert enc == "cdr" and meta == {} and f.schemas[sid][1] == "ros2msg"
        assert f.schemas[sid][2].decode() == X.MSGDEFS[f.schemas[sid][0]]
    keys = [(m[2], m[0], m[1]) for m in f.messages]
    assert keys == sorted(keys)                                # (log time, channel, seq)
    seqs: dict = {}
    for m in f.messages:
        assert m[1] == seqs.get(m[0], 0) and m[2] == m[3]       # seq = index in channel; publish = log
        seqs[m[0]] = m[1] + 1
    # chunk closes: every chunk but the last has >= 4 MiB of records, and lost them with its last message
    for c in f.chunks[:-1]:
        recs = c["usize"]
        last = max(o for v in c["index"].values() for _t, o in v)
        assert recs >= W.CHUNK_TARGET and last < W.CHUNK_TARGET
    return f


def decoded(f: MR.Mcap, topic: str) -> list:
    sid = next(ch[0] for ch in f.channels.values() if ch[1] == topic)
    dec = {X.S_VIDEO: MR.video, X.S_INFO: MR.camera_info, X.S_FRAME: MR.frame_info, X.S_IMU: MR.imu,
           X.S_MAG: MR.mag, X.S_TF: MR.tf}[f.schemas[sid][0]]
    out = []
    for m in f.by_topic(topic):
        d = dec(m[4])
        out.append({**d, "log": m[2]} if isinstance(d, dict) else d)
    return out


def check_device_video(f: MR.Mcap, topic: str, frame_id: str, mp4: Path, samples: list, codec: str, k0: int,
                       k1: int):
    vts = read_vts(str(mp4.with_suffix(".vts")))
    s = stamps(vts.global_sof_ns())
    movie = M.read_movie(mp4)
    tr = movie.track("vide")
    sync = tr.sync if tr.sync is not None else np.ones(tr.n, bool)
    _c, _w, _h, size, ps, _ = X.codec_config(tr.stsd)
    vids = decoded(f, f"{topic}/video")
    assert len(vids) == k1 - k0
    for j, v in enumerate(vids):
        i = k0 + j
        assert v["t"] == v["log"] == s[i] and v["frame_id"] == frame_id and v["format"] == codec
        assert v["data"] == to_annexb(samples[i], size, codec, bool(sync[i]), ps)
    infos = decoded(f, f"{topic}/frame_info")
    assert [x["t"] for x in infos] == s[k0:k1]
    assert [x["frame_number"] for x in infos] == [int(x) for x in vts.frame_numbers[k0:k1]]
    assert [x["device_sof_ns"] for x in infos] == [int(x) for x in vts.best_timestamps_ns[k0:k1]]


def test_kit_whole_recording_every_rule(tmp_path):
    kit = make_test_kit(tmp_path / "kit")
    b = export_bytes([tmp_path / "kit"])
    f = check_file(b)
    topics = [ch[1] for ch in f.channels.values()]
    assert topics == ["/head/cam0/video", "/head/cam0/frame_info", "/head/cam1/video", "/head/cam1/frame_info",
                      "/head/imu", "/head/imu/mag",
                      "/wrist_left/video", "/wrist_left/frame_info", "/wrist_left/imu", "/wrist_left/imu/mag",
                      "/wrist_right/video", "/wrist_right/frame_info", "/wrist_right/imu", "/wrist_right/imu/mag"]
    root = tmp_path / "kit"
    check_device_video(f, "/head/cam0", "head/cam0", root / "Stereo-Head/grp123456_cae8dabe_take0001_L.mp4",
                       kit["head"]["samples"]["_L"], "h264", 0, 150)
    check_device_video(f, "/head/cam1", "head/cam1", root / "Stereo-Head/grp123456_cae8dabe_take0001_R.mp4",
                       kit["head"]["samples"]["_R"], "h264", 0, 150)
    check_device_video(f, "/wrist_left", "wrist_left/cam0", root / "Mono-Left/grp123456_23890f5f_1.mp4",
                       kit["wrist_left"]["samples"][""], "h264", 0, 150)
    # stale start-up entries: repeated times become strictly increasing, 1 ns apart
    head = decoded(f, "/head/cam0/video")
    assert [v["t"] for v in head[:4]] == [int(kit["head"]["sof"][3]) + k for k in range(4)]
    # the wrist's motion through its per-frame offsets (spec 2.2), on the head's clock
    vts = read_vts(str(root / "Mono-Left/grp123456_23890f5f_1.vts"))
    master = clock(vts.best_timestamps_ns, vts.global_sof_ns())
    raw = (root / "Mono-Left/grp123456_23890f5f_1.imu").read_bytes()
    n = (len(raw) - 64) // 80
    t = [struct.unpack_from("<Q", raw, 64 + 80 * j)[0] for j in range(n)]
    imu = decoded(f, "/wrist_left/imu")
    assert [x["t"] for x in imu] == stamps([master(x) for x in t])
    j = 77
    acc = struct.unpack_from("<3f", raw, 64 + 80 * j + 8)
    gyr = struct.unpack_from("<3f", raw, 64 + 80 * j + 20)
    assert imu[j]["acc"] == list(acc) and imu[j]["gyro"] == list(gyr) and imu[j]["frame_id"] == "wrist_left/imu"
    assert imu[j]["gcov"] == [0.0] * 9 and imu[j]["qcov"] == [-1.0] + [0.0] * 8      # no calibration: unknown
    # magnetometer readings: a new value (or the first after none), at sample time - age
    mags = decoded(f, "/wrist_left/imu/mag")
    want, prev_age, prev_m = [], 0.0, None
    for jj in range(n):
        age = struct.unpack_from("<f", raw, 64 + 80 * jj + 76)[0]
        m = raw[64 + 80 * jj + 32:64 + 80 * jj + 44]
        if age > 0 and (jj == 0 or prev_age <= 0 or m != prev_m):
            want.append((master(t[jj] - math.trunc(age * 1000)), [v / 1e6 for v in struct.unpack("<3f", m)]))
        prev_age, prev_m = age, m
    assert [x["t"] for x in mags] == stamps([w_[0] for w_ in want])
    assert [x["m"] for x in mags] == [w_[1] for w_ in want]
    # no calibration in this kit: no camera_info, no /tf_static; metadata
    assert f.meta("trinet_kit")["devices"] == "head,wrist_left,wrist_right"
    h = f.meta("trinet_head")
    assert (h["device_id"], h["fw_version"], h["hw_generation"], h["sync"], h["frames"]) == \
        ("cae8dabe" + "1" * 24, "0.5.16", "v6", "master", "150,150")
    wl = f.meta("trinet_wrist_left")
    assert wl["sync"] == "synced" and wl["device_id"] == bytes(range(1, 17)).hex() and wl["calibration"] == "none"
    assert [m[2] for m in f.metadata] == ["trinet_kit", "trinet_head", "trinet_wrist_left", "trinet_wrist_right"]


def test_kit_window_matches_the_cutter_and_the_whole_file(tmp_path):
    make_test_kit(tmp_path / "kit")
    root = tmp_path / "kit"
    whole = check_file(export_bytes([root]))
    t0 = 500 * NS + 47 * 33_366_700 + 10_000_000          # mid keyframe interval of the head
    t1 = t0 + 2 * NS
    f = check_file(export_bytes([root], t0_ns=t0, t1_ns=t1))
    cams = C.group_files(sorted(p for p in root.rglob("*") if p.is_file()))
    firsts = []
    for cam in cams:
        for vf in cam.videos:
            pv = C._plan_video(vf, t0, t1)
            role = {"Stereo-Head": "head", "Mono-Left": "wrist_left", "Mono-Right": "wrist_right"}[vf.mp4.parent.name]
            topic = f"/{role}/cam{1 if vf.eye == 'R' else 0}" if role == "head" else f"/{role}"
            got = decoded(f, f"{topic}/video")
            all_ = decoded(whole, f"{topic}/video")
            assert len(got) == pv.k1 - pv.k0 > 0
            assert [v["data"] for v in got] == [v["data"] for v in all_[pv.k0:pv.k1]]
            assert [v["t"] for v in got] == [v["t"] for v in all_[pv.k0:pv.k1]]      # the whole file's stamps
            assert got[0]["t"] <= t0 and got[-1]["t"] < t1
            firsts.append(got[0]["t"])
    w0 = min(firsts + [t0])
    for topic in ("/head/imu", "/wrist_left/imu", "/wrist_right/imu/mag"):
        got = [x["t"] for x in decoded(f, topic)]
        all_ = [x["t"] for x in decoded(whole, topic)]
        assert got == [t for t in all_ if w0 <= t < t1] and got
    assert f.messages[0][2] == w0
    assert f.meta("trinet_kit")["t0_ns"] == str(t0) and f.meta("trinet_kit")["t1_ns"] == str(t1)
    assert f.meta("trinet_head")["first_frame"] != "0,0"


def test_two_runs_write_the_same_bytes_and_the_oracle_writes_them_too(tmp_path):
    make_test_kit(tmp_path / "kit", n=60)
    root = tmp_path / "kit"
    a = export_bytes([root], t0_ns=500 * NS + NS, t1_ns=500 * NS + 2 * NS)
    b = export_bytes(sorted(p for p in root.rglob("*") if p.is_file()), t0_ns=500 * NS + NS, t1_ns=500 * NS + 2 * NS)
    assert a == b
    out = subprocess.run([sys.executable, "-m", "trinet_tools.mcap_export", "oracle", str(root),
                          "--t0-ns", str(500 * NS + NS), "--t1-ns", str(500 * NS + 2 * NS)],
                         cwd=ROOT, capture_output=True, check=True)
    assert out.stdout == a
    rep = json.loads(out.stderr.decode().strip().splitlines()[-1])
    assert rep["bytes"] == len(a) and rep["format"] == "trinet-mcap/1"
    p = tmp_path / "o.mcap"
    subprocess.run([sys.executable, "-m", "trinet_tools.mcap_export", "oracle", str(root), "-o", str(p),
                    "--t0-ns", str(500 * NS + NS), "--t1-ns", str(500 * NS + 2 * NS)], cwd=ROOT, check=True,
                   capture_output=True)
    assert p.read_bytes() == a


def test_roles_given_by_the_caller_and_extra_metadata(tmp_path):
    make_test_kit(tmp_path / "kit", n=40)
    flat = tmp_path / "flat"
    flat.mkdir()
    for p in (tmp_path / "kit").rglob("*"):
        if p.is_file():
            (flat / p.name).symlink_to(p)
    # folders without role words: the stereo camera is the head, the others camera_<tag>
    f = MR.read(export_bytes([flat]))
    assert f.meta("trinet_kit")["devices"] == "head,camera_23890f5f,camera_990dd5dd"
    f = MR.read(export_bytes([flat], roles={"23890f5f": "wrist_right", "grp123456_990dd5dd_1": "wrist_left"},
                             metadata=[("trinet_split", {"task": "pour water", "index": "1"})]))
    assert f.meta("trinet_kit")["devices"] == "head,wrist_left,wrist_right"
    assert f.meta("trinet_wrist_left")["base"] == "grp123456_990dd5dd_1"
    assert f.metadata[-1][2:] == ("trinet_split", {"index": "1", "task": "pour water"})
    f = MR.read(export_bytes([flat], roles={"23890f5f": "head"}))     # the stereo camera only takes a free "head"
    assert f.meta("trinet_kit")["devices"] == "head,camera_990dd5dd,camera_cae8dabe"   # (others by name)
    with pytest.raises(X.ExportError, match="two cameras have the role head"):
        export_bytes([flat], roles={"23890f5f": "head", "cae8dabe": "head"})
    with pytest.raises(X.ExportError, match="lower-case"):
        export_bytes([flat], roles={"23890f5f": "Left Wrist"})


def test_single_stereo_camera_h265_old_formats_and_calibration(tmp_path):
    """A stereo camera on its own (the old topic names), H.265, .vts v4 / .imu v3 (no magnetometer: firmware
    0.5.6 and before), its calibration embedded in the video (TBLC v2)."""
    rig = json.loads(json.dumps({
        "cameras": [{"intrinsics": {"image_size": [1280, 720], "model": "equidistant", "fx": 600.5, "fy": 601.25,
                                    "cx": 640.0, "cy": 360.0, "distortion": [0.01, -0.002, 0.0003, -0.00004]},
                     "timeshift_cam_imu_s": 0.004},
                    {"intrinsics": {"image_size": [1280, 720], "model": "equidistant", "fx": 599.0, "fy": 600.0,
                                    "cx": 641.0, "cy": 359.0, "distortion": [0.02, 0.0, 0.0, 0.0]},
                     "timeshift_cam_imu_s": 0.003}],
        "T_cam0_imu": (np.eye(4) + np.array([[0, 0, 0, 0.02], [0, 0, 0, -0.01], [0, 0, 0, 0.001], [0, 0, 0, 0]]))
        .tolist(),
        "T_cam1_cam0": [[0.9999968, -0.00022258, -0.0024927, -0.0695], [0.0002158, 0.99999628, -0.00271696, 0.0001],
                        [0.0024933, 0.00271641, 0.9999932, -0.0002], [0, 0, 0, 1]],
        "imu": {"gyro_noise_density": 0.00026, "accel_noise_density": 0.0022, "gyro_random_walk": 1e-05,
                "accel_random_walk": 5e-05}}))
    blob = calib_blob.pack_v2(rig)
    d = make_device(tmp_path / "rec", "take0004", stereo=True, codec="h265", n=100, vts_version=4, imu_version=3,
                    inband=False, tmfc=blob, seed=9)
    f = check_file(export_bytes([tmp_path / "rec" / f"take0004{s}" for s in ("_L.mp4", "_R.mp4", "_L.vts",
                                                                              "_R.vts", ".imu")]))
    assert [ch[1] for ch in f.channels.values()] == [
        "/tf_static", "/cam0/video", "/cam0/camera_info", "/cam0/frame_info", "/cam1/video", "/cam1/camera_info",
        "/cam1/frame_info", "/imu"]
    check_device_video(f, "/cam0", "cam0", tmp_path / "rec/take0004_L.mp4", d["samples"]["_L"], "h265", 0, 100)
    vids = decoded(f, "/cam0/video")
    assert vids[0]["data"].startswith(b"\x00\x00\x00\x01" + VPS265)        # parameter sets put before keyframes
    cal = X.blob_calibration(blob)
    infos = decoded(f, "/cam1/camera_info")
    assert len(infos) == 4 and [i["t"] for i in infos] == [v["t"] for v in decoded(f, "/cam1/video")][::30]
    c1 = cal["cameras"][1]
    i0 = infos[0]
    assert (i0["width"], i0["height"], i0["model"], i0["d"]) == (1280, 720, "equidistant", c1["distortion"])
    assert i0["k"] == [c1["fx"], 0, c1["cx"], 0, c1["fy"], c1["cy"], 0, 0, 1] and i0["frame_id"] == "cam1"
    assert i0["p"] == [c1["fx"], 0, c1["cx"], 0, 0, c1["fy"], c1["cy"], 0, 0, 0, 1, 0]
    (tf,) = [x for x in decoded(f, "/tf_static")]
    assert [(x["parent"], x["child"]) for x in tf] == [("cam0", "imu"), ("cam0", "cam1")]
    assert all(x["t"] == f.messages[0][2] for x in tf)
    T = np.array(cal["T_cam0_imu"], float)
    assert tf[0]["t_xyz"] == list(T[:3, 3]) and np.allclose(_mat_of_quat(*tf[0]["q_xyzw"]), T[:3, :3], atol=1e-6)
    inv = np.linalg.inv(np.array(cal["T_cam1_cam0"], float))
    assert np.allclose(tf[1]["t_xyz"], inv[:3, 3], atol=1e-9)
    imu = decoded(f, "/imu")
    vg = (cal["imu"]["gyro_noise_density"] * cal["imu"]["gyro_noise_density"]) * 400
    assert imu[0]["gcov"] == [vg, 0, 0, 0, vg, 0, 0, 0, vg] and imu[0]["frame_id"] == "imu"
    meta = f.meta("trinet")
    assert (meta["calibration"], meta["codec"], meta["sync"], meta["magnetometer"]) == \
        ("embedded", "h265", "master", "false")
    cm = f.meta("trinet_calibration")
    assert cm["source"] == "embedded" and json.loads(cm["json"]) == json.loads(W.canonical_json(cal))
    assert cm["json"] == W.canonical_json(cal) and "file_text" not in cm


def test_calibration_file_beats_the_embedded_one_and_shapes_the_record(tmp_path):
    d = make_device(tmp_path / "rec", "grp9_0badf00d_1", stereo=False, n=40, seed=4)
    mono = {"format": "trinet-mono-calibration/1", "intrinsics": {"image_size": [1280, 720], "model": "radtan",
                                                                  "fx": 500, "fy": 500.0, "cx": 640.5, "cy": 360,
                                                                  "distortion": [0.1, -0.2]},
            "T_cam_imu": [[0, 1, 0, 0.01], [-1, 0, 0, 0.02], [0, 0, 1, -0.03], [0, 0, 0, 1]],
            "timeshift_cam_imu_s": 0.0064674060532872845,
            "imu": {"rate_hz": 400.25, "gyro_noise_density": 0.0002617993877991494, "accel_noise_density": 0.0022555295}}
    text = "﻿" + json.dumps(mono, indent=1)
    calf = tmp_path / "rec" / "0badf00d_calibration.json"
    calf.write_text(text, encoding="utf-8")
    other = tmp_path / "rec" / "notes.json"
    other.write_text('{"not": "a calibration"}')
    files = [tmp_path / "rec" / n for n in ("grp9_0badf00d_1.mp4", "grp9_0badf00d_1.vts", "grp9_0badf00d_1.imu")]
    f = check_file(export_bytes(files + [other, calf]))                  # found among the files (its tag)
    info = decoded(f, "/cam0/camera_info")
    assert info[0]["model"] == "plumb_bob" and info[0]["d"] == [0.1, -0.2, 0.0, 0.0, 0.0]
    (tf,) = decoded(f, "/tf_static")
    assert [(x["parent"], x["child"]) for x in tf] == [("cam0", "imu")]
    assert tf[0]["q_xyzw"] == list(W.quaternion([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]))
    cm = f.meta("trinet_calibration")
    assert cm["file"] == "0badf00d_calibration.json" and cm["file_text"] == text[1:]
    assert cm["json"] == ('{"cameras":[{"model":"radtan","image_size":[1280,720],"fx":500,"fy":500,"cx":640.5,'
                          '"cy":360,"distortion":[0.1,-0.2],"timeshift_cam_imu_s":0.0064674060532872845}],'
                          '"T_cam0_imu":[[0,1,0,0.01],[-1,0,0,0.02],[0,0,1,-0.03],[0,0,0,1]],"T_cam1_cam0":null,'
                          '"imu":{"gyro_noise_density":0.0002617993877991494,"accel_noise_density":0.0022555295,'
                          '"gyro_random_walk":null,"accel_random_walk":null}}')
    assert f.meta("trinet")["calibration_file"] == "0badf00d_calibration.json"
    # given explicitly: that file; not a calibration: refused
    f2 = MR.read(export_bytes(files, calibration={"0badf00d": calf}))
    assert f2.meta("trinet_calibration")["json"] == cm["json"]
    with pytest.raises(X.ExportError, match="not a calibration"):
        export_bytes(files, calibration={"grp9_0badf00d_1": other})
    # no calibration among the files
    f3 = MR.read(export_bytes(files))
    assert "trinet_calibration" not in [m[2] for m in f3.metadata] and not decoded(f3, "/imu")[0]["gcov"][0]
    del d


def test_refusals_in_plain_words(tmp_path):
    make_device(tmp_path / "a", "take1", stereo=False, n=40)
    with pytest.raises(X.ExportError, match="no camera has a frame"):
        export_bytes([tmp_path / "a"], t0_ns=10_000 * NS, t1_ns=10_001 * NS)
    with pytest.raises(X.ExportError, match="ends before it starts"):
        export_bytes([tmp_path / "a"], t0_ns=5, t1_ns=5)
    imu = (tmp_path / "a" / "take1.imu").read_bytes()
    (tmp_path / "a" / "take1.imu").write_bytes(bytes(range(64)) + imu[64:])     # a ciphertext sidecar
    with pytest.raises(X.ExportError, match="encrypted"):
        export_bytes([tmp_path / "a"])
    (tmp_path / "a" / "take1.imu").write_bytes(b"x" * 63)                       # shorter than a header: no IMU
    assert "/imu" not in [ch[1] for ch in MR.read(export_bytes([tmp_path / "a"])).channels.values()]
    (tmp_path / "a" / "take1.tkey").write_bytes(b"TKEY" + bytes(268))
    with pytest.raises(X.ExportError, match="encrypted"):
        export_bytes([tmp_path / "a"])
    b = tmp_path / "b"
    b.mkdir()
    write_camera_mp4(b / "take2.mp4", 30, ctts=True)
    (b / "take2.vts").write_bytes(S.vts_bytes(np.arange(30) * 33_000_000 + NS, 5))
    with pytest.raises(X.ExportError, match="B-frames"):
        export_bytes([b])
    c = tmp_path / "c"
    c.mkdir()
    S.write_mp4(c / "take3.mp4", 30, fragmented=True)
    (c / "take3.vts").write_bytes(S.vts_bytes(np.arange(30) * 33_000_000 + NS, 5))
    with pytest.raises(X.ExportError, match="repair"):
        export_bytes([c])
    with pytest.raises(X.ExportError, match="no Trinet recording"):
        export_bytes([tmp_path / "nothing.mp4"])


def test_the_old_command_line_still_works(tmp_path):
    make_device(tmp_path / "rec", "take0004", stereo=True, n=40, vts_version=4, imu_version=3)
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "to_mcap.py"), str(tmp_path / "rec" / "take0004_L.mp4"),
                          "--compression", "zstd", "--local-clock"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    f = check_file((tmp_path / "rec" / "take0004.mcap").read_bytes())
    assert f.meta("trinet")["clock"] == "device" and len(decoded(f, "/cam1/video")) == 40
    # a sidecar missing: the copy embedded in the video (TMF) is used
    make_device(tmp_path / "rec2", "take0005", stereo=False, n=30)
    mp4 = tmp_path / "rec2" / "take0005.mp4"
    vts = (tmp_path / "rec2" / "take0005.vts").read_bytes()
    imu = (tmp_path / "rec2" / "take0005.imu").read_bytes()
    from trinet_tools import tmf_write as TW  # noqa: PLC0415

    S.write_mp4(mp4, 30, tmf=TW.encode(imu, vts), seed=1)
    (tmp_path / "rec2" / "take0005.vts").unlink()
    (tmp_path / "rec2" / "take0005.imu").unlink()
    out = subprocess.run([sys.executable, "-m", "trinet_tools.mcap_export", str(tmp_path / "rec2" / "take0005"), "-o",
                          str(tmp_path / "o.mcap")], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    f = check_file((tmp_path / "o.mcap").read_bytes())
    assert len(decoded(f, "/cam0/video")) == 30 and decoded(f, "/imu")


# ============================================================================================== the samples
needs_samples = pytest.mark.skipif(not HAVE_SAMPLES, reason="wrist-kit samples not found")


@needs_samples
@pytest.mark.parametrize("sample", ["sample1", "sample2"])
def test_sample_kit_window(sample, tmp_path):
    src = SAMPLES / sample
    head_vts = next((src / "Stereo-Head").glob("*_L.vts"))
    start = int(read_vts(str(head_vts)).global_sof_ns()[5])
    t0, t1 = start + 61 * NS + 300_000_000, start + 73 * NS
    b = export_bytes([src], t0_ns=t0, t1_ns=t1)
    f = check_file(b)
    assert f.meta("trinet_kit")["devices"] == "head,wrist_left,wrist_right"
    assert f.meta("trinet_head")["calibration"] == "file"
    cams = C.group_files(sorted(p for p in src.rglob("*") if p.is_file()))
    for cam in cams:
        for vf in cam.videos:
            pv = C._plan_video(vf, t0, t1)
            role = {"Stereo-Head": "head", "Mono-Left": "wrist_left", "Mono-Right": "wrist_right"}[vf.mp4.parent.name]
            topic = f"/head/cam{1 if vf.eye == 'R' else 0}" if role == "head" else f"/{role}"
            frame_id = f"head/cam{1 if vf.eye == 'R' else 0}" if role == "head" else f"{role}/cam0"
            tr = pv.video
            with open(vf.mp4, "rb") as fh:
                samples = {}
                for i in range(pv.k0, pv.k1):
                    fh.seek(int(tr.offsets[i]))
                    samples[i] = fh.read(int(tr.sizes[i]))
            check_device_video(f, topic, frame_id, vf.mp4, [samples.get(i, b"") for i in range(tr.n)], "h264",
                               pv.k0, pv.k1)
    assert len(decoded(f, "/head/cam0/camera_info")) >= 11 and decoded(f, "/tf_static")
    assert MR.read(export_bytes([src], t0_ns=t0, t1_ns=t1)).messages == f.messages     # deterministic
