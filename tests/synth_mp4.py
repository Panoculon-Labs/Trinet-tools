# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""Synthetic Trinet camera recordings (MP4 + .vts/.imu/.tel/.json) for the cut tests.

The MP4s are laid out like the camera's flattened files (ftyp, ~1 s mdat pieces of
interleaved video + audio, the TMF payloads, moov at the end). Video and audio samples
are random bytes: nothing here decodes them, only their bytes and timing matter.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trinet_tools import mp4 as M
from trinet_tools import tmf_write as TW

NS = 1_000_000_000


@dataclass
class Cam:
    folder: Path
    base: str
    stereo: bool
    t_start_ns: int        # local clock of frame 0
    offset_ns: int         # local -> master
    n_frames: int


def vts_bytes(sof: np.ndarray, version: int = 5, offset_ns: int = 0, skew_ppb: int = 0, flags: int = 1,
              frame_offsets: np.ndarray | None = None, frame_numbers: np.ndarray | None = None) -> bytes:
    n = len(sof)
    hdr = struct.pack("<8sII", b"TRIVTS01", version, 30000)
    hdr += struct.pack("<qiHH", offset_ns, skew_ppb, 7, flags) if version >= 3 else bytes(16)
    es = TW.vts_entry_size(version)
    out = bytearray(hdr)
    fn = np.arange(n) if frame_numbers is None else frame_numbers
    for i in range(n):
        e = struct.pack("<IQ", int(fn[i]), int(sof[i]))
        if es >= 24:
            e += struct.pack("<IQ", i + 5, int(sof[i]) // 1000 + 777)
        if es >= 36:
            e += struct.pack("<III", 8000, 0x0F, 31800)
        if es >= 44:
            e += struct.pack("<q", int(frame_offsets[i]) if frame_offsets is not None else offset_ns)
        out += e
    return bytes(out)


def imu_bytes(t0: int, t1: int, version: int = 5, rate: int = 400, device_id: bytes = bytes(range(1, 17)),
              rng=None) -> bytes:
    rng = rng or np.random.default_rng(1)
    ts = np.arange(t0, t1, NS // rate, dtype=np.int64)
    hdr = struct.pack("<8sIIHHQQI", b"TRIMU001", version, rate, 2, 2, t0 - 3_000_000, 0, 6)
    hdr += device_id + bytes(64 - len(hdr) - 16)
    rows = np.zeros((len(ts), 80), np.uint8)
    rows[:, :8] = ts.astype("<u8").view(np.uint8).reshape(-1, 8)
    rows[:, 8:80] = rng.standard_normal((len(ts), 18)).astype("<f4").view(np.uint8).reshape(-1, 72)
    return hdr + rows.tobytes()


def tel_bytes(t0: int, t1: int, device_id: bytes = bytes(range(1, 9))) -> bytes:
    ts = np.arange(t0, t1, NS, dtype=np.int64)
    out = bytearray(struct.pack("<8sIII", b"TRTEL01\x00", 1, 32, len(ts)) + bytes(4) + device_id)
    for i, t in enumerate(ts):
        out += struct.pack("<QiIIHBB", int(t), 45000 + 10 * i, 1200000, 8000, 30, 0, 0)
    return bytes(out)


def _trak(tid, handler, timescale, stsd, durations, sizes, offsets, sync, name=b""):
    tkhd = M.fullbox(b"tkhd", 0, 3, struct.pack(">IIIII", 0, 0, tid, 0, 0), bytes(16),
                     struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000),
                     struct.pack(">II", 1920 << 16, 1080 << 16) if handler == b"vide" else bytes(8))
    tkhd = M.patch_duration(tkhd, int(np.sum(durations)) * 1000 // timescale, 20, 28)
    mdhd = M.fullbox(b"mdhd", 0, 0, struct.pack(">IIIII", 0, 0, timescale, int(np.sum(durations)), 0x55C40000))
    hdlr = M.fullbox(b"hdlr", 0, 0, bytes(4), handler, bytes(12), name + b"\x00")
    mhd = {b"vide": M.fullbox(b"vmhd", 0, 1, bytes(8)), b"soun": M.fullbox(b"smhd", 0, 0, bytes(4))}.get(
        handler, M.fullbox(b"nmhd", 0, 0))
    dinf = M.box(b"dinf", M.fullbox(b"dref", 0, 0, struct.pack(">I", 1), M.fullbox(b"url ", 0, 1)))
    return M.box(b"trak", tkhd, M.box(b"mdia", mdhd, hdlr, M.box(b"minf", mhd, dinf, M.stbl(
        stsd, np.asarray(durations), np.asarray(sizes), np.asarray(offsets), sync, False))))


def avc1_stsd() -> bytes:
    entry = M.box(b"avc1", bytes(6), struct.pack(">H", 1), bytes(16), struct.pack(">HH", 1920, 1080),
                  struct.pack(">II", 0x480000, 0x480000), bytes(4), struct.pack(">H", 1), bytes(32),
                  struct.pack(">Hh", 24, -1))
    return M.fullbox(b"stsd", 0, 0, struct.pack(">I", 1), entry)


def mp4a_stsd(rate: int) -> bytes:
    entry = M.box(b"mp4a", bytes(6), struct.pack(">H", 1), bytes(8), struct.pack(">HHHH", 2, 16, 0, 0),
                  struct.pack(">I", rate << 16))
    return M.fullbox(b"stsd", 0, 0, struct.pack(">I", 1), entry)


def write_mp4(path: Path, n_frames: int, *, gop: int = 30, audio_rate: int = 48000, tmf=None, tmfm: bytes | None = None,
              ctts: bool = False, two_descriptions: bool = False, fragmented: bool = False, seed: int = 0,
              video_ts: int = 15360, frame_dur: int = 512) -> dict:
    """A camera-like MP4. Returns the sample tables written (for checks)."""
    rng = np.random.default_rng(seed)
    v_sizes = rng.integers(800, 3000, n_frames)
    v_sizes[::gop] += 20000
    v_sync = np.zeros(n_frames, bool)
    v_sync[::gop] = True
    v_dur = np.full(n_frames, frame_dur, np.int64)
    v_dur[7] = 2 * frame_dur                       # an encoder timestamp jump, as on the cameras
    v_secs = v_dur.sum() / video_ts
    n_audio = int(v_secs * audio_rate / 1024) + 3
    a_sizes = rng.integers(200, 400, n_audio)
    a_dur = np.full(n_audio, 1024, np.int64)
    a_dur[2] = 491                                 # an odd-length frame, as on the cameras
    v_t = np.concatenate(([0], np.cumsum(v_dur)[:-1])) / video_ts
    a_t = np.concatenate(([0], np.cumsum(a_dur)[:-1])) / audio_rate

    body = bytearray()
    ftyp = M.box(b"ftyp", b"isom", struct.pack(">I", 0x200), b"isomiso2avc1mp41")
    pos = len(ftyp)
    v_off = np.zeros(n_frames, np.int64)
    a_off = np.zeros(n_audio, np.int64)
    vi = ai = 0
    sec = 0
    while vi < n_frames or ai < n_audio:          # ~1 s pieces: [free][mdat: video..., audio...]
        sec += 1
        piece = bytearray()
        start = pos + 8 + 8                       # after the free box and the mdat header
        while vi < n_frames and v_t[vi] < sec:
            v_off[vi] = start + len(piece)
            piece += rng.integers(0, 255, int(v_sizes[vi]), dtype=np.uint8).tobytes()
            vi += 1
        while ai < n_audio and a_t[ai] < sec:
            a_off[ai] = start + len(piece)
            piece += rng.integers(0, 255, int(a_sizes[ai]), dtype=np.uint8).tobytes()
            ai += 1
        chunk = (M.box(b"moof", bytes(16)) if fragmented else M.box(b"free", bytes(0))) + M.box(b"mdat", bytes(piece))
        body += chunk
        pos += len(chunk)
    traks = []
    stsd_v = avc1_stsd()
    tv = _trak(1, b"vide", video_ts, stsd_v, v_dur, v_sizes, v_off, v_sync, b"VideoHandler")
    if ctts:
        ct = M.fullbox(b"ctts", 0, 0, struct.pack(">I", 2), struct.pack(">IIII", 1, 0, n_frames - 1, 512))
        i = tv.index(b"stsc") - 4
        tv = bytearray(tv[:i] + ct + tv[i:])
        _fix_sizes(tv, len(ct))
        tv = bytes(tv)
    if two_descriptions:
        tv = bytearray(tv)
        i = tv.index(b"stsc") - 4
        new = M.fullbox(b"stsc", 0, 0, struct.pack(">I", 2), struct.pack(">IIIIII", 1, 1, 1, 10, 1, 2))
        (old_len,) = struct.unpack_from(">I", tv, i)
        tv[i:i + old_len] = new
        _fix_sizes(tv, len(new) - old_len)
        tv = bytes(tv)
    traks.append(tv)
    traks.append(_trak(2, b"soun", audio_rate, mp4a_stsd(audio_rate), a_dur, a_sizes, a_off, None, b"SoundHandler"))
    tmf_off = []
    if tmf:
        tmf_data = b"".join(c.data for c in tmf)
        mdat = M.box(b"mdat", tmf_data)
        o = pos + 8
        for c in tmf:
            tmf_off.append(o)
            o += len(c.data)
        body += mdat
        pos += len(mdat)
        stsd = M.fullbox(b"stsd", 0, 0, struct.pack(">I", 1), M.box(b"tmfd", bytes(6), struct.pack(">H", 1)))
        traks.append(_trak(3, b"meta", 1000, stsd, [c.dur_ms for c in tmf], [len(c.data) for c in tmf], tmf_off,
                           None, b"Trinet TMF"))
    mvhd = M.fullbox(b"mvhd", 0, 0, struct.pack(">IIII", 0, 0, 1000, int(v_secs * 1000)),
                     struct.pack(">IH", 0x10000, 0x100), bytes(10),
                     struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000), bytes(24),
                     struct.pack(">I", 4))
    udta = M.box(b"udta", M.box(b"tmfm", tmfm)) if tmfm else b""
    moov = M.box(b"moov", mvhd, *traks, udta)
    path.write_bytes(ftyp + bytes(body) + moov)
    return dict(v_sizes=v_sizes, v_dur=v_dur, v_sync=v_sync, a_dur=a_dur, a_sizes=a_sizes, video_ts=video_ts,
                audio_rate=audio_rate)


def _fix_sizes(buf: bytearray, delta: int) -> None:
    """After growing a box inside a trak by ``delta``, grow trak/mdia/minf/stbl."""
    for kind in (b"trak", b"mdia", b"minf", b"stbl"):
        i = buf.index(kind) - 4
        (sz,) = struct.unpack_from(">I", buf, i)
        struct.pack_into(">I", buf, i, sz + delta)


def make_kit(root: Path, *, n_frames: int = 400, with_tmf: bool = True, seed: int = 0) -> dict:
    """A wrist kit: a stereo head (master, v5, stale first entries) + two mono wrists (v5 slaves
    with per-frame offsets). Returns {camera: Cam}."""
    rng = np.random.default_rng(seed)
    period = 33_660_000
    cams = {}
    # head: master, shared .imu/.tel, L/R vts (R has one extra frame at the start)
    head = root / "Stereo-Head"
    head.mkdir(parents=True)
    base = "grp123456_cae8dabe_take0001"
    t_head = 500 * NS
    sof = t_head + np.arange(n_frames) * period + rng.integers(-20_000, 20_000, n_frames)
    sof[:4] = sof[4]                                    # stale first entries, as on the cameras
    imu = imu_bytes(t_head - NS, t_head + n_frames * period + NS, rng=rng)
    tel = tel_bytes(t_head - 2 * NS, t_head + n_frames * period + NS)
    (head / f"{base}.imu").write_bytes(imu)
    (head / f"{base}.tel").write_bytes(tel)
    (head / f"calibration_cae8dabe_rig_20260921.json").write_text(json.dumps({"format": "test"}))
    for eye, s in (("L", sof), ("R", np.concatenate(([sof[0] - period], sof[:-1])))):
        vts = vts_bytes(s, 5, 0, 0, 3, frame_offsets=np.zeros(len(s), np.int64), frame_numbers=np.zeros(len(s)))
        (head / f"{base}_{eye}.vts").write_bytes(vts)
        meta = TW.build_meta_json(TW.MetaStrings(device_id="cae8dabe" + "0" * 24, eye=eye,
                                                 pair_file=f"{base}_{'R' if eye == 'L' else 'L'}.mp4", codec="h264"),
                                  imu, vts, tel)
        write_mp4(head / f"{base}_{eye}.mp4", len(s), audio_rate=44100, tmf=TW.encode(imu, vts, tel) if with_tmf else None,
                  tmfm=meta if with_tmf else None, seed=seed + (eye == "R"))
    cams["head"] = Cam(head, base, True, int(sof[0]), 0, n_frames)
    # wrists: slaves on their own clocks, keyframes NOT aligned with the head's
    for side, tag, local0, off, shift in (("Left", "23890f5f", 900 * NS, -400 * NS - 261_000_000, 11),
                                          ("Right", "990dd5dd", 300 * NS, 200 * NS - 209_000_000, 23)):
        folder = root / f"Mono-{side}"
        folder.mkdir()
        b = f"grp123456_{tag}_1"
        master0 = t_head + shift * period
        s = (master0 - off) + np.arange(n_frames) * period + rng.integers(-10_000, 10_000, n_frames)
        foff = off + np.cumsum(rng.integers(-300, 300, n_frames))     # the live offset drifts
        vts = vts_bytes(s, 5, off, 0, 1, frame_offsets=foff)
        im = imu_bytes(int(s[0]) - NS // 2, int(s[-1]) + NS // 2, device_id=bytes.fromhex(tag) + bytes(12), rng=rng)
        (folder / f"{b}.vts").write_bytes(vts)
        (folder / f"{b}.imu").write_bytes(im)
        (folder / f"{b}.json").write_text(json.dumps({"format": "trinet-recording-meta/1", "session": 123456,
                                                      "device_id": tag + "0" * 24, "device_tag": tag, "segment": 1,
                                                      "role": "slave", "master_clock_offset_ns": off}))
        meta = TW.build_meta_json(TW.MetaStrings(fw_version="0.5.4", hw_generation="v4", codec="h264"), im, vts)
        write_mp4(folder / f"{b}.mp4", n_frames, tmf=TW.encode(im, vts) if with_tmf else None,
                  tmfm=meta if with_tmf else None, seed=seed + shift)
        cams[side.lower()] = Cam(folder, b, False, int(s[0]), off, n_frames)
    return cams


# =========================================================================== fragmented (as the camera records)
SPS = bytes.fromhex("6764002aac2b40780227e5c05a808080a0000003002000000783c60ca8")
PPS = bytes.fromhex("68ee3cb0")


def avc1_stsd_avcc() -> bytes:
    """An avc1 sample entry with an avcC (4-byte NAL lengths), as the camera's muxer writes it."""
    avcc = M.box(b"avcC", bytes((1, 0x64, 0, 0x2A, 0xFF, 0xE1)), struct.pack(">H", len(SPS)), SPS,
                 bytes((1,)), struct.pack(">H", len(PPS)), PPS)
    entry = M.box(b"avc1", bytes(6), struct.pack(">H", 1), bytes(16), struct.pack(">HH", 1920, 1080),
                  struct.pack(">II", 0x480000, 0x480000), bytes(4), struct.pack(">H", 1), bytes(32),
                  struct.pack(">Hh", 24, -1), avcc)
    return M.fullbox(b"stsd", 0, 0, struct.pack(">I", 1), entry)


KEY_SEI_UUID = b"TRINETSDENCKEYv1"
# the clear key SEI an SD-encrypted camera puts before every keyframe (H.264 NAL 6, user_data_unregistered, 284 bytes
# of payload: UUID + 01 | alg 2 | 00 00 | key_id(8) | wrapped(256)), as a length-prefixed NAL
KEY_SEI = bytes((6, 5, 255, 284 - 255)) + KEY_SEI_UUID + bytes((1, 2, 0, 0)) + bytes(range(8)) + \
    bytes((i * 37 + 11) % 251 + 1 for i in range(256)) + b"\x80"
KEY_SEI_LEN = 4 + len(KEY_SEI)


def _video_sample(rng, size: int, key: bool, encrypted: bool = False) -> bytes:
    """A length-prefixed NAL chain of exactly ``size`` bytes (SPS + PPS [+ key SEI] + IDR, or one P slice)."""
    out = b""
    if key:
        out = struct.pack(">I", len(SPS)) + SPS + struct.pack(">I", len(PPS)) + PPS
        if encrypted:
            out += struct.pack(">I", len(KEY_SEI)) + KEY_SEI
    rest = size - len(out) - 4
    nal = bytes((0x65 if key else 0x41,)) + rng.integers(0, 255, rest - 1, dtype=np.uint8).tobytes()
    return out + struct.pack(">I", rest) + nal


def _stbl_chunked(stsd: bytes, durations, sizes, chunk_offsets, per_chunk, sync, extra=()) -> bytes:
    """A sample table with several samples per chunk (the muxer's first-second index)."""
    n = len(sizes)
    d = np.asarray(durations, np.int64)
    change = np.flatnonzero(np.diff(d)) + 1 if n else np.zeros(0, int)
    starts = np.concatenate(([0], change)) if n else np.zeros(0, int)
    runs = np.diff(np.concatenate((starts, [n]))) if n else np.zeros(0, int)
    parts = [stsd, M.fullbox(b"stts", 0, 0, struct.pack(">I", len(starts)),
                             np.stack([runs, d[starts]], 1).astype(">u4").tobytes() if n else b"")]
    if sync is not None and not np.all(sync):
        idx = (np.flatnonzero(sync) + 1).astype(">u4")
        parts.append(M.fullbox(b"stss", 0, 0, struct.pack(">I", len(idx)), idx.tobytes()))
    ent = []
    for i, k in enumerate(per_chunk):
        if not ent or ent[-1][1] != k:
            ent.append((i + 1, k, 1))
    parts.append(M.fullbox(b"stsc", 0, 0, struct.pack(">I", len(ent)), b"".join(struct.pack(">III", *e) for e in ent)))
    parts.append(M.fullbox(b"stsz", 0, 0, struct.pack(">II", 0, n), np.asarray(sizes).astype(">u4").tobytes()))
    parts.append(M.fullbox(b"stco", 0, 0, struct.pack(">I", len(chunk_offsets)),
                           np.asarray(chunk_offsets).astype(">u4").tobytes()))
    parts.extend(extra)
    return M.box(b"stbl", *parts)


def _trak_boxes(tid: int, handler: bytes, timescale: int, media_dur: int, movie_dur: int, name: bytes):
    tkhd = M.fullbox(b"tkhd", 0, 3, struct.pack(">IIIII", 0, 0, tid, 0, movie_dur), bytes(16),
                     struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000),
                     struct.pack(">II", 1920 << 16, 1080 << 16) if handler == b"vide" else bytes(8))
    mdhd = M.fullbox(b"mdhd", 0, 0, struct.pack(">IIIII", 0, 0, timescale, media_dur, 0x55C40000))
    hdlr = M.fullbox(b"hdlr", 0, 0, bytes(4), handler, bytes(12), name + b"\x00")
    mhd = M.fullbox(b"vmhd", 0, 1, bytes(8)) if handler == b"vide" else M.fullbox(b"smhd", 0, 0, bytes(4))
    dinf = M.box(b"dinf", M.fullbox(b"dref", 0, 0, struct.pack(">I", 1), M.fullbox(b"url ", 0, 1)))
    return tkhd, mdhd, hdlr, mhd, dinf


ROLL_SGPD = M.fullbox(b"sgpd", 1, 0, b"roll", struct.pack(">III", 2, 1, 0), struct.pack(">h", -1))


def roll_sbgp(n: int) -> bytes:
    return M.fullbox(b"sbgp", 0, 0, b"roll", struct.pack(">III", 1, n, 1))


def write_fragmented_mp4(path: Path, n_frames: int, *, gop: int = 30, audio_rate: int = 48000, seed: int = 0,
                         video_ts: int = 15360, frame_dur: int = 512, clean_close: bool = True,
                         tfdt_gap: tuple[int, int] | None = None, sparse_gap: int = 0, sparse_after: int = 3,
                         audio: bool = True, v_size: tuple[int, int] = (800, 3000), key_size: int = 20000,
                         a_size: tuple[int, int] = (200, 400), encrypted: bool = False) -> dict:
    """A recording as the camera's muxer leaves it before the clean finish: ftyp, a stub moov (the first
    GOP, chunked tables, mvex/trex; audio 'roll' sgpd/sbgp), the first GOP's mdat, then one moof + mdat
    per GOP (tfhd 0x39 explicit base, tfdt v1, trun 0x305 / 0x301), and ``mfra`` when the muxer closed
    (``clean_close``). Video samples are real NAL-unit chains (random payload); audio random bytes.
    ``tfdt_gap=(fragment, ticks)``: that fragment's video tfdt is later than its samples by ``ticks``
    (the previous sample must stretch). ``sparse_gap``: a ``free`` box of that many bytes (a sparse
    hole) after fragment ``sparse_after``, so later offsets pass 4 GiB. ``v_size`` / ``key_size`` /
    ``a_size``: sample sizes (small ones make fixture-sized files). ``encrypted``: every keyframe
    carries the camera's clear key SEI (UUID ``TRINETSDENCKEYv1``) as an SD-encrypted take does.
    Returns the expected tables (offsets, sizes, durations, sync) and the box layout."""
    rng = np.random.default_rng(seed)
    v_sizes = rng.integers(v_size[0], v_size[1], n_frames).astype(np.int64)
    v_sync = np.zeros(n_frames, bool)
    v_sync[::gop] = True
    v_sizes[v_sync] += key_size + (KEY_SEI_LEN if encrypted else 0)
    v_dur = np.full(n_frames, frame_dur, np.int64)
    if n_frames > 9:
        v_dur[7] = 2 * frame_dur                       # an encoder timestamp jump, as on the cameras
    v_dts = np.concatenate(([0], np.cumsum(v_dur)[:-1]))
    v_secs = v_dur.sum() / video_ts
    n_audio = int(v_secs * audio_rate / 1024) + 2 if audio else 0
    a_sizes = rng.integers(a_size[0], a_size[1], n_audio).astype(np.int64)
    a_dur = np.full(n_audio, 1024, np.int64)
    jit = rng.random(n_audio) < 0.3
    a_dur[jit] += rng.choice([-1, 1], int(jit.sum()))   # the capture clock servo's +-1 tick jitter
    a_t = np.concatenate(([0], np.cumsum(a_dur)[:-1])) / audio_rate if n_audio else np.zeros(0)
    v_t = v_dts / video_ts
    v_data = [_video_sample(rng, int(v_sizes[i]), bool(v_sync[i]), encrypted) for i in range(n_frames)]
    a_data = [rng.integers(0, 255, int(a_sizes[j]), dtype=np.uint8).tobytes() for j in range(n_audio)]
    keys = list(np.flatnonzero(v_sync)) + [n_frames]
    groups = [(keys[g], keys[g + 1]) for g in range(len(keys) - 1)]          # GOP frame ranges
    t_edges = [v_t[a] for a, _b in groups] + [np.inf]
    a_group = np.searchsorted(np.array(t_edges[1:]), a_t, side="right") if n_audio else np.zeros(0, int)
    v_off = np.zeros(n_frames, np.int64)
    a_off = np.zeros(n_audio, np.int64)
    stsd_v, stsd_a = avc1_stsd_avcc(), mp4a_stsd(audio_rate)
    ftyp = M.box(b"ftyp", b"isom", struct.pack(">I", 0x200), b"isomiso2avc1mp41")

    # ---- the first GOP: stub moov + mdat (chunks alternate video / audio)
    g0a, g0b = groups[0]
    va = list(range(g0a, g0b))
    aa = list(np.flatnonzero(a_group == 0))
    chunks = []                                       # (track, [sample indices])
    while va or aa:
        if va:
            chunks.append(("v", va[:8]))
            va = va[8:]
        if aa:
            chunks.append(("a", aa[:12]))
            aa = aa[12:]

    def stub_moov(mdat_start: int) -> bytes:
        pos = mdat_start + 8
        v_chunks, a_chunks, v_per, a_per = [], [], [], []
        for tr, idx in chunks:
            (v_chunks if tr == "v" else a_chunks).append(pos)
            (v_per if tr == "v" else a_per).append(len(idx))
            for i in idx:
                if tr == "v":
                    v_off[i] = pos
                    pos += int(v_sizes[i])
                else:
                    a_off[i] = pos
                    pos += int(a_sizes[i])
        nv = g0b - g0a
        na = int((a_group == 0).sum())
        vd = int(v_dur[:nv].sum())
        tk = _trak_boxes(1, b"vide", video_ts, vd, vd * 1000 // video_ts, b"VideoHandler")
        st = _stbl_chunked(stsd_v, v_dur[:nv], v_sizes[:nv], v_chunks, v_per, v_sync[:nv])
        traks = [M.box(b"trak", tk[0], M.box(b"mdia", tk[1], tk[2], M.box(b"minf", tk[3], tk[4], st)))]
        trex = [M.fullbox(b"trex", 0, 0, struct.pack(">IIIII", 1, 1, 0, 0, 0))]
        if audio:
            ad = int(a_dur[:na].sum())
            tk = _trak_boxes(2, b"soun", audio_rate, ad, ad * 1000 // audio_rate, b"SoundHandler")
            st = _stbl_chunked(stsd_a, a_dur[:na], a_sizes[:na], a_chunks, a_per, None,
                               extra=(ROLL_SGPD, roll_sbgp(na)))
            traks.append(M.box(b"trak", tk[0], M.box(b"mdia", tk[1], tk[2], M.box(b"minf", tk[3], tk[4], st))))
            trex.append(M.fullbox(b"trex", 0, 0, struct.pack(">IIIII", 2, 1, 0, 0, 0)))
        mvhd = M.fullbox(b"mvhd", 0, 0, struct.pack(">IIII", 0, 0, 1000, int(v_dur[:nv].sum()) * 1000 // video_ts),
                         struct.pack(">IH", 0x10000, 0x100), bytes(10),
                         struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000), bytes(24),
                         struct.pack(">I", 3 if audio else 2))
        return M.box(b"moov", mvhd, *traks, M.box(b"mvex", *trex))

    probe = stub_moov(0)
    mdat_start = len(ftyp) + len(probe)
    moov = stub_moov(mdat_start)
    first = b"".join(v_data[i] if tr == "v" else a_data[i] for tr, idx in chunks for i in idx)
    out = bytearray(ftyp + moov + M.box(b"mdat", first))
    layout = {"stub": len(ftyp), "moofs": [], "mfra": None, "sparse": None, "first_mdat": mdat_start}

    # ---- one fragment per further GOP
    sparse_written = False
    for g in range(1, len(groups)):
        if sparse_gap and g == sparse_after + 1 and not sparse_written:
            layout["sparse"] = (len(out), sparse_gap)
            out += struct.pack(">I4sQ", 1, b"free", sparse_gap)       # (the payload is written as a hole)
            out += b"\x00" * 0                                         # placeholder: see below
            sparse_written = True
            break
        _frag(out, g, groups, a_group, v_sizes, a_sizes, v_dur, a_dur, v_dts, v_sync, v_data, a_data, v_off, a_off,
              layout, tfdt_gap)
    tail_groups = range(sparse_after + 1, len(groups)) if sparse_written else range(0)
    if sparse_written:
        # write the head, then the hole, then the rest of the fragments at their real (> 4 GiB) offsets
        with open(path, "wb") as f:
            f.write(out)
            base = len(out) + sparse_gap - 16
            f.seek(base)
            rest = bytearray()
            pos0 = base
            for g in tail_groups:
                _frag(rest, g, groups, a_group, v_sizes, a_sizes, v_dur, a_dur, v_dts, v_sync, v_data, a_data, v_off,
                      a_off, layout, tfdt_gap, base=pos0)
            if clean_close:
                layout["mfra"] = pos0 + len(rest)
                rest += _mfra(layout["moofs"])
            f.write(rest)
    else:
        if clean_close:
            layout["mfra"] = len(out)
            out += _mfra(layout["moofs"])
        Path(path).write_bytes(bytes(out))
    v_dur_true = v_dur.copy()
    if tfdt_gap:
        k, ticks = tfdt_gap
        v_dur_true[groups[k][0] - 1] += ticks
    return dict(v_sizes=v_sizes, v_off=v_off, v_dur=v_dur_true, v_sync=v_sync, a_sizes=a_sizes, a_off=a_off,
                a_dur=a_dur, video_ts=video_ts, audio_rate=audio_rate, layout=layout, groups=groups,
                a_group=a_group, stsd_v=stsd_v, stsd_a=stsd_a, n_fragments=len(groups) - 1)


def _frag(out: bytearray, g, groups, a_group, v_sizes, a_sizes, v_dur, a_dur, v_dts, v_sync, v_data, a_data, v_off,
          a_off, layout, tfdt_gap, base: int = 0) -> None:
    a, b = groups[g]
    vi = list(range(a, b))
    ai = list(np.flatnonzero(a_group == g))
    moof_at = base + len(out)
    vdt = int(v_dts[a]) + (tfdt_gap[1] if tfdt_gap and tfdt_gap[0] == g else 0)
    adt = int(a_dur[:ai[0]].sum()) if ai else 0

    def moof(data_v: int, data_a: int) -> bytes:
        trafs = [M.box(b"traf",
                       M.fullbox(b"tfhd", 0, 0x39, struct.pack(">IQIII", 1, moof_at, 512, 0, 0x01010000)),
                       M.fullbox(b"tfdt", 1, 0, struct.pack(">Q", vdt)),
                       M.fullbox(b"trun", 0, 0x305, struct.pack(">IiI", len(vi), data_v, 0x02000000),
                                 b"".join(struct.pack(">II", int(v_dur[i]), int(v_sizes[i])) for i in vi)))]
        if len(ai):
            trafs.append(M.box(b"traf",
                               M.fullbox(b"tfhd", 0, 0x39, struct.pack(">IQIII", 2, moof_at, 1024, 0, 0)),
                               M.fullbox(b"tfdt", 1, 0, struct.pack(">Q", adt)),
                               M.fullbox(b"trun", 0, 0x301, struct.pack(">Ii", len(ai), data_a),
                                         b"".join(struct.pack(">II", int(a_dur[j]), int(a_sizes[j])) for j in ai))))
        return M.box(b"moof", M.fullbox(b"mfhd", 0, 0, struct.pack(">I", g)), *trafs)

    vbytes = int(sum(int(v_sizes[i]) for i in vi))
    probe = moof(0, 0)
    m = moof(len(probe) + 8, len(probe) + 8 + vbytes)
    pos = moof_at + len(m) + 8
    for i in vi:
        v_off[i] = pos
        pos += int(v_sizes[i])
    for j in ai:
        a_off[j] = pos
        pos += int(a_sizes[j])
    out += m + M.box(b"mdat", b"".join(v_data[i] for i in vi) + b"".join(a_data[j] for j in ai))
    layout["moofs"].append(moof_at)


def _mfra(moofs) -> bytes:
    tfra = M.fullbox(b"tfra", 1, 0, struct.pack(">III", 1, 0, len(moofs)),
                     b"".join(struct.pack(">QQBBB", i, o, 1, 1, 1) for i, o in enumerate(moofs)))
    body = tfra
    return M.box(b"mfra", body, M.fullbox(b"mfro", 0, 0, struct.pack(">I", len(body) + 8 + 16)))


def flat_moov(exp: dict, *, tmf_chunks=None, tmf_offsets=None, tmfm: bytes | None = None, tmfc: bytes | None = None,
              double: bool = False) -> bytes:
    """The complete flat moov a camera's finalize appends, built from the generator's own tables (not
    by trinet_tools.repair). ``double``: every sample listed twice (the old firmware's re-run bug)."""
    rep = 2 if double else 1
    vs, vo, vd = np.tile(exp["v_sizes"], rep), np.tile(exp["v_off"], rep), np.tile(exp["v_dur"], rep)
    sync = np.tile(exp["v_sync"], rep)
    def trak(tk, st):
        return M.box(b"trak", tk[0], M.box(b"mdia", tk[1], tk[2], M.box(b"minf", tk[3], tk[4], st)))

    traks = [trak(_trak_boxes(1, b"vide", exp["video_ts"], int(vd.sum()), int(vd.sum()) * 1000 // exp["video_ts"],
                              b"VideoHandler"),
                  M.stbl(exp["stsd_v"], vd, vs, vo, sync, bool(vo.max() > 0xFFFFFFFF)))]
    if len(exp["a_sizes"]):
        as_, ao, ad = np.tile(exp["a_sizes"], rep), np.tile(exp["a_off"], rep), np.tile(exp["a_dur"], rep)
        traks.append(trak(_trak_boxes(2, b"soun", exp["audio_rate"], int(ad.sum()),
                                      int(ad.sum()) * 1000 // exp["audio_rate"], b"SoundHandler"),
                          M.stbl(exp["stsd_a"], ad, as_, ao, None, bool(ao.max() > 0xFFFFFFFF))))
    if tmf_chunks:
        from trinet_tools.cut import _synth_tmf_boxes
        bx = _synth_tmf_boxes(3)
        d = np.array([c.dur_ms for c in tmf_chunks], np.int64)
        s = np.array([len(c.data) for c in tmf_chunks], np.int64)
        tkhd = M.patch_duration(bx["tkhd"], int(d.sum()), 20, 28)
        mdhd = M.patch_duration(bx["mdhd"], int(d.sum()), 16, 24)
        traks.append(trak((tkhd, mdhd, bx["hdlr"], bx["mhd"], bx["dinf"]),
                          M.stbl(bx["stsd"], d, s, np.asarray(tmf_offsets), None,
                                 bool(np.max(tmf_offsets) > 0xFFFFFFFF))))
    mvhd = M.fullbox(b"mvhd", 0, 0, struct.pack(">IIII", 0, 0, 1000, int(vd.sum()) * 1000 // exp["video_ts"]),
                     struct.pack(">IH", 0x10000, 0x100), bytes(10),
                     struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000), bytes(24),
                     struct.pack(">I", 4))
    udta = [M.box(b"tmfm", tmfm)] if tmfm else []
    if tmfc:
        udta.append(M.box(b"tmfc", tmfc))
    return M.box(b"moov", mvhd, *traks, *([M.box(b"udta", *udta)] if udta else []))


def camera_finish(path: Path, exp: dict, *, tmf_chunks=None, tmfm: bytes | None = None, tmfc: bytes | None = None,
                  rename="all", double: bool = False) -> None:
    """The camera's clean finish (``mp4_flatten_finalize_append`` + ``mp4_flatten_in_place``), or part of it:
    append the TMF mdat + the flat moov; then rename the stub moov and the first ``rename`` moofs
    ("all": every moof and mfra; "none": nothing -- the phase-1 state a cut between the eyes leaves)."""
    size = Path(path).stat().st_size
    offs = None
    mdat = b""
    if tmf_chunks:
        body = b"".join(c.data for c in tmf_chunks)
        offs = size + 8 + np.concatenate(([0], np.cumsum([len(c.data) for c in tmf_chunks])[:-1]))
        mdat = M.box(b"mdat", body)
    moov = flat_moov(exp, tmf_chunks=tmf_chunks, tmf_offsets=offs, tmfm=tmfm, tmfc=tmfc, double=double)
    with open(path, "r+b") as f:
        f.seek(size)
        f.write(mdat + moov)
        if rename == "none":
            return
        lay = exp["layout"]
        f.seek(lay["stub"] + 4)
        f.write(b"free")
        moofs = lay["moofs"] if rename == "all" else lay["moofs"][:int(rename)]
        for o in moofs:
            f.seek(o + 4)
            f.write(b"free")
        if rename == "all" and lay["mfra"] is not None:
            f.seek(lay["mfra"] + 4)
            f.write(b"free")


def torn_tmf(path: Path, tmf_chunks, keep: int) -> None:
    """The finish cut while the TMF mdat was being written: its header (full size) + ``keep`` bytes."""
    body = b"".join(c.data for c in tmf_chunks)
    with open(path, "ab") as f:
        f.write(struct.pack(">I4s", len(body) + 8, b"mdat") + body[:keep])


def _intrinsics(fx: float) -> dict:
    return {"intrinsics": {"image_size": [1920, 1080], "model": "equidistant", "fx": fx, "fy": fx + 2.0,
                           "cx": 960.0, "cy": 540.0, "distortion": [0.03, 0.02, -0.01, 0.005]},
            "timeshift_cam_imu_s": 0.005, "reprojection_rms_px": 0.4}


STEREO_CALIBRATION = {  # a stereo head's rig calibration file, as the card carries it (trinet-stereo-calibration/1)
    "format": "trinet-stereo-calibration/1", "convention": "cam0 = scene-LEFT (_L file)",
    "cameras": [_intrinsics(627.7), _intrinsics(629.1)],
    "T_cam0_imu": [[1, 0, 0, 0.01], [0, 1, 0, 0.0], [0, 0, 1, 0.0], [0, 0, 0, 1]],
    "T_cam1_cam0": [[1, 0, 0, -0.06], [0, 1, 0, 0.0], [0, 0, 1, 0.0], [0, 0, 0, 1]],
    "imu": {"accelerometer_noise_density": 0.01, "gyroscope_noise_density": 0.001,
            "accelerometer_random_walk": 0.0002, "gyroscope_random_walk": 0.00002, "rate_hz": 400}}


def tkey_bytes() -> bytes:
    """A take's SD-encryption key file (``<base>.tkey``, 272 bytes): TKEY | 01 | alg 2 | 00 00 | key_id | wrapped."""
    return b"TKEY" + bytes((1, 2, 0, 0)) + bytes(range(8)) + bytes((i * 53 + 7) % 256 for i in range(256))


def encrypt_sidecar(path: Path, seed: int = 0) -> None:
    """A sidecar as an SD-encrypted camera writes it: every byte (the magic too) under a keystream, size kept."""
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    ks = np.random.default_rng(seed + 99).integers(0, 256, len(data), dtype=np.uint8)
    Path(path).write_bytes((data ^ ks).tobytes())


def make_power_cut_kit(root: Path, *, n_frames: int = 400, seed: int = 0, marker: bool = True,
                       head_cut: int = 9000, wrist_left_cut: int | None = 5000, encrypted: bool = False) -> dict:
    """``make_kit``'s wrist kit as a power cut leaves it: the stereo head never finished (both eyes
    fragmented: L cut ``head_cut`` bytes into its last fragment's data, R whole) with its
    ``<take>.inprogress`` marker (``boot_id=``); the left wrist fragmented and cut short, the right
    wrist fragmented (mono cameras write no marker); sidecars as recorded (a partial last record).
    Returns make_kit's cameras + {"boot_id", "expected": {file name: tables}}."""
    cams = make_kit(root, n_frames=n_frames, with_tmf=False, seed=seed)
    (cams["head"].folder / "calibration_cae8dabe_rig_20260921.json").write_text(json.dumps(STEREO_CALIBRATION))
    expected = {}
    boot = "0123456789abcdef0123456789abcdef"
    for name, cam in cams.items():
        vids = [f"{cam.base}_L.mp4", f"{cam.base}_R.mp4"] if cam.stereo else [f"{cam.base}.mp4"]
        for k, v in enumerate(vids):
            p = cam.folder / v
            exp = write_fragmented_mp4(p, cam.n_frames, audio_rate=44100 if cam.stereo else 48000,
                                       seed=seed + 31 * k + len(name), clean_close=not (name == "left"),
                                       encrypted=encrypted)
            cut = head_cut if (cam.stereo and v.endswith("_L.mp4")) else wrist_left_cut if name == "left" else None
            if cut:
                lay = exp["layout"]
                last = lay["moofs"][-1]
                with open(p, "r+b") as f:
                    f.truncate(last + 1200 + cut)
            expected[v] = exp
        if cam.stereo and marker:
            (cam.folder / f"{cam.base}.inprogress").write_text(f"boot_id={boot}\n")
        for side in (cam.folder / f"{cam.base}.imu",):
            with open(side, "ab") as f:
                f.write(bytes(37))                     # a partial last record (never synced)
        if encrypted:                                  # one key file per take; every sidecar is ciphertext
            (cam.folder / f"{cam.base}.tkey").write_bytes(tkey_bytes())
            for i, side in enumerate(sorted(cam.folder.glob(f"{cam.base}*"))):
                if side.suffix in (".vts", ".imu", ".tel"):
                    encrypt_sidecar(side, seed + i)
    return {"cams": cams, "boot_id": boot, "expected": expected}
