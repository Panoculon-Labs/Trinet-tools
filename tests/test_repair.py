# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""Repairing recordings a power cut left unfinished (``trinet_tools.repair``).

Synthetic recordings are laid out as the camera's muxer writes them (``synth_mp4.write_fragmented_mp4``:
stub moov + mvex, one moof/mdat per GOP, mfra on a clean close) and finished or cut as the camera's
finalize / a power cut leave them (``camera_finish``, ``torn_tmf``, truncation). The real power-cut
file of sample 1 (``Mono-Left/*.mp4.orig``: stub moov, 143 fragments, mfra, a TMF mdat cut 4.3 MB
short) is repaired on a copy when the sample recordings are there.
"""

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests import synth_mp4 as S
from trinet_tools import cut as C
from trinet_tools import mp4 as M
from trinet_tools import repair as R
from trinet_tools import tmf_write as TW
from trinet_tools.reader import read_vts
from trinet_tools.tmf import read_tmf

SAMPLES = Path(os.environ.get("TRINET_SAMPLES", Path.home() / "PanoculonLabs" / "Data" / "wrist_kit"))
ORIG = SAMPLES / "sample1" / "Mono-Left" / "grp280625_23890f5f_1.mp4.orig"
NS = S.NS


def _mono(d: Path, n: int = 200, name: str = "grp1_aabbccdd_1", **kw):
    """A mono camera's files: fragmented MP4 + .vts / .imu (the MP4 as the muxer left it)."""
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.mp4"
    exp = S.write_fragmented_mp4(p, n, **kw)
    t0 = 100 * NS
    period = 33_333_333
    sof = t0 + np.arange(n) * period
    (d / f"{name}.vts").write_bytes(S.vts_bytes(sof, 5, -261_000_000, 0, 1, frame_offsets=np.full(n, -261_000_000)))
    (d / f"{name}.imu").write_bytes(S.imu_bytes(t0 - NS // 2, int(sof[-1]) + NS // 2,
                                                device_id=bytes.fromhex("aabbccdd") + bytes(12)))
    return p, exp


def _table_eq(track, offs, sizes, durs=None, sync=None):
    assert track.n == len(sizes)
    assert np.array_equal(track.offsets, offs) and np.array_equal(track.sizes, sizes)
    if durs is not None:
        assert np.array_equal(track.durations, durs)
    if sync is not None:
        got = track.sync if track.sync is not None else np.ones(track.n, bool)
        assert np.array_equal(got, sync)


def _samples_unchanged(path: Path, ref: Path, exp: dict, n: int | None = None):
    """Every expected sample's bytes are where they were (nothing moved / overwritten)."""
    with open(path, "rb") as a, open(ref, "rb") as b:
        for offs, sizes in ((exp["v_off"], exp["v_sizes"]), (exp["a_off"], exp["a_sizes"])):
            for o, s in list(zip(offs, sizes))[:n]:
                a.seek(int(o))
                b.seek(int(o))
                assert a.read(int(s)) == b.read(int(s))


def _box_walk_ends_at_eof(path: Path) -> list[bytes]:
    sc = R.scan(path)
    assert sc.tail is None, sc.tail
    return [b.kind for b in sc.boxes]


# ----------------------------------------------------------------- classify
def test_classify_every_case(tmp_path):
    p, exp = _mono(tmp_path / "frag")
    assert R.classify(p) == "fragmented"
    # a flat recording (ffmpeg-like, or a cut) is finished
    S.write_mp4(tmp_path / "flat.mp4", 120)
    assert R.classify(tmp_path / "flat.mp4") == "ok"
    # cut in the middle of the last fragment's data / of its moof / of the stub's first mdat
    lay = exp["layout"]
    for name, at in (("mid_mdat", lay["moofs"][-1] + 3000), ("mid_moof", lay["moofs"][-1] + 100)):
        q = tmp_path / f"{name}.mp4"
        shutil.copyfile(p, q)
        os.truncate(q, at)
        assert R.classify(q) == "cut_short"
    # the clean finish cut while the TMF mdat was being written (after the muxer's mfra)
    q = tmp_path / "torn_tmf.mp4"
    shutil.copyfile(p, q)
    chunks = TW.encode((tmp_path / "frag" / "grp1_aabbccdd_1.imu").read_bytes(),
                       (tmp_path / "frag" / "grp1_aabbccdd_1.vts").read_bytes())
    S.torn_tmf(q, chunks, 500)
    assert R.classify(q) == "cut_short"
    # camera-finished, and every way the finish can be interrupted
    for rename, want in (("all", "ok"), ("none", "interrupted"), (2, "interrupted")):
        q = tmp_path / f"fin_{rename}.mp4"
        shutil.copyfile(p, q)
        S.camera_finish(q, exp, tmf_chunks=chunks, tmfm=b'{"tmf_schema":2}', rename=rename)
        assert R.classify(q) == want, rename
    q = tmp_path / "doubled.mp4"
    shutil.copyfile(p, q)
    S.camera_finish(q, exp, rename="all", double=True)
    assert R.classify(q) == "interrupted"
    # nothing to repair
    (tmp_path / "ftyp_only.mp4").write_bytes(M.box(b"ftyp", b"isom", bytes(4)))
    assert R.classify(tmp_path / "ftyp_only.mp4") == "no_index"
    q = tmp_path / "stub_only.mp4"
    with open(p, "rb") as f:
        head = f.read(exp["layout"]["first_mdat"])
    q.write_bytes(head)                                   # ftyp + stub moov, its first mdat never written
    assert R.classify(q) == "header_only"
    q2 = tmp_path / "partial_moov.mp4"
    q2.write_bytes(head[:exp["layout"]["stub"] + 40])
    assert R.classify(q2) == "no_index"


# ----------------------------------------------------------------- repair: fragmented / cut short
def test_fragmented_file_is_rebuilt_from_the_stub_and_every_fragment(tmp_path):
    p, exp = _mono(tmp_path / "cam")
    (tmp_path / "cam" / "grp1_aabbccdd_1.inprogress").write_text("boot_id=" + "ab" * 16 + "\n")
    ref = tmp_path / "ref.mp4"
    shutil.copyfile(p, ref)
    rep = R.repair_mp4(p)
    assert rep.ok and rep.repaired and rep.case == "fragmented" and rep.reason is None
    assert rep.fragments == exp["n_fragments"] and rep.video_frames == 200 and rep.vts_frames == 200
    assert rep.tmf == "built" and rep.boot_id_source == "marker" and rep.dropped_samples == 0
    assert R.classify(p) == "ok"
    m = M.read_movie(p)
    v, a = m.track("vide"), m.track("soun")
    _table_eq(v, exp["v_off"], exp["v_sizes"], exp["v_dur"], exp["v_sync"])
    _table_eq(a, exp["a_off"], exp["a_sizes"])
    assert np.all(a.durations == 1024) and rep.audio_snapped > 0          # the servo jitter snapped, as the camera
    _samples_unchanged(p, ref, exp)
    # the index is the camera's: no mvex, the old one retired, the AAC roll group kept
    kinds = _box_walk_ends_at_eof(p)
    assert kinds.count(b"moov") == 1 and b"moof" not in kinds and b"mfra" not in kinds
    data = p.read_bytes()
    last_moov = data[data.rindex(b"moov") - 4:]
    assert b"mvex" not in last_moov and b"sgpd" in last_moov and b"sbgp" in last_moov
    # the metadata: TMF track = the sidecars, tmfm like a finished file's (+ the marker's boot id)
    t = read_tmf(p)
    assert t.vts_bytes() == (tmp_path / "cam" / "grp1_aabbccdd_1.vts").read_bytes()
    assert t.imu_bytes() == (tmp_path / "cam" / "grp1_aabbccdd_1.imu").read_bytes()
    assert t.meta["boot_id"] == "ab" * 16 and t.meta["boot_id_source"] == "marker"
    assert t.meta["device_id"] == "aabbccdd" + "0" * 24 and t.meta["codec"] == "h264"
    assert t.meta["drops"]["recorded"] == 200 and t.meta["repair"]["case"] == "fragmented"
    assert t.meta["generator"] == "trinet-tools-repair"
    # frames == the .vts entries, and the recording can be cut like any other
    assert read_vts(str(tmp_path / "cam" / "grp1_aabbccdd_1.vts")).num_frames == v.n


def test_repairing_twice_is_repairing_once(tmp_path):
    for kw, cut in ((dict(), None), (dict(clean_close=False), 4000)):
        d = tmp_path / f"c{cut}"
        p, exp = _mono(d, **kw)
        if cut:
            os.truncate(p, exp["layout"]["moofs"][-1] + cut)
        R.repair_mp4(p)
        once = p.read_bytes()
        rep = R.repair_mp4(p)
        assert rep.case == "ok" and not rep.repaired and p.read_bytes() == once
        assert R.repair_take(d)[0].case == "ok" and p.read_bytes() == once


def test_cut_short_keeps_every_whole_sample_and_closes_the_torn_box(tmp_path):
    p, exp = _mono(tmp_path / "cam", clean_close=False)
    last = exp["layout"]["moofs"][-1]
    cut_at = last + 900 + 30000                 # in the last fragment's data
    os.truncate(p, cut_at)
    ref = tmp_path / "ref.mp4"
    shutil.copyfile(p, ref)
    rep = R.repair_mp4(p)
    assert rep.ok and rep.case == "cut_short" and rep.torn_box_bytes > 0
    m = M.read_movie(p)
    v, a = m.track("vide"), m.track("soun")
    keep_v = exp["v_off"] + exp["v_sizes"] <= cut_at
    keep_a = exp["a_off"] + exp["a_sizes"] <= cut_at
    assert 0 < (~keep_v).sum() < 30 and rep.dropped_samples == (~keep_v).sum() + (~keep_a).sum()
    _table_eq(v, exp["v_off"][keep_v], exp["v_sizes"][keep_v], exp["v_dur"][keep_v], exp["v_sync"][keep_v])
    _table_eq(a, exp["a_off"][keep_a], exp["a_sizes"][keep_a])
    assert rep.frames_without_video == 200 - v.n and rep.seconds_lost > 0
    # the cut-off mdat now ends at the old end of the file; its bytes are all still there
    sc = R.scan(p)
    torn = next(b for b in sc.boxes if b.offset == last + _moof_size(ref, last))
    assert torn.kind == b"mdat" and torn.end == cut_at
    with open(p, "rb") as f, open(ref, "rb") as g:
        f.seek(torn.offset + 8)
        g.seek(torn.offset + 8)
        assert f.read(cut_at - torn.offset - 8) == g.read(cut_at - torn.offset - 8)
    _box_walk_ends_at_eof(p)


def _moof_size(path: Path, off: int) -> int:
    with open(path, "rb") as f:
        f.seek(off)
        return struct.unpack(">I", f.read(4))[0]


def test_a_cut_inside_a_moof_or_its_header_drops_only_that_fragment(tmp_path):
    for name, extra in (("in_moof", 200), ("in_header", 5)):
        p, exp = _mono(tmp_path / name, clean_close=False)
        last = exp["layout"]["moofs"][-1]
        os.truncate(p, last + extra)
        rep = R.repair_mp4(p)
        assert rep.ok, rep.reason
        v = M.read_movie(p).track("vide")
        a, b = exp["groups"][-1]
        assert v.n == a                                            # every frame before the last fragment
        _box_walk_ends_at_eof(p)


def test_torn_metadata_after_a_clean_close_keeps_the_last_fragment(tmp_path):
    """The sample-1 case: the camera's finish was cut while writing the TMF mdat after mfra. The firmware's
    trim drops the last real fragment along with the torn box; this repair keeps every frame."""
    p, exp = _mono(tmp_path / "cam")
    d = tmp_path / "cam"
    chunks = TW.encode((d / "grp1_aabbccdd_1.imu").read_bytes(), (d / "grp1_aabbccdd_1.vts").read_bytes())
    S.torn_tmf(p, chunks, 700)
    rep = R.repair_mp4(p)
    assert rep.ok and rep.case == "cut_short" and rep.dropped_samples == 0
    v = M.read_movie(p).track("vide")
    _table_eq(v, exp["v_off"], exp["v_sizes"], exp["v_dur"], exp["v_sync"])
    # the camera's own TMF bytes that made it to the card are the ones the repair writes
    data = p.read_bytes()
    body = b"".join(c.data for c in chunks)
    torn_at = data.index(struct.pack(">I4s", len(body) + 8, b"mdat"))
    assert data[torn_at + 8:torn_at + 8 + 700] == body[:700]
    assert read_tmf(p).vts_bytes() == (d / "grp1_aabbccdd_1.vts").read_bytes()


def test_unwritten_data_at_the_end_is_left_out(tmp_path):
    """Data the card never got (zeros, or an old file's bytes) after the last sync: the video's NAL chains
    stop being whole there; everything from the first broken frame of the last 15 s is left out."""
    p, exp = _mono(tmp_path / "cam", n=300, clean_close=False)
    k = exp["groups"][-2][0] + 5                               # a frame in the second-to-last fragment
    with open(p, "r+b") as f:
        f.seek(int(exp["v_off"][k]))
        f.write(bytes(int(exp["v_sizes"][k])))
    rep = R.repair_mp4(p)
    assert rep.ok
    v = M.read_movie(p).track("vide")
    assert v.n == k
    a = M.read_movie(p).track("soun")
    assert np.all(a.offsets + a.sizes <= exp["v_off"][k])
    assert R.classify(p) == "ok"                               # and stays so (idempotent)


def test_fragment_start_times_keep_the_timeline(tmp_path):
    p, exp = _mono(tmp_path / "cam", tfdt_gap=(3, 2048))
    rep = R.repair_mp4(p)
    assert rep.timeline_fixes == 1
    v = M.read_movie(p).track("vide")
    assert np.array_equal(v.durations, exp["v_dur"])            # the frame before fragment 3 lasts 2048 ticks more
    assert int(v.dts[exp["groups"][3][0]]) == int(np.sum(exp["v_dur"][:exp["groups"][3][0]]))


# ----------------------------------------------------------------- interrupted finishes
def test_an_interrupted_finish_is_completed_without_a_second_index(tmp_path):
    d = tmp_path / "cam"
    p, exp = _mono(d)
    chunks = TW.encode((d / "grp1_aabbccdd_1.imu").read_bytes(), (d / "grp1_aabbccdd_1.vts").read_bytes())
    tmfm = TW.build_meta_json(TW.MetaStrings(device_id="aabbccdd" + "0" * 24, fw_version="0.5.16",
                                             boot_id="cd" * 16, boot_id_source="live"),
                              (d / "grp1_aabbccdd_1.imu").read_bytes(), (d / "grp1_aabbccdd_1.vts").read_bytes())
    for rename in ("none", 3):
        q = tmp_path / f"r{rename}.mp4"
        shutil.copyfile(p, q)
        S.camera_finish(q, exp, tmf_chunks=chunks, tmfm=tmfm, tmfc=b"x" * 10, rename=rename)
        size = q.stat().st_size
        rep = R.repair_mp4(q)
        assert rep.ok and rep.case == "interrupted" and q.stat().st_size == size          # renames only
        assert rep.tmf == "kept" and rep.calibration == "kept"
        assert R.classify(q) == "ok"
        kinds = _box_walk_ends_at_eof(q)
        assert kinds.count(b"moov") == 1 and b"moof" not in kinds and b"mfra" not in kinds
        m = M.read_movie(q)
        _table_eq(m.track("vide"), exp["v_off"], exp["v_sizes"], exp["v_dur"], exp["v_sync"])
        assert read_tmf(q).meta["fw_version"] == "0.5.16" and read_tmf(q).meta["boot_id_source"] == "live"


def test_a_doubled_index_is_rebuilt_once(tmp_path):
    """The old firmware re-ran its flatten on an interrupted file and indexed every sample twice; never trust
    an appended index the fragments do not agree with."""
    d = tmp_path / "cam"
    p, exp = _mono(d)
    S.camera_finish(p, exp, tmfm=b'{"tmf_schema":2,"source":"sd","fw_version":"0.5.6"}', rename="all", double=True)
    assert M.read_movie(p).track("vide").n == 400                    # what a player sees: every frame twice
    rep = R.repair_mp4(p)
    assert rep.ok and rep.case == "interrupted"
    m = M.read_movie(p)
    _table_eq(m.track("vide"), exp["v_off"], exp["v_sizes"], exp["v_dur"], exp["v_sync"])
    assert read_tmf(p).meta["fw_version"] == "0.5.6"                 # the camera's metadata is kept
    assert rep.tmf == "built"                                        # (it had no TMF track: built from the sidecars)
    kinds = _box_walk_ends_at_eof(p)
    assert kinds.count(b"moov") == 1
    assert R.classify(p) == "ok"


# ----------------------------------------------------------------- crash safety
@pytest.mark.parametrize("stop", [1, 2, 3])
@pytest.mark.parametrize("kind", ["fragmented", "cut_short"])
def test_a_stop_between_steps_leaves_a_file_a_second_run_finishes(tmp_path, stop, kind):
    d = tmp_path / "cam"
    p, exp = _mono(d, clean_close=kind == "fragmented")
    if kind == "cut_short":
        os.truncate(p, exp["layout"]["moofs"][-1] + 5000)
    ref = tmp_path / "ref.mp4"
    shutil.copyfile(p, ref)
    clean = tmp_path / "clean.mp4"
    shutil.copyfile(p, clean)
    shutil.copyfile(d / "grp1_aabbccdd_1.vts", tmp_path / "clean.vts")
    shutil.copyfile(d / "grp1_aabbccdd_1.imu", tmp_path / "clean.imu")
    R.repair_mp4(clean, sidecars={"vts": d / "grp1_aabbccdd_1.vts", "imu": d / "grp1_aabbccdd_1.imu"})
    with pytest.raises(R._Stop):
        R.repair_mp4(p, _stop_after=stop)
    # what a power cut here leaves: every sample where it was, a file that is still a recording
    n_keep = int((exp["v_off"] + exp["v_sizes"] <= ref.stat().st_size).sum())
    _samples_unchanged(p, ref, exp, n_keep)
    assert R.classify(p) in R.REPAIRABLE
    tb = R.sample_tables(p)
    assert tb.track(b"vide").n == n_keep
    rep = R.repair_mp4(p)
    assert rep.ok and R.classify(p) == "ok"
    a, b = M.read_movie(p), M.read_movie(clean)
    for h in ("vide", "soun"):
        assert np.array_equal(a.track(h).offsets, b.track(h).offsets)
        assert np.array_equal(a.track(h).sizes, b.track(h).sizes)
        assert np.array_equal(a.track(h).durations, b.track(h).durations)
    if stop >= 2:                                    # the appended index was durable: not appended again
        assert p.stat().st_size == clean.stat().st_size


# ----------------------------------------------------------------- big files
def test_offsets_past_4_gib_use_64_bit_tables(tmp_path):
    p = tmp_path / "big.mp4"
    exp = S.write_fragmented_mp4(p, 160, sparse_gap=(1 << 32) + 12345, sparse_after=2)
    st = p.stat()
    if st.st_blocks * 512 > 1 << 30:
        pytest.skip("this file system does not keep sparse files sparse")
    assert int(exp["v_off"].max()) > 1 << 32
    rep = R.repair_mp4(p, sidecars={})
    assert rep.ok, rep.reason
    m = M.read_movie(p)
    _table_eq(m.track("vide"), exp["v_off"], exp["v_sizes"], exp["v_dur"], exp["v_sync"])
    _table_eq(m.track("soun"), exp["a_off"], exp["a_sizes"])
    data_tail = open(p, "rb")
    data_tail.seek(st.st_size)
    assert b"co64" in data_tail.read()
    data_tail.close()
    assert R.classify(p) == "ok"
    p.unlink()


# ----------------------------------------------------------------- what cannot be repaired
def test_files_without_frames_are_reported_and_left_unchanged(tmp_path):
    p, exp = _mono(tmp_path / "cam")
    with open(p, "rb") as f:
        head = f.read(exp["layout"]["first_mdat"])
    for name, data, case in (("stub.mp4", head, "header_only"),
                             ("ftyp.mp4", M.box(b"ftyp", b"isom", bytes(4)) + b"\x00\x00", "no_index"),
                             ("empty.mp4", b"", "no_index")):
        q = tmp_path / name
        q.write_bytes(data)
        rep = R.repair_mp4(q)
        assert not rep.ok and not rep.repaired and rep.case == case
        assert "the camera stopped before it saved any of this video" in rep.reason
        assert q.read_bytes() == data


def test_an_index_pointing_outside_the_file_is_refused(tmp_path):
    p, exp = _mono(tmp_path / "cam")
    data = bytearray(p.read_bytes())
    # move one fragment's base offset past the end: its samples would lie outside the file
    o = exp["layout"]["moofs"][1]
    i = data.index(b"tfhd", o) + 8
    struct.pack_into(">Q", data, i, len(data) + 10_000)
    p.write_bytes(bytes(data))
    rep = R.repair_mp4(p)
    assert rep.ok                                     # those samples are left out, the rest is kept
    v = M.read_movie(p).track("vide")
    a, b = exp["groups"][2]
    assert v.n == 200 - (b - a)


# ----------------------------------------------------------------- sidecars
def test_sidecars_keep_whole_records_only(tmp_path):
    n = 50
    sof = 10 * NS + np.arange(n) * 33_333_333
    vts = S.vts_bytes(sof, 5, -5, 0, 1, frame_offsets=np.full(n, -5))
    imu = S.imu_bytes(10 * NS, 12 * NS)
    tel = bytearray(S.tel_bytes(10 * NS, 14 * NS))
    struct.pack_into("<I", tel, 16, 0)                                # a cut: record_count never written
    (tmp_path / "a.vts").write_bytes(vts + bytes(44) + vts[-20:])     # a zero record + a partial one
    (tmp_path / "a.imu").write_bytes(imu + imu[-80:-40])              # a partial record
    (tmp_path / "a.tel").write_bytes(bytes(tel) + bytes(24))          # a zero record
    out = {d["kind"]: d for d in R.repair_sidecars([tmp_path / "a.vts", tmp_path / "a.imu", tmp_path / "a.tel"])}
    assert (tmp_path / "a.vts").read_bytes() == vts
    assert (tmp_path / "a.imu").read_bytes() == imu
    t = (tmp_path / "a.tel").read_bytes()
    assert t[32:] == tel[32:] and struct.unpack_from("<Q", t, 16)[0] == 4          # record_count: u64 LE
    assert out["vts"]["dropped_records"] == 1 and out["vts"]["partial_bytes"] == 20
    assert out["vts"]["skew_unknown"] is True                         # SKEW_VALID was never stamped
    assert out["tel"]["record_count_fixed"] == 0
    assert read_vts(str(tmp_path / "a.vts")).num_frames == n          # the strict v5 reader accepts it again
    again = R.repair_sidecars([tmp_path / "a.vts", tmp_path / "a.imu", tmp_path / "a.tel"])
    assert not any(d["changed"] for d in again)


def test_sidecar_tail_rules(tmp_path):
    n = 20
    sof = 10 * NS + np.arange(n) * 33_333_333
    sof2 = sof.copy()
    sof2[-1] = sof[-2] - 5                     # out of order at the end
    sof3 = sof.copy()
    sof3[-1] = sof[-2] + 3600 * NS             # an hour later: not a real frame
    for s in (sof2, sof3):
        (tmp_path / "x.vts").write_bytes(S.vts_bytes(s, 4))
        R.repair_sidecars([tmp_path / "x.vts"])
        assert read_vts(str(tmp_path / "x.vts")).num_frames == n - 1
    stale = sof.copy()
    stale[:3] = stale[3]                       # stale first entries (as the cameras write): kept
    (tmp_path / "x.vts").write_bytes(S.vts_bytes(stale, 4))
    R.repair_sidecars([tmp_path / "x.vts"])
    assert read_vts(str(tmp_path / "x.vts")).num_frames == n


# ----------------------------------------------------------------- a whole power-cut kit
def test_a_power_cut_kit_is_repaired_and_cut_like_a_finished_one(tmp_path):
    src = tmp_path / "kit"
    kit = S.make_power_cut_kit(src)
    head = src / "Stereo-Head"
    marker = head / "grp123456_cae8dabe_take0001.inprogress"
    assert marker.exists()
    before = {p.name: R.classify(p) for p in src.rglob("*.mp4")}
    assert before["grp123456_cae8dabe_take0001_L.mp4"] == "cut_short"
    assert before["grp123456_cae8dabe_take0001_R.mp4"] == "fragmented"
    assert before["grp123456_23890f5f_1.mp4"] == "cut_short" and before["grp123456_990dd5dd_1.mp4"] == "fragmented"
    reps = R.repair_take(src)
    assert len(reps) == 4 and all(r.ok and r.repaired for r in reps)
    assert not marker.exists()
    for p in src.rglob("*.mp4"):
        assert R.classify(p) == "ok"
        m = M.read_movie(p)
        vts = read_vts(str(p.with_suffix(".vts")))
        exp = kit["expected"][p.name]
        v = m.track("vide")
        keep = exp["v_off"] + exp["v_sizes"] <= v.offsets[-1] + v.sizes[-1]
        _table_eq(v, exp["v_off"][keep], exp["v_sizes"][keep], exp["v_dur"][keep], exp["v_sync"][keep])
        assert v.n <= vts.num_frames
        t = read_tmf(p)
        assert t.vts_bytes() == p.with_suffix(".vts").read_bytes()
        if p.parent == head:
            assert t.meta["boot_id"] == kit["boot_id"] and t.meta["boot_id_source"] == "marker"
            assert t.meta["eye"] in ("L", "R") and t.meta["pair_file"].endswith(("_L.mp4", "_R.mp4"))
            assert t.calib_blob                                   # the card's rig calibration, embedded
        else:
            assert "boot_id" not in t.meta                        # mono cameras write no marker
    # the .imu's partial last record is gone; the repaired kit cuts like a finished one
    for imu in src.rglob("*.imu"):
        assert (imu.stat().st_size - 64) % 80 == 0
    from tests.test_cut import check_cut_kit
    g = read_vts(str(head / "grp123456_cae8dabe_take0001_L.vts")).global_sof_ns().astype(np.int64)
    t0, t1 = int(g[60]), int(g[200])
    report = C.cut_recording(src, t0, t1, tmp_path / "out")
    check_cut_kit(src, tmp_path / "out", t0, t1, report)


def test_cli_repairs_a_folder(tmp_path):
    src = tmp_path / "kit"
    S.make_power_cut_kit(src)
    script = Path(__file__).resolve().parent.parent / "scripts" / "repair_recordings.py"
    r = subprocess.run([sys.executable, str(script), str(src), "--recursive", "--dry-run"], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    assert "WOULD-FIX" in r.stdout and all(R.classify(p) != "ok" for p in src.rglob("*.mp4"))
    r = subprocess.run([sys.executable, str(script), str(src), "-r", "--backup", "--json"], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    rows = json.loads(r.stdout)
    assert len(rows) == 4 and all(x["ok"] and x["repaired"] for x in rows)
    assert all(R.classify(p) == "ok" for p in src.rglob("*.mp4"))
    baks = list(src.rglob("*.mp4.bak"))
    assert len(baks) == 4 and all(R.classify(b) != "ok" for b in baks)
    r = subprocess.run([sys.executable, str(script), str(src), "-r"], capture_output=True, text=True)
    assert r.returncode == 0 and "4 already standard" in r.stdout


# ----------------------------------------------------------------- the real power-cut file
@pytest.fixture(scope="module")
def real_copy(tmp_path_factory):
    if not ORIG.is_file():
        pytest.skip("sample recordings not available")
    d = tmp_path_factory.mktemp("real")
    name = "grp280625_23890f5f_1"
    shutil.copyfile(ORIG, d / f"{name}.mp4")
    for suf in (".vts", ".imu", ".json"):
        shutil.copyfile(ORIG.with_name(name + suf), d / f"{name}{suf}")
    before = R.scan(d / f"{name}.mp4")
    case = R.classify(d / f"{name}.mp4")
    rep = R.repair_mp4(d / f"{name}.mp4")
    yield d, name, before, case, rep
    shutil.rmtree(d, ignore_errors=True)


def test_real_power_cut_file_is_repaired(real_copy):
    d, name, before, case, rep = real_copy
    assert case == "cut_short" and before.tail_kind == "past_eof" and before.tail.kind == b"mdat"
    assert len(before.fragments) == 143 and before.role("mfra")
    assert rep.ok and rep.repaired and rep.fragments == 143 and rep.dropped_samples == 0
    p = d / f"{name}.mp4"
    m = M.read_movie(p)
    v = m.track("vide")
    vts = read_vts(str(d / f"{name}.vts"))
    assert v.n == vts.num_frames == rep.video_frames == 4291
    # every sample of every fragment: the same as the ffmpeg re-mux of the same file (the recording's .mp4)
    remux = M.read_movie(ORIG.with_name(name + ".mp4"))
    for h in ("vide", "soun"):
        assert np.array_equal(m.track(h).sizes, remux.track(h).sizes)
    assert np.array_equal(v.durations, remux.track("vide").durations)
    # the camera's own TMF bytes (cut at 607 324 bytes) are a prefix of the repair's
    with open(ORIG, "rb") as f:
        f.seek(before.tail.offset)
        cam = f.read()
    with open(p, "rb") as f:
        f.seek(before.size)
        ours = f.read(len(cam))
    assert ours == cam
    t = read_tmf(p)
    assert t.vts_bytes() == (d / f"{name}.vts").read_bytes() and t.meta["drops"]["recorded"] == 4291
    assert R.classify(p) == "ok" and not R.repair_mp4(p).repaired


def test_real_repaired_file_decodes_first_and_last_frame(real_copy):
    av = pytest.importorskip("av")
    d, name, *_ = real_copy
    p = d / f"{name}.mp4"
    with av.open(str(p)) as c:
        s = c.streams.video[0]
        assert s.frames == 4291
        frames = [f for f in c.decode(s)]
    assert len(frames) == 4291 and frames[0].key_frame
    with av.open(str(ORIG.with_name(name + ".mp4"))) as c:
        ref = [f for f in c.decode(c.streams.video[0])]
    for i in (0, -1):
        assert np.array_equal(frames[i].to_ndarray(format="gray"), ref[i].to_ndarray(format="gray"))


def test_real_repaired_file_cuts(real_copy, tmp_path):
    d, name, *_ = real_copy
    g = read_vts(str(d / f"{name}.vts")).global_sof_ns().astype(np.int64)
    rep = C.cut_camera([d / f"{name}{s}" for s in (".mp4", ".vts", ".imu", ".json")], int(g[100]), int(g[1000]),
                       tmp_path / "out")
    assert rep["frames"] > 800
    assert M.read_movie(tmp_path / "out" / f"{name}.mp4").track("vide").n == rep["frames"]


# ----------------------------------------------------------------- SD-card encryption (firmware 0.5.16)
def _md5s(folder: Path) -> dict:
    import hashlib  # noqa: PLC0415

    return {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}


def test_an_encrypted_power_cut_kit_is_repaired_without_touching_what_is_encrypted(tmp_path):
    """docs/sd_encryption.md: video slices / SEI, audio frames and every sidecar byte are ciphertext; the MP4
    structure, parameter sets and a clear key SEI before each keyframe are not. The structure is repaired (the
    decryptor needs the sample offsets as they are); no metadata track is built and no sidecar is touched."""
    src = tmp_path / "kit"
    kit = S.make_power_cut_kit(src, encrypted=True)
    side = {p.name: p.read_bytes() for p in src.rglob("*") if p.suffix in (".vts", ".imu", ".tel")}
    assert all(not d.startswith((b"TRIVTS01", b"TRIMU001", b"TRTEL01")) for d in side.values())
    reps = R.repair_take(src)
    assert len(reps) == 4 and all(r.ok and r.repaired and r.encrypted and r.encryption == "tkey" for r in reps)
    assert {p.name: p.read_bytes() for p in src.rglob("*") if p.suffix in (".vts", ".imu", ".tel")} == side
    assert not (src / "Stereo-Head" / "grp123456_cae8dabe_take0001.inprogress").exists()
    for p in src.rglob("*.mp4"):
        assert R.classify(p) == "ok"
        m = M.read_movie(p)
        assert m.tmf_track() is None                                   # no fold of ciphertext
        exp = kit["expected"][p.name]
        v = m.track("vide")
        keep = exp["v_off"] + exp["v_sizes"] <= v.offsets[-1] + v.sizes[-1]
        _table_eq(v, exp["v_off"][keep], exp["v_sizes"][keep], exp["v_dur"][keep], exp["v_sync"][keep])
        with open(p, "rb") as f:                                       # the key SEI is where the decryptor finds it
            f.seek(int(v.offsets[0]))
            assert S.KEY_SEI_UUID in f.read(int(v.sizes[0]))
        meta = json.loads(R.udta_box(p, b"tmfm"))
        assert meta["repair"]["encrypted"] is True and meta["generator"] == "trinet-tools-repair"
        assert not {"imu_version", "vts_version", "sync", "drops", "thermal"} & set(meta)   # no sidecar summaries
        rep = R.repair_mp4(p)
        assert rep.case == "ok" and rep.encrypted and not rep.repaired


def test_encryption_is_seen_by_its_key_file_its_key_sei_or_its_sidecars(tmp_path):
    p, _exp = _mono(tmp_path / "a", encrypted=True)
    (tmp_path / "a" / "grp1_aabbccdd_1.tkey").write_bytes(S.tkey_bytes())
    assert R.encryption(p) == "tkey"
    (tmp_path / "a" / "grp1_aabbccdd_1.tkey").unlink()
    assert R.encryption(p) == "key_sei"                              # no key file: the video itself says so
    q, _exp = _mono(tmp_path / "b")
    assert R.encryption(q) is None
    S.encrypt_sidecar(tmp_path / "b" / "grp1_aabbccdd_1.vts")
    assert R.encryption(q) == "sidecars"                             # a sidecar without its magic
    # a camera-finished encrypted file: finished, untouched, said to be encrypted
    p2, exp2 = _mono(tmp_path / "c", encrypted=True)
    S.camera_finish(p2, exp2, tmfm=b'{"tmf_schema":2,"source":"sd"}', rename="all")
    before = p2.read_bytes()
    rep = R.repair_mp4(p2)
    assert rep.case == "ok" and rep.encrypted and rep.encryption == "key_sei" and p2.read_bytes() == before


def test_the_sidecars_of_an_encrypted_take_are_never_touched(tmp_path):
    n = 30
    vts = S.vts_bytes(10 * NS + np.arange(n) * 33_333_333, 5)
    (tmp_path / "t_L.vts").write_bytes(vts + bytes(20))               # even one that reads as a cut-off sidecar
    (tmp_path / "t.tkey").write_bytes(S.tkey_bytes())
    [info] = R.repair_sidecars([tmp_path / "t_L.vts"])
    assert info["encrypted"] and not info["changed"] and (tmp_path / "t_L.vts").read_bytes() == vts + bytes(20)
