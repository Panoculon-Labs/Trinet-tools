# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""set_recording_time.py / trinet_tools.retime: dating takes after the fact."""
import datetime as dt
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from trinet_tools import retime as rt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "set_recording_time.py"
FX = ROOT / "tests" / "fixtures" / "encrypted_take"
UTC = dt.timezone.utc
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


def _mp4(path, fragmented=False):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10",
           "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000", "-t", "1",
           "-c:v", "libx264", "-c:a", "aac", "-metadata", "creation_time=1980-01-01T00:00:00Z"]
    if fragmented:
        cmd += ["-movflags", "frag_keyframe+empty_moov"]
    subprocess.run(cmd + [str(path)], check=True)
    return path


def _frames(mp4):
    out = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(mp4), "-map", "0:v", "-fps_mode",
                          "passthrough", "-f", "framemd5", "-"], capture_output=True, text=True).stdout
    return [ln.split(",")[-1].strip() for ln in out.splitlines() if not ln.startswith("#")]


def _creation_tag(mp4):
    return subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time",
                           "-of", "csv=p=0", str(mp4)], capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------- time parsing --

def test_parse_time_forms():
    t = rt.parse_time("2026-11-30 14:05:00+05:30")
    assert t.astimezone(UTC) == dt.datetime(2026, 11, 30, 8, 35, tzinfo=UTC)
    assert rt.parse_time("2026-11-30T08:35", utc=True) == dt.datetime(2026, 11, 30, 8, 35, tzinfo=UTC)
    assert rt.parse_time("2026-11-30 08:35:07Z").second == 7
    assert rt.parse_time("2026-11-30 14:05", tz="+05:30").astimezone(UTC).hour == 8
    local = rt.parse_time("2026-11-30 14:05")
    assert local.tzinfo is not None                    # local zone attached, not naive
    with pytest.raises(ValueError):
        rt.parse_time("30/11/2026 14:05")


def test_mp4_epoch_round_trip():
    t = dt.datetime(2026, 11, 30, 8, 35, 0, tzinfo=UTC)
    assert rt.from_mp4_seconds(rt.to_mp4_seconds(t)) == t


# ---------------------------------------------------------------- MP4 headers --

@needs_ffmpeg
@pytest.mark.parametrize("fragmented", [False, True])
def test_headers_rewritten_in_place(tmp_path, fragmented):
    mp4 = _mp4(tmp_path / "take0001_L.mp4", fragmented)
    before = mp4.read_bytes()
    frames = _frames(mp4)
    fields = rt.find_time_fields(mp4)
    assert {f.box for f in fields} >= {"mvhd", "tkhd", "mdhd"}
    start = dt.datetime(2026, 11, 30, 8, 35, 0, tzinfo=UTC)
    n = rt.write_time_fields(mp4, rt.to_mp4_seconds(start))
    assert n == len(fields)
    after = mp4.read_bytes()
    assert len(after) == len(before)
    # only the time fields changed: every differing byte lies inside one of them
    spans = [(f.offset, f.offset + (16 if f.wide else 8)) for f in fields]
    diff = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    assert diff and all(any(s <= i < e for s, e in spans) for i in diff)
    assert all(f.creation == f.modification == rt.to_mp4_seconds(start) for f in rt.find_time_fields(mp4))
    assert _creation_tag(mp4).startswith("2026-11-30T08:35:00")
    assert _frames(mp4) == frames                    # picture untouched


# ---------------------------------------------------------------------- takes --

def _touch(d, *names):
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / n).write_bytes(b"x")


@needs_ffmpeg
def test_take_grouping(tmp_path):
    card = tmp_path / "Trinet"
    rec = card / "recording"
    _touch(rec, "take0003.imu", "take0003.tel", "take0003_L.vts", "take0003_R.vts", "take0004.imu")
    _mp4(rec / "take0003_L.mp4"); _mp4(rec / "take0003_R.mp4"); _mp4(rec / "take0004_L.mp4")
    _touch(card, "recording4_1.imu", "recording4_1.vts", "recording4_1.tkey", "recording4_1.json")
    _mp4(card / "recording4_1.mp4")
    _touch(card / "recording5_1", "part001.imu", "part001.vts", "part002.vts")
    _mp4(card / "recording5_1" / "part001.mp4"); _mp4(card / "recording5_1" / "part002.mp4")
    takes = {t.name: t for t in rt.find_takes([card])}
    assert set(takes) == {"take0003", "take0004", "recording4_1", "recording5_1"}
    assert len(takes["take0003"].files) == 6 and len(takes["take0003"].mp4s) == 2
    assert len(takes["recording4_1"].files) == 5
    assert len(takes["recording5_1"].files) == 5
    # a single file selects just its take
    assert [t.name for t in rt.find_takes([rec / "take0003_R.mp4"])] == ["take0003"]


@needs_ffmpeg
def test_cli_sets_one_take(tmp_path):
    d = tmp_path / "card"
    _touch(d, "recording1_1.imu", "recording1_1.vts")
    _mp4(d / "recording1_1.mp4")
    r = _cli(d, "--start", "2026-11-30 14:05:00+05:30")
    assert r.returncode == 0, r.stdout + r.stderr
    want = dt.datetime(2026, 11, 30, 8, 35, tzinfo=UTC).timestamp()
    for f in d.iterdir():
        assert abs(f.stat().st_mtime - want) < 1
    assert _creation_tag(d / "recording1_1.mp4").startswith("2026-11-30T08:35:00")


@needs_ffmpeg
def test_cli_dry_run_writes_nothing(tmp_path):
    d = tmp_path / "card"
    _mp4(d.mkdir() or d / "recording1_1.mp4")
    before = (d / "recording1_1.mp4").read_bytes(), (d / "recording1_1.mp4").stat().st_mtime
    r = _cli(d, "--start", "2026-11-30 14:05", "--utc", "--dry-run")
    assert r.returncode == 0 and "dry run" in r.stdout
    assert ((d / "recording1_1.mp4").read_bytes(), (d / "recording1_1.mp4").stat().st_mtime) == before


@needs_ffmpeg
def test_cli_several_takes_needs_a_choice_then_map(tmp_path):
    d = tmp_path / "card"
    d.mkdir()
    _mp4(d / "recording1_1.mp4"); _mp4(d / "recording2_1.mp4")
    r = _cli(d, "--start", "2026-11-30 14:05", "--utc")
    assert r.returncode != 0 and "--map" in (r.stdout + r.stderr)
    csvf = tmp_path / "times.csv"
    csvf.write_text("take,start\nrecording1_1,2026-11-30 09:10:00\nrecording2_1,2026-11-30 11:42:30\n")
    r = _cli(d, "--map", csvf, "--utc")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _creation_tag(d / "recording2_1.mp4").startswith("2026-11-30T11:42:30")


@needs_ffmpeg
def test_cli_keep_spacing(tmp_path):
    d = tmp_path / "card"
    d.mkdir()
    a, b = _mp4(d / "recording1_1.mp4"), _mp4(d / "recording2_1.mp4")
    # the camera's clock ran from the 2021 default: takes 10 minutes apart
    base = dt.datetime(2021, 1, 1, 12, 0, tzinfo=UTC)
    rt.write_time_fields(a, rt.to_mp4_seconds(base))
    rt.write_time_fields(b, rt.to_mp4_seconds(base + dt.timedelta(minutes=10)))
    r = _cli(d, "--start", "2026-11-30 09:00", "--utc", "--keep-spacing")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _creation_tag(a).startswith("2026-11-30T09:00:00")
    assert _creation_tag(b).startswith("2026-11-30T09:10:00")


# ---------------------------------------------------------------- encrypted --

@needs_ffmpeg
def test_encrypted_take_still_decrypts(tmp_path):
    pytest.importorskip("cryptography")
    card = tmp_path / "card"
    card.mkdir()
    for f in ("recording1_1.mp4", "recording1_1.tkey", "recording1_1.imu"):
        shutil.copy(FX / f, card / f)
    r = _cli(card, "--start", "2026-11-30 09:00", "--utc")
    assert r.returncode == 0, r.stdout + r.stderr
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "decrypt_recordings.py"), "decrypt",
                        "--key", FX / "test_key.pem", "--out", out, card], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (out / "recording1_1.imu").read_bytes() == (FX / "expected" / "recording1_1.imu").read_bytes()
    assert _frames(out / "recording1_1.mp4") == (FX / "expected" / "frames.md5").read_text().split()
