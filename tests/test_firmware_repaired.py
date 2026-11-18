# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""Files the camera repaired itself are finished recordings: ``classify`` says ``ok`` and ``repair_mp4``
leaves every byte as it is.

The camera's boot sweep (``mp4_flatten_recover``, firmware 0.5.14 and 0.5.16) truncates a cut-off tail,
renames the stub moov / moofs / mfra ``free`` and appends a flat moov whose udta holds ``tmfm`` (and
``tmfc``) but no ``tmfd`` track. ``tests/firmware.py`` builds the camera's own code (``git show`` from a
firmware checkout, ``cc``) and runs it on every power-cut state; without them the vendored outputs in
``tests/fixtures/firmware_recovered/<version>/<case>/`` (tiny takes, made by ``firmware.make_fixtures``)
are checked. Sample 1's real power-cut file is recovered by both versions when the samples are here.
"""

import hashlib
import os
import shutil
from pathlib import Path

import pytest

from tests import firmware as F
from trinet_tools import mp4 as M
from trinet_tools import repair as R
from trinet_tools.reader import read_vts
from trinet_tools.tmf import read_tmf_meta

SAMPLES = Path(os.environ.get("TRINET_SAMPLES", Path.home() / "PanoculonLabs" / "Data" / "wrist_kit"))
ORIG = SAMPLES / "sample1" / "Mono-Left" / "grp280625_23890f5f_1.mp4.orig"
FIXTURE_DIRS = sorted(d for d in F.FIXTURES.glob("*/*") if d.is_dir())


def _md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def check_camera_repaired(p: Path) -> M.Movie:
    """Every rule for a file the camera's boot sweep finished (returns its movie)."""
    sc = R.scan(p)
    assert sc.stub is not None and sc.stub.kind == b"free"              # the stub index renamed
    assert not sc.live_fragments and not sc.role("mfra") and sc.final is not None
    assert R.classify(p) == "ok"
    before = _md5(p)
    rep = R.repair_mp4(p)
    assert rep.case == "ok" and rep.ok and not rep.repaired and not rep.actions
    assert _md5(p) == before                                            # not one byte changed
    m = M.read_movie(p)
    assert m.tmf_track() is None and read_tmf_meta(p)                   # udta only (tmfm), never a tmfd track
    assert m.track("vide").n <= read_vts(str(p.with_suffix(".vts"))).num_frames
    return m


# ----------------------------------------------------------------- vendored (always)
def test_the_vendored_camera_repairs_cover_both_versions_and_cases():
    got = {(d.parent.name, d.name) for d in FIXTURE_DIRS}
    assert got == {(v, c) for v in ("0.5.14", "0.5.16") for c in F.FIXTURE_CASES}


@pytest.mark.parametrize("d", FIXTURE_DIRS, ids=lambda d: f"{d.parent.name}-{d.name}")
def test_a_vendored_camera_repair_is_left_as_it_is(d, tmp_path):
    shutil.copytree(d, tmp_path / "take")
    m = check_camera_repaired(tmp_path / "take" / f"{F.NAME}.mp4")
    if d.name == "torn_tmf":                     # 0.5.14 drops the last fragment with the torn metadata; 0.5.16 not
        assert m.track("vide").n == (45 if d.parent.name == "0.5.14" else 60)


# ----------------------------------------------------------------- the camera's own code
@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    t = {v: F.build(v, tmp_path_factory.mktemp("fw")) for v in F.REFS}
    if not any(t.values()):
        pytest.skip("the firmware checkout or cc is not available")
    return t


@pytest.mark.parametrize("version", sorted(F.REFS))
@pytest.mark.parametrize("case", F.CASES)
def test_the_cameras_own_repair_is_left_as_it_is(tools, version, case, tmp_path):
    tool = tools.get(version)
    if tool is None:
        pytest.skip(f"firmware {version} can't be built here")
    p, _exp = F.make_case(case, tmp_path / "cam")
    shutil.copytree(p.parent, tmp_path / "ours")
    assert R.repair_mp4(tmp_path / "ours" / p.name).ok
    ours = M.read_movie(tmp_path / "ours" / p.name).track("vide").n
    r = F.recover(tool, p)
    assert r.returncode == 0, r.stderr[-1000:]
    if version == "0.5.14" and case == "partial_header":
        # 0.5.14 left the cut-off header in front of the index it appended: no reader can walk the file
        # (fixed in 0.5.16). It is repaired here, every frame kept.
        assert R.classify(p) == "cut_short"
        assert R.repair_mp4(p).ok and R.classify(p) == "ok"
        assert M.read_movie(p).track("vide").n == ours
        return
    m = check_camera_repaired(p)
    n = m.track("vide").n
    if version == "0.5.14" and case == "torn_tmf":
        assert n < ours                          # the 0.5.14 flaw: the last real fragment went with the torn box
    else:
        assert n == ours


def test_the_cameras_own_repair_of_sample_1(tools, tmp_path):
    if not ORIG.is_file():
        pytest.skip("sample recordings not available")
    for version, tool in tools.items():
        if tool is None:
            continue
        d = tmp_path / version
        d.mkdir()
        name = "grp280625_23890f5f_1"
        shutil.copyfile(ORIG, d / f"{name}.mp4")
        for suf in (".vts", ".imu", ".json"):
            shutil.copyfile(ORIG.with_name(name + suf), d / f"{name}{suf}")
        assert F.recover(tool, d / f"{name}.mp4").returncode == 0
        m = check_camera_repaired(d / f"{name}.mp4")
        assert m.track("vide").n == (4290 if version == "0.5.14" else 4291)
        (d / f"{name}.mp4").unlink()


@pytest.mark.skipif(not os.environ.get("TRINET_REGEN_FW_FIXTURES"), reason="set TRINET_REGEN_FW_FIXTURES=1")
def test_regenerate_the_vendored_fixtures(tmp_path):
    F.make_fixtures(work=tmp_path)
