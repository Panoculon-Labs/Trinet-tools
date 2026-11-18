# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""The camera's own boot-time repair (``mp4_flatten_recover``), built on this computer, for tests.

The Trinet firmware's ``project/app/trinet_imu_recorder/mp4_flatten.c`` has a host harness
(``-DMP4_FLATTEN_MAIN``: ``mp4flat --recover FILE`` is what the camera's boot sweep runs). The sources
are read with ``git show <ref>:<path>`` from a firmware checkout (``$TRINET_FIRMWARE``, default
``~/PanoculonLabs/Trinet``; nothing is checked out) and compiled with ``cc`` into a temporary folder.
Versions: ``$TRINET_FW_REFS`` (``0.5.14=eb3dd19,0.5.16=rel/0.5.16-rs`` by default). Without the
checkout, the ref or ``cc``, ``build`` returns None (the tests then use the vendored fixtures in
``tests/fixtures/firmware_recovered``, made by ``make_fixtures``).

Power-cut states (``make_case``) of a mono camera's take (fragmented MP4 + .vts + .imu + .json):
``fragmented`` (clean muxer close), ``cut_mid_mdat`` / ``cut_mid_moof`` (cut inside the last fragment),
``partial_header`` (5 bytes of the box after it), ``torn_tmf`` (the finish cut while writing its
metadata after ``mfra``: sample 1's case), ``interrupted`` (index appended, nothing renamed) and
``interrupted_partial`` (stub and two moofs renamed).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from tests import synth_mp4 as S
from trinet_tools import tmf_write as TW

FIRMWARE = Path(os.environ.get("TRINET_FIRMWARE", Path.home() / "PanoculonLabs" / "Trinet"))
REFS = dict(kv.split("=", 1) for kv in os.environ.get("TRINET_FW_REFS", "0.5.14=eb3dd19,0.5.16=rel/0.5.16-rs")
            .split(",") if "=" in kv)
SRC_DIR = "project/app/trinet_imu_recorder"
CASES = ("fragmented", "cut_mid_mdat", "cut_mid_moof", "partial_header", "torn_tmf", "interrupted",
         "interrupted_partial")
FIXTURE_CASES = ("cut_mid_mdat", "torn_tmf", "interrupted")
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "firmware_recovered"
NAME = "grp1_aabbccdd_1"
NS = S.NS


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(FIRMWARE), *args], capture_output=True)


def build(version: str, out: Path) -> Path | None:
    """``mp4flat`` of a firmware version, or None when it can't be built here."""
    ref = REFS.get(version)
    if not ref or not shutil.which("cc") or not (FIRMWARE / ".git").exists() or \
            _git("cat-file", "-e", f"{ref}^{{commit}}").returncode:
        return None
    d = Path(out) / version
    d.mkdir(parents=True, exist_ok=True)
    names = _git("ls-tree", "--name-only", ref, f"{SRC_DIR}/").stdout.decode().split()
    for f in [n for n in names if n.endswith(".h")] + [f"{SRC_DIR}/{c}" for c in ("mp4_flatten.c", "tmf_write.c",
                                                                                  "trinet_calib_blob.c")]:
        r = _git("show", f"{ref}:{f}")
        if r.returncode:
            return None
        (d / Path(f).name).write_bytes(r.stdout)
    (d / "flipstub.c").write_text("int trinet_image_flip_load(void) { return 0; }\n")  # (the camera's flip setting)
    r = subprocess.run(["cc", "-O1", "-DMP4_FLATTEN_MAIN", "-I.", "mp4_flatten.c", "tmf_write.c", "trinet_calib_blob.c",
                        "flipstub.c", "-o", "mp4flat", "-lm"], cwd=d, capture_output=True)
    return d / "mp4flat" if r.returncode == 0 else None


def recover(tool: Path, mp4: Path) -> subprocess.CompletedProcess:
    """The camera's boot sweep on one file: ``mp4flat --recover`` (sidecars found beside it)."""
    return subprocess.run([str(tool), "--recover", Path(mp4).name], cwd=Path(mp4).parent, capture_output=True,
                          text=True, timeout=600)


def make_case(case: str, folder: Path, *, tiny: bool = False, n: int = 200, seed: int = 0) -> tuple[Path, dict]:
    """A mono take in one power-cut state (module docstring). ``tiny``: fixture-sized samples."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{NAME}.mp4"
    kw = dict(v_size=(40, 90), key_size=300, a_size=(12, 24)) if tiny else {}
    n = 60 if tiny else n
    gop = 15 if tiny else 30
    exp = S.write_fragmented_mp4(p, n, gop=gop, seed=seed, clean_close=case not in ("cut_mid_mdat", "cut_mid_moof"),
                                 **kw)
    t0 = 100 * NS
    sof = t0 + np.arange(n) * 33_333_333
    vts = S.vts_bytes(sof, 5, -261_000_000, 0, 1, frame_offsets=np.full(n, -261_000_000))
    imu = S.imu_bytes(t0 - NS // 2, int(sof[-1]) + NS // 2, rate=25 if tiny else 400,
                      device_id=bytes.fromhex("aabbccdd") + bytes(12))
    (folder / f"{NAME}.vts").write_bytes(vts)
    (folder / f"{NAME}.imu").write_bytes(imu)
    lay = exp["layout"]
    last = lay["moofs"][-1]
    if case == "cut_mid_mdat":
        os.truncate(p, last + _size(p, last) + 8 + (40 if tiny else 3000))
    elif case == "cut_mid_moof":
        os.truncate(p, last + 60)
    elif case == "partial_header":
        os.truncate(p, lay["mfra"] + 5)
    elif case == "torn_tmf":
        S.torn_tmf(p, TW.encode(imu, vts), 200 if tiny else 700)
    elif case in ("interrupted", "interrupted_partial"):
        S.camera_finish(p, exp, tmfm=TW.build_meta_json(TW.MetaStrings(fw_version="test"), imu, vts),
                        rename="none" if case == "interrupted" else 2)
    return p, exp


def _size(p: Path, off: int) -> int:
    with open(p, "rb") as f:
        f.seek(off)
        return int.from_bytes(f.read(4), "big")


def make_fixtures(dest: Path = FIXTURES, work: Path | None = None) -> list[Path]:
    """Re-make ``tests/fixtures/firmware_recovered/<version>/<case>/``: the tiny take of each fixture case,
    repaired by each firmware version's boot sweep (needs the firmware checkout and ``cc``)."""
    import tempfile

    work = Path(work or tempfile.mkdtemp())
    out = []
    for version in REFS:
        tool = build(version, work / "tools")
        if tool is None:
            raise RuntimeError(f"firmware {version} can't be built here")
        for case in FIXTURE_CASES:
            d = Path(dest) / version / case
            shutil.rmtree(d, ignore_errors=True)
            p, _exp = make_case(case, d, tiny=True)
            r = recover(tool, p)
            if r.returncode:
                raise RuntimeError(f"{version} {case}: {r.stderr[-400:]}")
            out.append(p)
    return out
