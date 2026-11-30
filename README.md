# Trinet-Tools

Open-source utilities for working with recordings from the **Trinet camera** —
a wearable, synchronized video + inertial-measurement camera designed for
**egocentric (first-person) data collection** in camera-IMU calibration,
visual-inertial SLAM, dead-reckoning research, and similar applications.

This repository gives you everything you need to:

- **Parse** the binary `.imu` and `.vts` sidecar files that accompany every
  Trinet recording.
- **Extract** sidecars from a UVC-captured MP4 (where the inertial data lives
  embedded in the H.264 SEI stream) so they look identical to an on-board SD
  recording.
- **Visualize** a single recording as a synchronized video + inertial-plot
  composite for sanity checking and demos.
- **Export** a recording to MCAP for Foxglove and ROS 2 tooling.
- **Timestamp** card recordings in UTC from the phone app's wireless status log.
- **Re-date** recordings made while the camera's clock was not set (dated 1980,
  1970 or 2021): give the real start time and the MP4s and file dates get it.
- **Combine** several cameras from the same take into one synced, side-by-side
  video — optionally with a per-camera orientation gizmo — so a multi-camera rig
  (e.g. a head plus two wrist cameras) plays back on a single shared timeline.

If you only need to play back the video, `video.mp4` is a standard MP4 — open
it in VLC. If you need the inertial data, read on.

## Install

```bash
git clone https://github.com/Panoculon-Labs/Trinet-tools.git
cd Trinet-tools
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`ffmpeg` and `ffprobe` must be on your `PATH` for the SEI extractor and the
visualizer (most package managers install them as one package).

To run the tests: `pip install -r requirements-dev.txt && python3 -m pytest -q`.

## Recording layouts you may encounter

Every recording is a set of files sharing one **base name**:

- `<base>.mp4` — H.264 video
- `<base>.imu` — inertial samples (accel/gyro/mag)
- `<base>.vts` — per-frame video timestamps (+ a cross-camera sync offset)
- `<base>.json` — a small, human-readable **recording-meta** sidecar: the session
  and group ids, this camera's role and device id, and its clock-sync offset.
  Full field reference in
  [docs/data_formats.md](docs/data_formats.md#json-recording-meta-sidecar).

The base name tells you how it was recorded:

- `grp<session>_<device>_<segment>` — a **synced multi-camera take** (a "wrist
  kit"); every camera in the take shares the same `<session>`, e.g.
  `grp72593_aa3d26ba_1`.
- `<name>_<segment>` — a **solo recording**, e.g. `recording4_1` (its
  `session`/`group` are `0`, `role` is `unpaired`).

…and it's stored as one of:

1. **A file set on the SD card** under `Trinet/` — `<base>.{mp4,imu,vts,json}`.
2. **A per-session subdirectory** of fixed-length "parts" (`part001.*`,
   `part002.*`, …) when chunked recording is enabled; each part is independently
   playable and decodes as a complete recording.
3. **A single UVC MP4** captured over USB, with the inertial data embedded as SEI
   NAL units inside the H.264 stream. Run the SEI extractor (below) to recover the
   `.imu`/`.vts`.

All shapes carry the same underlying data and the same monotonic nanosecond
timeline.

### Wrist-kit sessions (several cameras, one take)

A wrist kit films one moment with several cameras at once. Each camera writes to
its OWN SD card, and every recording of the take shares the same `grp<session>` —
only the device tag differs:

    LEFT/   grp72593_aa3d26ba_1.{mp4,imu,vts,json}   # role: master (clock reference)
    CENTRE/ grp72593_64ea7f5d_1.{mp4,imu,vts,json}   # role: slave
    RIGHT/  grp72593_e96d9ce4_1.{mp4,imu,vts,json}   # role: slave

The `LEFT`/`CENTRE`/`RIGHT` folders are just how you organise the cards — the
cameras are tied together by the shared `session`/`group` in their filenames and
`.json` sidecars, **not** by folder. One camera is the `master` (the clock
reference); the others are `slave`, each carrying the offset that maps its frames
onto the master's clock. That offset is what lets the toolkit lay all cameras on
one timeline — render it with
[the multi-camera viewer](#visualize-multiple-cameras-together-synced).

## Quickstart

### End-to-end notebook: embedded metadata + calibration from a single MP4

Every recording embeds its IMU, per-frame timing, thermal telemetry, metadata
JSON and the camera's calibration **inside the MP4 itself** (the TMF track).
The notebook
[`examples/tmf_metadata_and_calibration.ipynb`](examples/tmf_metadata_and_calibration.ipynb)
walks the whole path on a real stereo recording shipped in this repo
(`examples/data/take0002_L.mp4`): read the metadata, plot the IMU and frame
timing, decode the embedded calibration blob and undistort a frame with it.
Quick taste:

```python
from trinet_tools.tmf import read_tmf
from trinet_tools import calib_blob

rec = read_tmf("examples/data/take0002_L.mp4")
print(rec.meta["drops"])                 # camera's own frame-drop summary
calib = calib_blob.unpack(rec.calib_blob)  # intrinsics/extrinsics/IMU noise
```

### Get your camera's calibration (from an MP4, over USB or over NCM)

`get_calibration.py` writes the calibration stored on your camera as
`calibration.json`, which works with every command here that takes
`--calibration`. You can get it from a recording, or from the live camera:

```bash
# From any recording the camera made (either eye of a stereo take). Works on any OS.
python3 scripts/get_calibration.py --mp4 take0001_L.mp4

# From the camera over USB in webcam mode (no memory card). Linux only.
python3 scripts/get_calibration.py --uvc              # or: --uvc /dev/video2

# From the camera over USB networking in network (NCM / iPhone) mode. Trinet Mono only.
python3 scripts/get_calibration.py --ncm              # or: --ncm 172.32.18.70

# Options: -o PATH for the JSON, --bin PATH to also save the raw blob as stored
# on the camera. Exit codes: 0 written, 1 no calibration stored, 2 error.
```

In webcam mode the camera answers the read while another app is streaming
from it. In network mode the tool finds the camera by itself: the camera gives
the computer the address `172.32.<X>.71` and answers on `172.32.<X>.70`. Its
HTTP API is `GET http://172.32.<X>.70:8081/api/calibration`, which returns the
raw blob, or 404 when no calibration is stored. Trinet Mono cameras without the
per-unit calibration service have none stored; use the
[reference calibration](https://github.com/Panoculon-Labs/Trinet-BatchCalibrations)
for your hardware version. In Python, see `trinet_tools.device_calibration`
(`from_mp4`, `read_uvc`, `read_ncm`, `to_calibration_json`).

### Recording shows only ~1 second, or the camera lost power? Repair it

A camera that loses power (or whose card is pulled) mid-take leaves recordings it
did not finish: they play as **~1 second long** (or get rejected as
"corrupt"/truncated) in naive players, web uploaders and editors, their last
second may be cut off mid-write, their sidecars may end in half a record, and
the take often carries a `<take>.inprogress` file. (The camera finishes such
takes itself on its next boot; cards copied before that need this.)

`repair_recordings.py` finishes every such recording in a folder as the camera
would have: one complete index over every fragment, the embedded metadata
(motion, frame times, log, identity, the take's boot id, the calibration when
one is found), sidecars cut to whole records, the `.inprogress` marker removed.
It does **not** re-encode, move or delete video/audio bytes — a cut-off last
fragment is closed and its whole frames kept — so it's fast and lossless, and
it is crash-safe (a second run finishes an interrupted one). Needs numpy only
(no `ffmpeg`).

```bash
# Fix every .mp4 in a folder (in place):
python3 scripts/repair_recordings.py /path/to/recordings

# Include subfolders, and keep a .bak of each file you change:
python3 scripts/repair_recordings.py /path/to/recordings --recursive --backup

# See what would change without touching anything (--json: one report per video):
python3 scripts/repair_recordings.py /path/to/recordings --dry-run
```

Finished files are left untouched, and re-running is safe (idempotent). A file
the camera stopped before saving any video (no index, or an index without
frames) is reported and left as it is. Library: `trinet_tools.repair`
(`classify`, `repair_mp4`, `repair_sidecars`, `repair_take`); the algorithm,
box by box, is [`docs/repair.md`](docs/repair.md).

### Encrypted recordings: make a key, decrypt a card

With camera firmware 0.5.16 or newer the camera can encrypt everything it writes
to its card (guide: https://docs.panoculonlabs.com/data/encryption/). Make the
key pair once, install the `.tvk` on the camera from the Trinet app, and keep
the `.pem` secret:

```bash
python3 scripts/decrypt_recordings.py keygen my_key.pem my_key.tvk --passphrase

# Decrypt a take, a folder or a whole card into ordinary recordings
# (originals untouched; keep each take's .tkey with it):
python3 scripts/decrypt_recordings.py decrypt --key my_key.pem --out decrypted/ /media/SD/Trinet
```

A private key that isn't the take's key is refused with the take's key ID, and
nothing is written for that take.

### Parse a recording in Python

```python
from trinet_tools.reader import read_imu, read_vts, interpolate_imu_to_frames

imu = read_imu("recording1.imu")
vts = read_vts("recording1.vts")

print(f"{imu.num_samples} IMU samples over {imu.duration_s:.2f} s")
print(f"actual sample rate: {imu.actual_rate_hz:.1f} Hz")
print(f"device_id: {imu.header.device_id_hex or '(pre-v4 recording)'}")

# Camera generation. "v3" units (radio-beacon sync adapter) carry a live
# magnetometer; on them the per-sample trailing float is mag_age_us and
# imu.mag[xyz] holds real field data. Legacy units report "legacy".
print(f"generation: {imu.header.generation}  (live mag: {imu.header.has_live_mag})")
if imu.header.is_v3_generation:
    print(f"mag age (mean): {float(imu.mag_age_us.mean()):.0f} us")  # ~10-20 ms

# Per-frame IMU samples aligned to video frames.
per_frame = interpolate_imu_to_frames(imu, vts)
for entry in per_frame[:5]:
    print(entry["frame_number"], entry["accel"], entry["gyro"])
```

### Extract sidecars from a UVC MP4

If you captured the camera over USB, your MP4 has the inertial data tucked
inside the bitstream. To get the same `.imu`/`.vts` files an SD-card recording
would have:

```bash
python -m trinet_tools.extract_sei input.mp4 --out my_recording/
# Produces: my_recording/{video.mp4, video.imu, video.vts}
```

### Visualize a recording

Render a synchronized video + inertial-data composite as MP4:

```bash
python scripts/visualize.py path/to/recording.mp4
# Writes path/to/recording_viz.mp4 next to the input.

python scripts/visualize.py path/to/recording.mp4 \
    --plots orientation,accel,gyro,sync_delay
```

Works on a triple of files (`recording.mp4 + recording.imu + recording.vts`)
or on a single UVC MP4 after running the SEI extractor.

### Check a recording or a kit take

`check_recording.py` reports frame drops, measured frame rate, duration,
bitrate, codec, audio and motion data for each video stream, and — for a kit
take — whether every camera was synced and how closely its frames line up with
the kit's master camera.

```bash
# one recording (a stereo eye checks both eyes)
python scripts/check_recording.py path/to/recording1_1.mp4

# a kit: one folder per camera; takes are matched by their grp number
python scripts/check_recording.py my-session/head my-session/left my-session/right \
    --take grp143024 --json report.json
```

Kit takes run at about 29.7 fps by design so every camera can hold its frames in
step with the master; a camera recording on its own runs at 30 fps. The exit
status is 1 if any check warned, so it can gate a batch. `ffprobe` adds the
codec, bitrate and `.mp4` frame count.

### Visualize multiple cameras together (synced)

If you recorded the same take with several Trinet cameras — for example a head
camera plus two wrist cameras — `sync_view.py` renders them **side by side on a
single shared timeline**. Each camera's frames are placed on the group's master
clock, so the same instant lines up across panels; the header shows the live
cross-camera offset (typically well under a millisecond on a synced take) and
each panel is labelled with its role and device tag. No calibration needed.

```bash
# two or more recordings of the same take
# (each: a .mp4, a base name, or a chunk directory)
python scripts/sync_view.py head.mp4 wristL.mp4 wristR.mp4 -o take_sync.mp4

# ...or point at a folder and auto-group the cameras by session id
python scripts/sync_view.py --auto path/to/recordings -o take_sync.mp4

# ...or preview live in a window instead of writing a file
python scripts/sync_view.py head.mp4 wristL.mp4 --show
```

Add `--imu` to draw each camera's **accelerometer and gyroscope** under its
panel, and `--audio` to carry a soundtrack through:

```bash
python scripts/sync_view.py head.mp4 wristL.mp4 wristR.mp4 \
    --imu --audio master -o take_sync.mp4
```

The IMU strips read the `.imu` sidecars and place the samples on the *same*
global clock as the frames (the same offset, and the same skew origin, the
video uses), so an inertial event and the frame that saw it sit under one
cursor across every panel. All cameras share one y-scale per quantity, so the
panel with the tallest trace really is the one that moved most; that scale is
fitted to a percentile band, so a single hard knock clips at the chart edge
instead of flattening the rest of the take into a straight line. Tune with
`--imu-h` (strip height, default 150 px) and `--imu-window` (visible half-width
in seconds, default 2.0).

`--audio` takes `none` (default), `master`, `mix`, or a 0-based panel index.
Each source is seeked forward to the head of the cameras' shared overlap so it
starts with the video. Audio rides the MP4's own audio/video alignment rather
than the hardware frame timestamps — good enough to hear what happened, but the
`.vts` timestamps, not the soundtrack, are the sync reference.

To also show **each camera's orientation** on that timeline, use
`sync_view_imu.py`. Below every video panel it draws a 3-axis gizmo of the
camera's attitude, fused from its accelerometer and gyroscope (Madgwick) and
expressed in the camera frame using the camera-IMU extrinsic from a
`calibration.json` (produced by the [Trinet-Calibration](#sibling-projects)
pipeline):

```bash
python scripts/sync_view_imu.py head.mp4 wristL.mp4 wristR.mp4 \
    --calib calibration.json -o take_oriented.mp4
```

(That viewer's calibration flag is also accepted as `--imu` for backward
compatibility — note it takes a *path* there, whereas `sync_view.py --imu` is a
plain on/off switch.)

Both viewers accept the same recording shapes as the other commands (a file
triple, a chunk directory, or a SEI-extracted UVC MP4), and the group's master
camera is auto-detected and shown as the `ref` panel. If a camera is mounted
upside-down — common for wrist units — flip its panel with `--rotate180`, e.g.
`--rotate180 0,2` for the first and third panels.

### Long multi-camera takes: re-sync timestamps onto the master clock

A synced slave's `.vts` (v3/v4) stores the clock offset to the master once, when
the recording starts. The cameras' clocks run a few parts-per-million apart, so
over a long take the recorded timelines slowly separate (typically 5–15 ms per
hour, growing with length) even though the frames themselves stay locked
together. `resync_take.py` measures the real clock relationship from the
recording and rewrites every slave timestamp — frames **and** IMU samples — onto
the master's clock:

```bash
# one take: pass every camera (the master is auto-detected)
python scripts/resync_take.py head/grp1_aaaa_1 left/grp1_bbbb_1 right/grp1_cccc_1 -o resynced/ --plot

# every take under a folder, grouped by session id
python scripts/resync_take.py --auto /path/to/recordings -o resynced/
```

The output folder holds corrected `.vts`/`.imu` files in the same binary
format (header offset 0, so any tool reading them gets master-clock times
directly), links to the original videos, a `<session>_frames.csv` that matches
each master frame to the corresponding frame of every other camera, and a
`<session>_resync.json` report (clock rate, fit residual, how far the old
timeline had drifted). Originals are never modified. You can point
`sync_view.py` at the output folder. Add `--check-video` to confirm each
`.mp4` has exactly as many frames as its `.vts` (needs `ffprobe`); a mismatch
shifts video against timestamps by whole frames and is a separate problem from
clock drift.

Frame times keep their mid-exposure meaning. Cameras running different
exposures (e.g. a wrist camera in shadow) are genuinely captured a few
milliseconds apart at the exposure centre — the frames CSV reports that offset
instead of hiding it. Recordings in `.vts` v5 already carry the offset for
every frame and don't need this step.

### Cut a recording to a segment (still a Trinet recording)

`cut_recording.py` cuts one camera or a whole wrist kit to a time window. The
result is itself a valid Trinet recording: the same file names and folders, the
video copied frame for frame (no re-encoding, so nothing is lost), the sound kept
and in step with the picture, and the `.vts` / `.imu` / `.tel` sidecars and the
embedded metadata track (TMF) cut to match. Every Trinet tool reads it like an
original take.

```bash
# 12.4 s to 40 s into the take (seconds from the first frame of any camera)
python scripts/cut_recording.py take_folder/ --from 12.4 --to 40 -o segment/

# the same window on the master clock, in nanoseconds
python scripts/cut_recording.py take_folder/ --t0-ns 298318745942 --t1-ns 325918745942 -o segment/
```

Each camera starts at its own last keyframe at or before the start — up to one
keyframe interval (about a second) early, because cameras' keyframes are not
aligned — and ends at its last frame before the end. Master-clock frame times are
unchanged, so the cameras of a cut kit stay in sync. The `.imu` and `.tel` keep
one second around the frames. The cut's `tmfm` metadata says where it came from
(`"cut": {"source", "first_frame", "last_frame", "t0_ns", "t1_ns"}`). A source
without embedded metadata (e.g. a re-muxed file) gets it rebuilt from its
sidecars. Fragmented recordings must be repaired first (`repair_recordings.py`);
files with B-frames are refused. Library: `trinet_tools.cut.cut_recording` /
`cut_camera`; the TMF writer on its own is `trinet_tools.tmf_write`.

### Export to MCAP (Foxglove / ROS 2)

Convert any recording (a wrist kit, a single camera or stereo, global or
rolling shutter, H.264 or H.265; whole or a time window) into one `.mcap` file
with video, IMU, magnetometer, calibration and per-frame timing, every camera on
the take's master clock:

```bash
python scripts/to_mcap.py /data/take0004_L.mp4      # stereo take -> take0004.mcap
python -m trinet_tools.mcap_export /data/kit_take/ -o kit.mcap [--t0-ns N --t1-ns N]
```

Video frames are copied, not re-encoded; pure Python + NumPy (no ffmpeg, no
MCAP library). Topics, timestamps and rolling-shutter row timing:
[docs/mcap_export.md](docs/mcap_export.md); the exact file layout (for other
implementations): [docs/mcap.md](docs/mcap.md).

### Put card recordings on UTC

The camera has no wall clock, but while it records it broadcasts its status
over Bluetooth LE, and the Trinet phone app logs it. Export that log and the tool
gives every take on the cards the UTC time of its first and last frame (or of
every frame), with an uncertainty and a confidence:

```bash
python scripts/wireless_utc.py phone_export.jsonl.gz --recordings /media/CARD1 /media/CARD2
python scripts/wireless_utc.py phone_export.jsonl.gz --recordings cards/ --per-frame --write-sidecars
```

Keep the phone app monitoring for the whole session. Method, accuracy and
output columns: [docs/wireless_utc.md](docs/wireless_utc.md); the log format:
[docs/wireless_log_format.md](docs/wireless_log_format.md).

### Recordings dated 1980 or 2021? Give them the right date

If the camera's clock was not set when it recorded (it was not synced with the
app, or its clock accessory lost its time), its takes carry a placeholder date.
Tell the tool when a take really started; it writes that date into the take's
MP4 files (in place: the video, audio and encryption are untouched) and sets
every file of the take to it. The `.imu`/`.vts` sidecars carry no calendar date
and are not changed.

```bash
python scripts/set_recording_time.py /media/CARD/Trinet --list           # takes and their dates
python scripts/set_recording_time.py take0003_L.mp4 --start "2026-11-30 14:05:00"
python scripts/set_recording_time.py take0003_L.mp4 --start "2026-11-30 08:35" --utc
python scripts/set_recording_time.py /media/CARD/Trinet --map times.csv  # take,start per line
python scripts/set_recording_time.py /media/CARD/Trinet --start "2026-11-30 09:10" --keep-spacing
```

Times are `YYYY-MM-DD HH:MM[:SS]`, in this computer's local time unless you add
`--utc`, `--tz +05:30` or a `+05:30` / `Z` suffix. `--keep-spacing` is for a
camera whose clock ran but was wrong (e.g. started at 2021-01-01): give the real
start of the first take and every take moves by the same amount. `--dry-run`
shows what would change without writing anything.

### Inspect a recording from the shell (no plots, just numbers)

```bash
python examples/inspect_recording.py path/to/recording.imu
```

## Packaging recordings for delivery

`ingest_sd_card.py` turns an SD card straight into upload-ready ZIPs — one per
clip — each carrying the video, its inertial sidecars, and a `metadata.json`
recording where and how the footage was collected. Built for data-collection
programs that require per-video metadata and enforce quality thresholds.

```bash
# Windows: card in E:, ZIPs into D:\deliveries
python scripts\ingest_sd_card.py --drive E: --collector alice01 ^
    --country US --environment residential/laundry --capture-date 2026-07-20 ^
    --calibration cal\unit-aa3d26ba.json --out D:\deliveries
```

```
alice01_20260720_aa3d26ba_recording3_1.zip
    recording3_1.{mp4,imu,vts,json}
    metadata.json     collection details + camera calibration + video/IMU specs
    README.md         how to read the files
```

It finds the card by itself (mounting it read-only if the system has not), and
handles solo recordings and synced multi-camera takes alike. `metadata.json`
covers the full collection spec: the details you pass on the command line
(environment, country, collector/session), the device id, the video's technical
properties (codec, resolution, frame rate, bitrate, GOP, B-frames and colour
depth — the last three read straight from the H.264 bitstream), and the IMU
metadata; `--calibration` folds in the intrinsics and extrinsics, with a
properly computed fisheye field of view.

More flags for delivery prep: `--mcap` emits a Foxglove-ready
[MCAP](https://mcap.dev) per clip (IMU + video on one timeline); `--reencode`
transcodes to a compliant ≤8 Mbps H.264 (via ffmpeg, hardware-accelerated when
available); `--gate` skips clips that would be refused (too short, no IMU,
truncated video). A companion `scripts/backfill_metadata.py` adds missing
metadata fields to already-delivered ZIPs in place.

**The card is only ever read from**, and by default the MP4 index is rebuilt
(lossless) so strict uploaders accept the file (`--no-repair` to copy verbatim).
**Standard-library Python 3 only** — the sole exception is `--reencode`, which
needs `ffmpeg`.

Full guide, including the metadata field mapping, batch-vs-device calibration,
MCAP output and how the card is found and mounted:
[`docs/data_collection_packaging.md`](docs/data_collection_packaging.md).

## Stereo recordings: depth, motion HUD, and SLAM

Stereo takes (`<take>_L.mp4` + `<take>_R.mp4`) are self-contained: frame
pairing, IMU, and the camera's calibration are read from the files themselves.

```bash
# Field check: does the stereo calibration still fit? No target needed — run on a
# few seconds of a well-lit, textured scene. Prints the vertical offset between the
# rectified eyes and ok / check / recalibrate (exit 0 / 1 / 2; 3 = inconclusive).
python3 scripts/check_calibration.py captures/take0002

# Metric stereo depth video: rectified L|R, SGBM depth (add WLS smoothing
# with --wls if opencv-contrib-python is installed), optional gyro/accel strip.
python3 scripts/stereo_depth_video.py captures/take0002 out_depth.mp4 --wls --imu --ema 0.5

# Motion HUD: side-by-side playback with a reference grid, live rotation
# rates, and the predicted rolling-shutter shear per frame.
python3 scripts/stereo_motion_hud.py captures/take0002 out_hud.mp4 --start-s 10 --end-s 25

# Stereo-inertial odometry (OpenVINS) on a take, fully containerized:
docker build -t trinet-openvins:latest scripts/openvins-docker/
python3 scripts/make_openvins_config.py captures/take0002_L.mp4 WORK/ov_config
#   (bag layout: WORK/full/{cam0,cam1,imu0.csv} -> kalibr_bagcreater, see script help)
./scripts/run_openvins.sh WORK
python3 scripts/plot_trajectory.py WORK/ov_out/traj_est.txt
```

`make_openvins_config.py` converts the embedded calibration into the three
config files OpenVINS expects (including the `T_imu_cam` inversion and IMU
noise inflation), so the recording carries everything a VIO run needs.

## IMU ↔ video synchronization

To align the IMU with video to sub-millisecond accuracy from a USB-streamed
recording (no SD card needed) — and why a naive test can appear to show ~40 ms
of "latency" — see [`docs/imu_video_sync.md`](docs/imu_video_sync.md). It
includes a verification script you can run on your own clips.

## File format reference

The full byte-level specification of `.imu` and `.vts` is at
[`docs/data_formats.md`](docs/data_formats.md). Read this if you want to write
your own parser in another language, or just to understand exactly what the
camera is recording.

Highlights:

- **All timestamps are monotonic nanoseconds**, not wall-clock — they reset to
  0 every time the camera powers on. This is what gives you tight, jitter-free
  inertial-to-video alignment. To place recordings in UTC, see
  [docs/wireless_utc.md](docs/wireless_utc.md).
- **Frame-sync alignment**: when enabled by firmware, every video frame
  triggers a hardware pulse to the inertial sensor. The first IMU sample
  after each pulse carries a sub-microsecond `fsync_delay_us`, letting you
  align inertial data to a specific video frame to within ~1 µs (much tighter
  than the IMU's own sample period).
- **Device ID**: a stable 16-byte public identifier per camera unit, used to
  attribute recordings to a specific physical camera. Carried in the `.imu`
  header (on-board recordings) and as the USB iSerialNumber (UVC mode).

## Compatibility

These tools work with both **current and pre-v4 Trinet recordings**. The v4
firmware added a `device_id` field to the `.imu` header's reserved bytes; the
reader gracefully reports `device_id_hex == ""` for older recordings and is
otherwise format-identical.

**Trinet Pro Stereo GS** (global shutter) recordings use the same file set
as the rolling-shutter stereo camera (`<take>_L.mp4`, `<take>_R.mp4`, per-eye
`.vts`, one `.imu`) and read with the same code. The difference is timing: a
global-shutter `.vts` reports `readout_time_us = 0` as a valid value, so every
row shares the frame timestamp (`VtsData.is_global_shutter` is `True` and
`row_offset_s()` is 0). Its camera-IMU calibration is not interchangeable with
a rolling-shutter camera's; see
[docs/imu_video_sync.md](docs/imu_video_sync.md#global-shutter-cameras-trinet-pro-stereo-gs).

If you have a recording with a different magic string or version that this
library doesn't recognize, please file an issue — we'll add support.

## Sibling projects

- **[Trinet-Calibration](https://github.com/Panoculon-Labs/Trinet-Calibration)**
  — Camera-IMU calibration pipeline that consumes these recordings and
  produces `calibration.json` (intrinsics, extrinsics, time offset).
- **[Trinet-SDK](https://github.com/Panoculon-Labs/Trinet-SDK)** — Android SDK
  + sample app for capturing recordings from a USB-connected Trinet camera.

## License

MIT. See [LICENSE](LICENSE).

## Reporting issues

Issues and PRs are welcome at
[github.com/Panoculon-Labs/Trinet-tools](https://github.com/Panoculon-Labs/Trinet-tools).
