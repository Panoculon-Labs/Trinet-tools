# Exporting recordings to MCAP

`python -m trinet_tools.mcap_export` (or `scripts/to_mcap.py`, the same
command) turns a Trinet recording into one [MCAP](https://mcap.dev) file with
ROS 2 messages. Open it in [Foxglove](https://foxglove.dev), read it with the
`mcap` Python / C++ / TypeScript libraries, or replay it with ROS 2
(`ros2 bag play` with the MCAP storage plugin).

It handles a single camera (mono or stereo) and a **wrist kit** (the head
camera and the wrist cameras of one take, on one timeline), the whole
recording or **a time window** of it, global- and rolling-shutter cameras, and
H.264 or H.265 video. It needs only Python and NumPy: no ffmpeg, no MCAP
library.

The exact bytes of the file are specified in [`docs/mcap.md`](mcap.md)
(`trinet-mcap/1`), so other implementations (Studio's browser) write the same
file from the same recording.

## Usage

```bash
# A wrist kit: the folder with Stereo-Head/, Mono-Left/, Mono-Right/
python -m trinet_tools.mcap_export /data/kit_take/ -o kit_take.mcap

# A part of it: a window on the take's master clock (ns), e.g. a split
python -m trinet_tools.mcap_export /data/kit_take/ --t0-ns 285583424942 --t1-ns 345583424942 -o part.mcap

# One stereo camera: point at either eye's MP4, any sidecar, or dir/basename
python scripts/to_mcap.py /data/take0004_L.mp4
python scripts/to_mcap.py /data/take0004 -o out/take0004.mcap

# One mono camera
python scripts/to_mcap.py /data/recording4_1.mp4
```

Options:

| option | effect |
|---|---|
| `-o FILE` | output path (default `<basename>.mcap` next to the input; `-` = standard output) |
| `--t0-ns N`, `--t1-ns N` | export only `[t0, t1)` of the master clock (either may be left out) |
| `--role DEVICE=ROLE` | a camera's role (`head`, `wrist_left`, `wrist_right`, ...); DEVICE = its 8-hex device tag or base name. Default: from the folder names (`...Head`, `...Left`, `...Right`), else the stereo camera is the head |
| `--calibration [DEVICE=]FILE` | a camera's calibration JSON instead of the one found with the recording / embedded in its video |
| `--metadata NAME=JSON` | an extra MCAP metadata record (a JSON object of strings, or `@file.json`) |
| `--apply-timeshift` | shift camera times by the calibrated camera-IMU timeshift (`t_imu = t_cam + timeshift`), putting video on the IMU's time base |
| `--local-clock` | keep each camera's own clock instead of the take's master clock |
| `--compression` | accepted for compatibility; chunks are always uncompressed (the video, almost all of the file, is compressed already) |

Library:

```python
from trinet_tools.mcap_export import export_files, plan
report = export_files(["/data/kit_take/"], "kit_take.mcap", t0_ns=t0, t1_ns=t1,
                      roles={"cae8dabe": "head"}, calibration={"cae8dabe": "rig.json"})
```

The recording must be finished: a recording a power cut left in fragments is
refused (repair it with `scripts/repair_recordings.py`), and so is a take the
camera encrypted. A `.vts` / `.imu` missing from a single camera named the old
way (`to_mcap.py take.mp4`) is taken from the copy embedded in its video.

## What is in the file

| topic (single camera) | topic (kit) | message type | contents |
|---|---|---|---|
| `/cam0/video` | `/head/cam0/video`, `/wrist_left/video` | `foxglove_msgs/msg/CompressedVideo` | one message per frame, `format` `h264` or `h265` |
| `/cam0/camera_info` | `/head/cam0/camera_info`, `/wrist_left/camera_info` | `sensor_msgs/msg/CameraInfo` | intrinsics, at every keyframe (about once a second); only with a calibration |
| `/cam0/frame_info` | `/head/cam0/frame_info`, ... | `trinet_msgs/msg/FrameInfo` | per frame: frame number, exposure, readout time, shutter type, sync lock, the camera's own frame time |
| `/cam1/...` | `/head/cam1/...` | | the second eye of a stereo camera |
| `/imu` | `/head/imu`, `/wrist_left/imu`, ... | `sensor_msgs/msg/Imu` | accelerometer (m/s², includes gravity) and gyroscope (rad/s) |
| `/imu/mag` | `/head/imu/mag`, ... | `sensor_msgs/msg/MagneticField` | magnetometer (tesla), one message per new reading (cameras with a live magnetometer) |
| `/tf_static` | `/tf_static` | `tf2_msgs/msg/TFMessage` | one message per camera: `cam0 → imu` and `cam0 → cam1` from its calibration (kit frames `head/cam0`, `head/imu`, `wrist_left/cam0`, ...) |

**Stereo naming:** `cam0` is the `_L` file (scene-left) and `cam1` the `_R`
file (scene-right), matching the calibration convention.

**Metadata records:**
- single camera: `trinet` (device id and tag, firmware, codec, size, shutter,
  readout time, sync state, frames exported, calibration source, window) and
  `trinet_calibration` (the calibration as JSON, plus the calibration file's own
  text when it came from a file);
- kit: `trinet_kit` (the cameras' roles, base names, sync state and quality, the
  window), then `trinet_<role>` and `trinet_calibration_<role>` per camera.

**Calibration**, per camera: the file given with `--calibration`, else a
calibration JSON among the recording's files (for a kit: one whose name carries
the camera's device tag, e.g. `calibration_cae8dabe_rig_20260921.json`, or one in
the camera's own folder), else the one the camera stores in its video. Without
one, there is no `camera_info` and no transform for that camera.

**IMU:**
- The orientation is not provided (`orientation_covariance[0] = -1`).
- When the calibration carries an IMU noise model, the gyro and accelerometer
  covariances are the per-sample white-noise variances (noise density² × the
  `.imu`'s nominal rate). Otherwise they are zero ("unknown").

**Camera model:**
- Fisheye lenses use `distortion_model: "equidistant"`, the ROS name for the
  four-coefficient Kannala-Brandt fisheye model (`k1..k4`).
- Pinhole calibrations use `plumb_bob`.
- The images are not rectified, so `P` is `K` with no translation.

## Video is copied, not re-encoded

Each video message holds exactly one compressed frame from the MP4 in Annex B
form: every NAL unit with a 4-byte start code, and a keyframe always carries
its parameter sets (the cameras repeat them in every keyframe; when a file's
keyframe lacks them, those of the MP4's `avcC` / `hvcC` are put first). The
cameras never emit B-frames, so decode order equals display order. Feeding a
topic's messages to a decoder gives frames bit-identical to decoding the MP4.

## Timestamps

- **Frame stamps** come from the `.vts` sidecar: the exposure centre of the
  frame, never the MP4's presentation timestamps.
- **One clock for the whole file:** the take's master clock (`.vts`
  `global_sof_ns`; in a kit the head camera's clock, which the wrist cameras
  are synced to). Each camera's IMU and magnetometer are mapped from its own
  clock onto the master clock through that camera's frames, so video and
  motion of every camera line up directly.
- `log_time`, `publish_time` and the message stamp are the same value (ns).
- Stamps of a topic always increase: the few stale timing entries a camera
  writes as it starts (repeated or earlier times) are moved to 1 ns after the
  frame before.
- **Pair stereo frames by timestamp, not by index.** The two eyes are
  genlocked, but one file can start a frame earlier than the other.

**A time window** `[t0, t1)` starts each camera's video at its own last
keyframe at or before `t0` (the head's keyframes and the wrists' are not
aligned, so a wrist can start up to about a second early) and ends it with its
last frame before `t1` — the same frames `trinet_tools.cut` keeps for a split.
Motion is exported from the earliest video frame of the file to `t1`. A window's
frame times are exactly those of the whole recording.

**Rolling shutter:** each row of a rolling-shutter frame is exposed at a
slightly different time. `frame_info` carries what you need to reconstruct it:

```
t_row(r) = header.stamp + (r - r_ref) * readout_time_us / height
r_ref    = height / 2   if frame_centered   else 0   (top row)
```

Global-shutter cameras report `rolling_shutter: false` and
`readout_time_us: 0`: every row shares the frame's stamp.

## Not included

- **Audio:** MCAP has no standard audio message.
- **Thermal telemetry** (`.tel`).
- **Recordings captured over USB with the IMU embedded in the video stream:**
  run `trinet_tools/extract_sei.py` first to recover the `.imu`/`.vts`
  sidecars, then convert.
