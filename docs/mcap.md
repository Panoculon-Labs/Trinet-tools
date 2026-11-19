# Trinet MCAP files: the byte-level specification (`trinet-mcap/1`)

This document defines, byte for byte, the MCAP file that Trinet tools write for a
recording: one camera (mono or stereo) or a wrist kit (a stereo head camera and
wrist cameras on one master clock), whole or a time window of it. Two
implementations exist and must agree exactly:

- Python, the reference: `trinet_tools/mcap_writer.py` (MCAP records + CDR) and
  `trinet_tools/mcap_export.py` (what goes in the file). Oracle entry point:
  `python -m trinet_tools.mcap_export oracle FILES... [options]` (see the end).
- TypeScript, in Studio's browser (View a recording, Split into chunks).

Given the same input files and the same options, both write the same bytes.
Everything that could differ between implementations is fixed here: record
order, chunk boundaries, ids, number formatting, float operations, key order.
Nothing in the file depends on the time of day, the machine, or the file system
beyond the inputs' bytes and names.

User-level documentation (what the topics mean, how to open the file) is in
`docs/mcap_export.md`.

Conventions: all integers are little-endian unless said otherwise (MP4 boxes
are big-endian). `floor(a / b)` is floor division (towards minus infinity) on
exact integers; implementations must use 64-bit or arbitrary-precision
integers for every time (TypeScript: `BigInt`). Float arithmetic is IEEE 754
binary64 with round-to-nearest-even, evaluated exactly in the order written
(no fused multiply-add, no reassociation); `sqrt` is the correctly rounded
square root (`Math.sqrt`, `math.sqrt`). "f32" values read from files are
converted to binary64 exactly.

---------------------------------------------------------------------------

## 1. Inputs

The exporter is given:

| input | meaning |
|---|---|
| files | the recording's files (a folder, searched recursively, or a list of paths) |
| `t0_ns`, `t1_ns` | optional time window `[t0, t1)` on the master clock (ns); either may be absent |
| roles | optional `{device key: role}`; device key = the device tag (8 hex, lower case) or the base name |
| calibration | optional `{device key: calibration JSON file}` |
| extra metadata | optional list of `(name, {key: value})` metadata records, strings only, written after Trinet's own |

### 1.1 Devices (grouping files)

Files are grouped into **devices** exactly as `trinet_tools.cut.group_files`
does (the browser's `groupFiles` is its port):

- a stereo device: `<base>_L.mp4` / `<base>_R.mp4`, each with its `<base>_L.vts`
  / `<base>_R.vts`, and a shared `<base>.imu` (`.tel`, `.json`);
- a mono device: `<base>.mp4` + `<base>.vts` (+ `.imu`, `.tel`, `.json`);
- an `.mp4` without its `.vts` in the same folder is not a camera file;
- other `.json` files are the device's **calibration candidates** ("extras"):
  those whose name contains a device's tag go to that device, the others to
  every device in their folder; kept in sorted order of their paths.

The **device tag** is the 8 hex digits in a base name `grp<digits>_<tag>_...`
(lower case), else none. A device's **videos** are in the order `_L`, `_R`
(mono: its one video). Video index `c` = 0 for `_L` and for a mono video, 1 for
`_R`. A device is **stereo** when its videos have an eye (`_L`/`_R`), even if
only one of the two is present.

### 1.2 Roles and device order

Each device gets a role (a string of `[a-z0-9_]`):

1. the roles input, looked up by device tag, then by base name;
2. else the name of the folder holding the device's first video, lower case:
   contains `head` -> `head`, else contains `left` -> `wrist_left`, else
   contains `right` -> `wrist_right`;
3. else, devices in the grouping order: a stereo device -> `head` if no device
   has that role yet; any other -> `camera_<tag>` (no tag: `camera_<n>`, `n` =
   1, 2, ... in grouping order).

Two devices with the same role: the export fails ("two cameras have the role
X"). **Device order**: `head`, `wrist_left`, `wrist_right`, then the other
roles in ascending byte order.

**Kit**: two or more devices. One device: **single** (old file layout, below).

### 1.3 Refusals

The export fails, with a plain message, when: no device is found; a video is
fragmented or has no movie index (repair it first, `trinet_tools.repair`); a
video has more than one video track, B-frames (`ctts` with a non-zero offset),
or a codec other than `avc1`/`avc3` (H.264) / `hvc1`/`hev1` (H.265); a take is
encrypted by the camera (`<base>.tkey` beside it, or the key SEI UUID
`TRINETSDENCKEYv1` in its first video sample, or a `.vts` / `.imu` at least a
header long (32 / 64 bytes) that does not start with its magic); a `.vts` is
unreadable; no exported video has a frame; a role is not `[a-z0-9_]+`; a
calibration file given as input is not a calibration (4.).

---------------------------------------------------------------------------

## 2. Times

### 2.1 Frame times (master clock)

For every video, from its `.vts` (`reader.read_vts`):

- `local[i]` = the reader's `best_timestamps_ns[i]`: the `sof` field when the
  file is v2+ and any entry's `sof` is non-zero, else `venc_pts_us * 1000`
  (v2+), else the v1 timestamp.
- `g[i]` = the reader's `global_sof_ns()[i]`:
  - v5 (per-frame offsets): `local[i] + frame_offset_ns[i]`;
  - else, header synced (v3+, flag `0x1`):
    `local[i] + master_clock_offset_ns + floor(clock_skew_ppb * (local[i] - local[0]) / 1_000_000_000)`;
  - else `local[i]`.
- (Legacy option `local clock`: `g[i] = local[i]`.)

The **frames** of a video: `nf = min(number of video samples, number of .vts
entries)`; frame `i` is video sample `i` (decode order = presentation order: no
B-frames).

**Stamps** (strictly increasing, never negative), over ALL frames of the file
(also when a window is exported, so a window's stamps equal the whole file's):

    s[0] = max(g[0], 0)
    s[i] = max(g[i], s[i-1] + 1)

(the cameras' stale start-up `.vts` entries repeat or go back in time; this
keeps decode order = time order for every reader.)

### 2.2 Device clock -> master clock (motion)

IMU and magnetometer times are on the device's own clock. They are mapped with
the device's **reference video** (its first video):

- knots: walk its frames in order, keep frame `i` when `local[i] > 0` and
  `local[i]` is greater than the last kept knot's; knot = `(x = local[i],
  off = g[i] - local[i])`;
- `offset(t)`: no knots -> 0; `t <= x_first` -> `off_first`; `t >= x_last` ->
  `off_last`; else with `x_j <= t < x_(j+1)`:
  `off_j + floor((off_(j+1) - off_j) * (t - x_j) / (x_(j+1) - x_j))`;
- `master(t) = t + offset(t)`.

### 2.3 The window

Without `t0_ns` and `t1_ns` every frame and sample is exported. With them (a
missing one is minus / plus infinity), per video, exactly as
`trinet_tools.cut._plan_video`:

    run[i] = max(g[0..i])                      (running maximum of g, not s)
    keys   = sync samples (MP4 stss; every sample when there is no stss) with index < nf
    k0     = the last key with run[k] <= t0, else the first key
    k1     = the first i with run[i] >= t1 (nf when none)
    a video has frames in the window when (the first i with run[i] >= t0) < k1;
    it then exports frames [k0, k1), else none.

(No window: `[0, nf)`.) A video therefore starts at its own last keyframe at or
before `t0` (wrist cameras up to ~1 s early) and ends with its last frame before
`t1`. **W0** = `min(t0, s[k0] of every video with frames)`, **W1** = `t1`.
IMU and magnetometer messages are exported when `W0 <= stamp < W1`.

### 2.4 Log time

Every message has `log_time = publish_time = ` its stamp (ns), and the stamp in
its ROS header is the same time: `sec = floor(t / 1e9)` (int32), `nanosec =
t mod 1e9` (uint32).

---------------------------------------------------------------------------

## 3. Topics and messages

### 3.1 Names

| | single device | kit, stereo device | kit, mono device |
|---|---|---|---|
| camera `c` topics | `/cam0/...`, `/cam1/...` | `/<role>/cam0/...`, `/<role>/cam1/...` | `/<role>/...` |
| camera `c` frame id | `cam0`, `cam1` | `<role>/cam0`, `<role>/cam1` | `<role>/cam0` |
| IMU topics | `/imu`, `/imu/mag` | `/<role>/imu`, `/<role>/imu/mag` | same |
| IMU frame id | `imu` | `<role>/imu` | `<role>/imu` |

Camera topics, for each video: `<base>/video`, `<base>/camera_info`,
`<base>/frame_info` (e.g. `/head/cam0/video`, `/wrist_left/video`, `/cam0/video`).
Plus `/tf_static` (one per file).

### 3.2 Channels and schemas

Channels (ids from 1, in this order; a channel exists when its source exists,
even if the window gives it no message):

1. `/tf_static` — when any device has a transform (3.6);
2. for each device in device order:
   - for each video in video order: `video`; `camera_info` when the device's
     calibration has camera `c` (4.); `frame_info`;
   - `imu` when the device has an `.imu` file (64-byte header, magic
     `TRIMU001`); `imu/mag` when that `.imu` is version 5 or later and its
     header flags (u32 at byte 36) have bit `0x2`.

Every channel: `message_encoding` `cdr`, metadata empty. Schemas (ids from 1)
in order of first use by the channels above; encoding `ros2msg`, name and text
exactly as in 3.7 (UTF-8).

### 3.3 Messages and their order

| channel | one message per | stamp |
|---|---|---|
| `video`, `frame_info` | exported frame | `s[i]` |
| `camera_info` | exported frame that is a sync sample | `s[i]` |
| `imu` | IMU sample in `[W0, W1)` | 3.5 |
| `imu/mag` | magnetometer reading in `[W0, W1)` | 3.5 |
| `/tf_static` | device with a transform (device order) | `T_start` |

`T_start` = the smallest stamp of all other messages of the file. Within a
channel, stamps are strictly increasing (all `/tf_static` messages share
`T_start`). The file's messages are in ascending `(log_time, channel id, seq)`
where `seq` is the message's index in its channel (0, 1, ...); `seq` is also the
MCAP message `sequence`.

### 3.4 Video

`foxglove_msgs/msg/CompressedVideo`: `timestamp` = stamp, `frame_id` = camera
frame id, `format` = `h264` or `h265`, `data` = the frame as an **Annex B access
unit**, built from MP4 sample `i` and the configuration box of the video's
sample entry (the first entry of `stsd`, at byte 16 of the `stsd` box). The
entry's child boxes start at byte 86 of the entry box (8 bytes box header + 78
bytes of VisualSampleEntry fields); the configuration is the first child of
type `avcC` (H.264) / `hvcC` (H.265). Byte numbers below count from the start of
the configuration box's payload (after its 8-byte box header):

- No configuration box (or one too short to hold the byte): `L` = 4 and `PS` empty.
- NAL length size `L`: avcC byte 4 `& 3` + 1; hvcC byte 21 `& 3` + 1.
- Parameter sets `PS`: avcC: `numSPS = byte 5 & 0x1F` times (u16 BE length,
  NAL) from byte 6, then `numPPS` (u8) and `numPPS` times (u16 BE length, NAL).
  hvcC: `numArrays` = byte 22; from byte 23, per array: 1 byte (type), u16 BE
  `numNalus`, then that many (u16 BE length, NAL). `PS` = every such NAL in
  that order (lengths that run past the box end stop the parsing; NALs of
  length 0 are left out).
- The sample's NALs: from offset 0, read `L` bytes (BE) = `n`; NAL = the next
  `n` bytes (clamped to the sample's end); repeat while at least `L` bytes are
  left. NALs of length 0 are dropped.
- NAL type: H.264 `byte0 & 0x1F` (SPS 7, PPS 8); H.265 `(byte0 >> 1) & 0x3F`
  (VPS 32, SPS 33, PPS 34).
- On a sync sample that lacks any of SPS, PPS (H.265: any of VPS, SPS, PPS)
  among its NALs, `PS` is put before its NALs (the cameras repeat the
  parameter sets in every keyframe, so nothing is usually added).
- `data` = for each NAL in order: `00 00 00 01` + NAL.

Width / height (metadata only): u16 BE at bytes 32 / 34 of the sample entry box.

### 3.5 Motion

`.imu` (header 64 bytes, then `floor((size - 64) / sample size)` samples of 44
(v1), 76 (v2) or 80 (v3+) bytes: u64
`t`, f32 accel[3] m/s², f32 gyro[3] rad/s, f32 mag[3] µT, ..., v3+: f32 at
byte 76 = `mag_age_us` on v5). Header: u32 version @8, u32 `sample_rate_hz`
@12, u32 flags @36, device id = 16 bytes @40.

- **IMU** stamps, over all samples in file order: `m[j] = master(t[j])`;
  `u[0] = max(m[0], 0)`, `u[j] = max(m[j], u[j-1] + 1)`.
- `sensor_msgs/msg/Imu`: `orientation` (0, 0, 0, 1), `orientation_covariance`
  `[-1, 0 x 8]` (not provided), `angular_velocity` = gyro,
  `linear_acceleration` = accel (both f32 exactly);
  `angular_velocity_covariance` = `diag(vg)`, `linear_acceleration_covariance`
  = `diag(va)`, where `vg = (gyro_noise_density * gyro_noise_density) * rate`,
  `va = (accel_noise_density * accel_noise_density) * rate`, `rate` = the
  header's `sample_rate_hz` (an integer), the densities from the device's
  calibration (4.); when a density is missing or `rate` is 0, that covariance is
  9 zeros. `diag(v)` = `[v,0,0, 0,v,0, 0,0,v]`.
- **Magnetometer readings** (`imu/mag` channels only): sample `j` starts a new
  reading when `mag_age_us[j] > 0` and (`j = 0`, or `mag_age_us[j-1] <= 0`, or
  the 12 bytes of `mag[j]` differ from `mag[j-1]`'s). Its device time
  `t[j] - trunc(mag_age_us[j] * 1000)` (binary64 product, truncated towards
  zero), master `mm = master(that)`; over the readings in file order
  `v[0] = max(mm[0], 0)`, `v[k] = max(mm[k], v[k-1] + 1)`.
  `sensor_msgs/msg/MagneticField`: `magnetic_field` = `mag[j][axis] / 1e6`
  (tesla; binary64 division), covariance 9 zeros.

### 3.6 Frame info, camera info, transforms

`trinet_msgs/msg/FrameInfo` for frame `i` of a video (from its `.vts`):
`frame_number` = entry frame number; `exposure_us`, `readout_time_us` = the
v4+ entry fields (else 0); `rolling_shutter` = the video's shutter is rolling;
`frame_centered` = rolling and the first entry's flags have `0x08`;
`phase_locked` = NOT (entry flags `& 0x10`) (v4+; else true);
`device_sof_ns` = `local[i]`.

Shutter of a video: `rolling` when any `readout_time_us > 0`; else `global`
when the first entry's flags have `0x04` and every `readout_time_us` is 0; else
`unknown` (v1-v3: `unknown`).

`sensor_msgs/msg/CameraInfo` from calibration camera `c`: `height`, `width` =
`image_size[1]`, `[0]`; model `equidistant` -> `distortion_model`
`equidistant`, `d` = the distortion as given; any other model -> `plumb_bob`,
`d` = the distortion padded with 0 / cut to 5 values; `k = [fx,0,cx, 0,fy,cy,
0,0,1]`, `r` = identity, `p = [fx,0,cx,0, 0,fy,cy,0, 0,0,1,0]`, binning 0,
roi all 0 and `do_rectify` false.

`tf2_msgs/msg/TFMessage`, one per device (device order), with, in this order:

1. when the calibration has `T_cam0_imu`: parent = camera 0's frame id, child
   = the IMU frame id, transform = `T_cam0_imu`;
2. when the device is stereo and the calibration has `T_cam1_cam0`: parent =
   camera 0's frame id, child = camera 1's (`<prefix>cam1`), transform = the
   rigid inverse of `T_cam1_cam0`.

A device with neither has no message. Every TransformStamped's header stamp =
`T_start`. With `R` = rows 0-2 / columns 0-2 and `t` = column 3 of a matrix:

- rigid inverse: `R'[i][j] = R[j][i]`; `t'[i] = -((R[0][i]*t[0] + R[1][i]*t[1]) + R[2][i]*t[2])`.
- translation = `t`; rotation = the quaternion of `R`:

```
tr = (m00 + m11) + m22
if tr > 0:          S = sqrt(tr + 1.0) * 2;               w = 0.25 * S; x = (m21 - m12) / S; y = (m02 - m20) / S; z = (m10 - m01) / S
elif m00 > m11 and m00 > m22:
                    S = sqrt(((1.0 + m00) - m11) - m22) * 2; w = (m21 - m12) / S; x = 0.25 * S; y = (m01 + m10) / S; z = (m02 + m20) / S
elif m11 > m22:     S = sqrt(((1.0 + m11) - m00) - m22) * 2; w = (m02 - m20) / S; x = (m01 + m10) / S; y = 0.25 * S; z = (m12 + m21) / S
else:               S = sqrt(((1.0 + m22) - m00) - m11) * 2; w = (m10 - m01) / S; x = (m02 + m20) / S; y = (m12 + m21) / S; z = 0.25 * S
n = sqrt(((x*x + y*y) + z*z) + w*w); x, y, z, w = x/n, y/n, z/n, w/n
if w < 0: x, y, z, w = -x, -y, -z, -w
```

### 3.7 Message definitions (schema text)

Each schema's data is the text between the fences below, every line ending in
`\n` (no other characters; the separator lines are 80 `=`). The test
`tests/test_mcap.py::test_spec_schemas_are_the_code` checks this document
against the code.

<!-- schema foxglove_msgs/msg/CompressedVideo -->
```
builtin_interfaces/Time timestamp
string frame_id
uint8[] data
string format
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
```

<!-- schema sensor_msgs/msg/CameraInfo -->
```
std_msgs/Header header
uint32 height
uint32 width
string distortion_model
float64[] d
float64[9] k
float64[9] r
float64[12] p
uint32 binning_x
uint32 binning_y
sensor_msgs/RegionOfInterest roi
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
================================================================================
MSG: sensor_msgs/RegionOfInterest
uint32 x_offset
uint32 y_offset
uint32 height
uint32 width
bool do_rectify
```

<!-- schema trinet_msgs/msg/FrameInfo -->
```
# Per-frame timing for one camera. header.stamp is the frame time used on
# /camN/video. For a rolling shutter, row r was exposed at
#   header.stamp + (r - r_ref) * readout_time_us / height
# with r_ref = height/2 when frame_centered, else 0 (top row).
std_msgs/Header header
uint32 frame_number
uint32 exposure_us
uint32 readout_time_us
bool rolling_shutter
bool frame_centered
bool phase_locked
uint64 device_sof_ns
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
```

<!-- schema sensor_msgs/msg/Imu -->
```
std_msgs/Header header
geometry_msgs/Quaternion orientation
float64[9] orientation_covariance
geometry_msgs/Vector3 angular_velocity
float64[9] angular_velocity_covariance
geometry_msgs/Vector3 linear_acceleration
float64[9] linear_acceleration_covariance
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
================================================================================
MSG: geometry_msgs/Quaternion
float64 x
float64 y
float64 z
float64 w
================================================================================
MSG: geometry_msgs/Vector3
float64 x
float64 y
float64 z
```

<!-- schema sensor_msgs/msg/MagneticField -->
```
std_msgs/Header header
geometry_msgs/Vector3 magnetic_field
float64[9] magnetic_field_covariance
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
================================================================================
MSG: geometry_msgs/Vector3
float64 x
float64 y
float64 z
```

<!-- schema tf2_msgs/msg/TFMessage -->
```
geometry_msgs/TransformStamped[] transforms
================================================================================
MSG: geometry_msgs/TransformStamped
std_msgs/Header header
string child_frame_id
geometry_msgs/Transform transform
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
================================================================================
MSG: geometry_msgs/Transform
geometry_msgs/Vector3 translation
geometry_msgs/Quaternion rotation
================================================================================
MSG: geometry_msgs/Vector3
float64 x
float64 y
float64 z
================================================================================
MSG: geometry_msgs/Quaternion
float64 x
float64 y
float64 z
float64 w
```

### 3.8 CDR encoding (ROS 2, XCDR1 little-endian)

Every message payload = encapsulation header `00 01 00 00`, then the fields in
definition order (nested types inline). Offsets for alignment are counted from
the byte after the 4-byte header. A primitive of size 1, 2, 4 or 8 bytes is
placed at the next offset that is a multiple of its size; the gap is `00`
bytes. No padding at the end.

| type | bytes |
|---|---|
| `bool` | 1 byte, `00` / `01` |
| `uint8`, `int32`/`uint32`, `uint64`, `float64` | 1 / 4 / 8 / 8 bytes |
| `string` | u32 = UTF-8 length + 1, the bytes, `00` |
| `T[]` | u32 element count, then the elements |
| `T[N]` | the N elements, no count |

So `builtin_interfaces/Time` = int32 `sec`, uint32 `nanosec`;
`std_msgs/Header` = Time + string. Example: an `Imu` with frame id `imu` is 316
bytes: header 4, sec @0, nanosec @4, string length 4 @8, `imu\0` @12,
orientation @16 (4 x f64), covariance @48, angular velocity @120, @144,
acceleration @216, @240, end 312 (+4).

---------------------------------------------------------------------------

## 4. Calibration

Per device, the first that applies:

1. the calibration input for the device (by tag, then base name): a JSON file,
   used whatever its number of cameras (one that is not a calibration: the
   export fails);
2. the device's calibration candidates (1.1), in their order: the first that
   normalises with at least as many cameras as the device needs (stereo 2,
   mono 1);
3. the TBLC blob in the device's first video (`moov/udta/tmfc`, 200 bytes v1 /
   300 bytes v2, magic `TBLC`, trailing CRC-32 of the rest valid), unpacked as
   `trinet_tools.calib_blob.unpack` (f32 fields exact);
4. none: no `camera_info`, no transforms, zero IMU covariances.

A file is read as bytes; a leading UTF-8 BOM is removed; it must decode as
UTF-8 and parse as a JSON object, else it is not a calibration.

**Normalised calibration** (from the JSON object or the unpacked blob; a
"number" is a finite JSON number, never a boolean):

- `cameras`: if the object has an array `cameras`, each element's object
  `intrinsics`, with that element's `timeshift_cam_imu_s`; else if it has an
  object `intrinsics`, that one camera, with the top level's
  `timeshift_cam_imu_s` when that key is present, else `extrinsics`'. (Keys
  are looked up by presence: a present key that is not valid is not replaced by
  the next one.) A camera is `{model, image_size, fx, fy, cx,
  cy, distortion, timeshift_cam_imu_s}`: `model` a string (missing: `radtan`),
  `image_size` 2 non-negative integers, `fx fy cx cy` numbers, `distortion` an
  array of numbers (missing: empty), timeshift a number or null. A camera
  missing any required field makes the whole file not a calibration; no camera
  likewise.
- `T_cam0_imu`: the first present of the object's `T_cam0_imu`, `T_cam_imu`,
  and `extrinsics.T_cam_imu` (that one only unless `extrinsics.valid` is false); `T_cam1_cam0`: the
  object's `T_cam1_cam0`. A matrix = at least 3 rows of at least 4 numbers;
  normalised to rows 0-2 columns 0-3 plus the row `[0, 0, 0, 1]`; anything else
  -> null.
- `imu`: when the object has an object `imu`: `{gyro_noise_density,
  accel_noise_density, gyro_random_walk, accel_random_walk}`, each the number in
  `imu` (a number, not just a key), else in `imu.noise_model`, else null; no
  `imu` object -> null.

---------------------------------------------------------------------------

## 5. Metadata records

All values are strings; within a record the keys are in ascending byte order
of their UTF-8. Booleans are `true` / `false`, integers in decimal. A key whose
value is unknown is left out. Records, in this order:

- single device: `trinet` (the device record + `format`, `clock`, `t0_ns`,
  `t1_ns`), then `trinet_calibration` when the device has a calibration;
- kit: `trinet_kit`, then for each device in device order `trinet_<role>`
  (the device record) and `trinet_calibration_<role>` when it has a calibration;
- then the extra metadata records, in the order given.

**Device record**:

| key | value |
|---|---|
| `base` | the device's base name |
| `role` | its role |
| `files` | its video file names, `,`-joined |
| `codec` | `h264` / `h265` (first video) |
| `width`, `height` | the first video's sample entry |
| `frames` | frames exported per video, `,`-joined |
| `first_frame` | per video the source index of the first exported frame (`k0`; 0 when none), `,`-joined |
| `shutter`, `readout_time_us`, `frame_centered` | first video: 3.6; readout = its first non-zero `readout_time_us`, else 0 |
| `sync` | first video's `.vts` header (v3+): flag `0x2` -> `master`, else `0x1` -> `synced`, else `not synced`; v1 / v2: `not synced` |
| `sync_quality_us`, `master_clock_offset_ns` | that header's fields (v3+; else left out) |
| `device_id` | the first video's `moov/udta/tmfm` JSON `device_id` (non-empty string), else the `.imu` header's device id as 32 lower-case hex when not all zero |
| `device_tag` | 1.1 |
| `fw_version`, `hw_generation` | from that `tmfm` JSON (non-empty strings) |
| `imu_rate_hz`, `magnetometer` | the `.imu` header (`sample_rate_hz`; `true` when the `imu/mag` channel exists) |
| `calibration` | `file`, `embedded` or `none` |
| `calibration_file` | the calibration file's name (no folder) |
| `topic_prefix` | `` (single) / `/<role>` (kit) |

`trinet` adds: `format` = `trinet-mcap/1`, `clock` = `master` (`device` with the
legacy local-clock option), `t0_ns` / `t1_ns` when given.

`trinet_kit`: `format`, `clock`, `t0_ns`, `t1_ns` as above, `devices` = the
roles in device order `,`-joined, and per device `<role>.base`,
`<role>.device_tag`, `<role>.sync`, `<role>.sync_quality_us`,
`<role>.topic_prefix`.

`trinet_calibration[_<role>]`: `source` (`file` / `embedded`), `file` (name,
file only), `file_text` (the file's text after the BOM is removed; file only),
`json` = the normalised calibration as canonical JSON:

    {"cameras":[{"model":..,"image_size":[w,h],"fx":..,"fy":..,"cx":..,"cy":..,
      "distortion":[..],"timeshift_cam_imu_s":..}],
     "T_cam0_imu":[[4],[4],[4],[0,0,0,1]]|null,"T_cam1_cam0":..|null,
     "imu":{"gyro_noise_density":..,"accel_noise_density":..,"gyro_random_walk":..,"accel_random_walk":..}|null}

**Canonical JSON** = what JavaScript's `JSON.stringify` writes for that value
with keys in the order shown: no spaces; strings escaped as JSON.stringify does
(`\"` `\\` `\b` `\f` `\n` `\r` `\t`, other code points below U+0020 as
`\u00xx` lower case, everything else as UTF-8); numbers as ECMAScript
`Number::toString` (shortest round-trip digits; `1` not `1.0`, `-0` -> `0`,
exponent form `1e-7` / `1.5e+21` only below 1e-6 or from 1e21).

---------------------------------------------------------------------------

## 6. The MCAP file

Records as in the MCAP specification (https://mcap.dev/spec): opcode (u8), u64
length of the content, the content. Strings: u32 byte length + UTF-8. Maps and
arrays: u32 byte length + entries. All CRCs are CRC-32 (zlib / IEEE).

In this order:

1. Magic `89 4D 43 41 50 30 0D 0A`.
2. **Header** (0x01): profile `ros2`, library `trinet-mcap/1`.
3. **Metadata** (0x0C) records, in the order of 5.: name, map.
4. **Schema** (0x03) records, by id: u16 id, name, encoding `ros2msg`, u32
   length + data.
5. **Channel** (0x04) records, by id: u16 id, u16 schema id, topic, `cdr`, map
   (empty: `00 00 00 00`).
6. The messages, in the order of 3.3, in **chunks**. A chunk collects Message
   records (0x05: u16 channel id, u32 sequence, u64 log_time, u64
   publish_time, the payload to the end of the record). After a message is
   added, the chunk is closed when its records are 4 194 304 bytes or more;
   after the last message the open chunk is closed. A closed chunk is written
   as:
   - **Chunk** (0x06): u64 message_start_time (smallest log time in it), u64
     message_end_time (largest), u64 uncompressed size, u32 CRC of the records,
     compression `` (empty string: uncompressed), u64 records length, records;
   - then one **MessageIndex** (0x07) per channel with messages in the chunk,
     by channel id: u16 channel id, array of (u64 log_time, u64 offset of the
     Message record from the start of the chunk's records), in chunk order.
7. **DataEnd** (0x0F): u32 CRC of every byte of the file before this record.
8. The summary section, starting at `summary_start`:
   - every Schema record (as 4.), then every Channel record (as 5.);
   - **Statistics** (0x0B): u64 message count, u16 schema count, u32 channel
     count, u32 attachment count (0), u32 metadata count, u32 chunk count, u64
     message_start_time, u64 message_end_time (both 0 with no message), map of
     (u16 channel id, u64 count) for channels with at least one message, by id;
   - one **ChunkIndex** (0x08) per chunk, in file order: u64
     message_start_time, u64 message_end_time, u64 chunk_start_offset (file
     offset of the Chunk record's opcode), u64 chunk_length (whole Chunk
     record, opcode and length included), map (u16 channel id -> u64 file
     offset of its MessageIndex record) by id, u64 message_index_length (all
     MessageIndex records of the chunk, whole), compression ``, u64 compressed
     size, u64 uncompressed size (both = the records length);
   - one **MetadataIndex** (0x0D) per Metadata record, in order: u64 offset,
     u64 length (whole record), name.
9. **SummaryOffset** (0x0E) records, one per group present in 8, in that order
   (Schema 0x03, Channel 0x04, Statistics 0x0B, ChunkIndex 0x08 — only when
   there is a chunk —, MetadataIndex 0x0D): u8 group opcode, u64 group start
   (file offset), u64 group length.
10. **Footer** (0x02): u64 summary_start, u64 summary_offset_start (offset of
    the first SummaryOffset record), u32 CRC of every byte from
    `summary_start` up to and including the footer's `summary_offset_start`
    field (opcode and length included).
11. Magic again.

---------------------------------------------------------------------------

## 7. The oracle

    python -m trinet_tools.mcap_export oracle FILES_OR_FOLDERS... \
        [--t0-ns N] [--t1-ns N] [--role KEY=ROLE]... [--calibration KEY=FILE]... \
        [--metadata NAME=JSON]... [-o OUT]

writes the file of this specification to `OUT` (default `-`: standard output)
and a JSON report to standard error. `--metadata` takes a JSON object of string
values (or `@file.json`). Exit status 2 with the plain message on a refusal.
Folders are searched recursively; the files of the recording are then grouped
as 1.1.
