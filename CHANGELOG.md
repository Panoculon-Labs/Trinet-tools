# Changelog

## Unreleased — re-date recordings made without the camera's clock (`scripts/set_recording_time.py`)

- `trinet_tools/retime.py` + `scripts/set_recording_time.py`: give a take its
  real start time when the camera recorded without its clock set (dated 1980,
  1970 or 2021). Writes the creation/modification time of every movie, track
  and media header of each MP4 in place (fixed-size fields: no remux, video,
  audio and encryption untouched) and sets the file time of every file of the
  take (`.mp4 .imu .vts .tel .json .tkey .wav`, stereo `_L`/`_R`, chunked
  `partNNN`). One take with `--start`, one time per take with `--map CSV`, or
  `--keep-spacing` to shift all takes by the same amount; `--list`, `--dry-run`,
  `--utc` / `--tz`. `tests/test_retime.py` (10 tests, incl. an encrypted take
  that still decrypts to its original frames).

## Unreleased — MCAP for kits and windows, without ffmpeg (`trinet_tools.mcap_export`, `docs/mcap.md`)

- `trinet_tools/mcap_writer.py`: a dependency-free MCAP writer (standard library
  + NumPy): uncompressed 4 MiB chunks, message indexes, statistics, chunk and
  metadata indexes, summary offsets, every CRC; the ROS 2 CDR messages Trinet
  files use. The file layout is specified byte for byte in `docs/mcap.md`
  (`trinet-mcap/1`) so Studio's browser writes identical files.
- `trinet_tools/mcap_export.py` reworked onto it: video frames become Annex B
  access units straight from the MP4 sample tables (no ffmpeg / ffprobe); wrist
  kits (`/head/cam0/video`, `/wrist_left/video`, ... on the head's master clock,
  `trinet_kit` metadata, one `/tf_static` message per camera); a time window
  starting each video at its keyframe at or before `t0`, as `trinet_tools.cut`;
  constant memory; `python -m trinet_tools.mcap_export [oracle]`. The old
  `scripts/to_mcap.py` flags still work (`--compression` is accepted, chunks are
  uncompressed). Changes: `camera_info` at every keyframe (was every 30
  frames); no `calibration.json` attachment (the calibration is in the
  `trinet_calibration` metadata, with the file's own text); frame stamps of a
  topic strictly increase (stale start-up `.vts` entries move 1 ns after the
  frame before); `mcap` / `mcap-ros2-support` are no longer requirements.

## Unreleased — repair recordings a power cut left unfinished (`trinet_tools.repair`)

`scripts/repair_recordings.py` is now a command line over the new
`trinet_tools.repair` (same flags, plus `--json`), and handles every way a
power cut (or a card pulled mid-take) leaves a recording:

- `classify(mp4)`: `ok`, `fragmented`, `cut_short` (the last box runs past the
  end of the file, or the tail was never written), `interrupted` (the camera's
  finish stopped between appending the index and renaming the old one, or the
  old firmware's doubled index), `header_only` / `no_index` (nothing to repair,
  said in plain words).
- `repair_mp4`: in place and crash-safe — the cut-off last box is closed at the
  end of the file (bytes kept), a new index built from the stub moov and every
  fragment (live or already renamed; an appended index is checked against the
  fragments, never trusted), the metadata a finished file carries (TMF track
  from the sidecars, `tmfm` with the marker's boot id, `tmfc` when a calibration
  is found), appended and fsync'd before the old index is renamed `free`. Whole
  frames of a cut-off fragment are kept; data the card never got is found by a
  NAL-unit check of the last 15 s. Audio durations snapped as the camera does.
  Repairing twice is repairing once.
- `repair_sidecars`: `.vts` / `.imu` / `.tel` cut to whole records, unwritten
  records at the end dropped, `.tel` `record_count` written.
- `repair_take`: a folder or a kit at once; the `.inprogress` marker is removed
  when every video of its take is finished.
- The real power-cut file of sample 1 (`Mono-Left/*.mp4.orig`: 143 fragments,
  a metadata `mdat` cut 4.3 MB short after `mfra`) comes back with all 143
  fragments and 4291 frames (= its `.vts`); the camera's own partial metadata
  bytes equal the repair's; PyAV decodes every frame. The camera's boot-time
  repair would drop its last fragment there.
- `tests/synth_mp4.write_fragmented_mp4`: recordings laid out as the camera's
  muxer writes them (stub moov + mvex, moof/traf/tfdt/trun per GOP, mfra), with
  the camera's finish and power-cut states (`camera_finish`, `torn_tmf`,
  `make_power_cut_kit`). `mp4.stbl` takes extra boxes (sgpd / sbgp).
- Spec for ports: [`docs/repair.md`](docs/repair.md).
- Files the camera's own boot repair finished (firmware 0.5.14 and 0.5.16: truncated, old index
  renamed, a `udta`-only index) are `ok` and never changed — tested by building and running the
  camera's code (`tests/firmware.py`) and on vendored outputs of it
  (`tests/fixtures/firmware_recovered`). 0.5.14's zero-filled tail after its index is harmless.
- SD-encrypted takes (firmware 0.5.16: `<take>.tkey`, the clear key SEI, sidecars without their
  magic) are seen (`repair.encryption`, `Report.encrypted`): their structure is repaired, sample
  offsets kept for the decryptor; no metadata track is built and their sidecars are never touched.
- `.tel` `record_count` is a u64 at offset 16 (docs/data_formats.md said u32); repairs and cuts
  write 8 bytes.

## Unreleased — cut a recording to a segment (`scripts/cut_recording.py`)

Cuts one camera or a whole wrist kit to a time window on the master clock; the
cut is itself a valid Trinet recording.

- Video is copied frame for frame (no re-encoding). Each camera starts at its own
  last keyframe at or before the start (at most one keyframe interval early) and
  ends at its last frame before the end. The movie index is written first.
- Sound is kept: the AAC frames covering the video plus one frame of decoder
  pre-roll, with an edit list; on the sample kits the cut's sound matches the
  original's to the sample (0.0 ms lag).
- `.vts`: master-clock frame times are unchanged (v5 per-frame offsets; on v3/v4
  with a clock skew the header offset is re-referenced to the new first frame, to
  within 1 ns). `.imu` / `.tel`: one second around the frames, headers updated.
  `.json` sidecars and calibration files are copied.
- The embedded metadata track is rebuilt from the cut sidecars by the new
  `trinet_tools.tmf_write`, a port of the camera's encoder: folding a camera's
  whole sidecars reproduces its own `tmfd` payloads, durations and `tmfm` JSON
  byte for byte (all seven sample files that carry TMF).
- About 0.3 s per GB on a laptop SSD (the video is a kernel-level copy).

## Unreleased — decrypt encrypted recordings (`scripts/decrypt_recordings.py`)

Camera firmware 0.5.16 can encrypt card recordings to the owner's RSA-2048 key
(guide: https://docs.panoculonlabs.com/data/encryption/). This adds the tool
that makes the key pair (`keygen`, `export-pubkey`; `export-signing-key` writes
an unencrypted copy of the private key for a phone that cannot open a
passphrase-protected one) and decrypts a take, a folder or a whole card
(`decrypt`) into ordinary recordings: the MP4 keeps its layout and decodes to
the original frames, the `.imu` / `.vts` / `.tel` come back byte-identical.
Stereo takes (both eyes, one `.tkey`) and split recordings are handled. A wrong
private key is refused with the take's key ID, and a take that fails leaves no
output behind. Library: `trinet_tools.decrypt`. Needs `cryptography`.
Tested on a take encrypted by the camera's own code
(`tests/fixtures/encrypted_take`, with a throw-away test key).

## Unreleased — check recordings and kit takes (`scripts/check_recording.py`)

One report per take: frames in the `.vts` and the `.mp4`, dropped frames
(counted from intervals over 1.5 frame periods; the first second is reported
separately as start-up), measured fps, duration, video bitrate, codec, audio,
whether the motion data and timestamps are also embedded in the `.mp4`, and the
`.imu` rate and longest gap. Give it per-camera folders and it matches kit takes
by their `grp` number, then reports for each camera whether it was synced and
its frame alignment to the kit's master (median, p95, max, first 2 s skipped),
plus left/right eye alignment on stereo cameras. Kit takes are expected at about
29.7 fps; single cameras at 30. `--json` writes the full report; exit status 1
if any check warned.

## Unreleased — get a camera's calibration (`scripts/get_calibration.py`)

Reads the calibration stored on a camera and writes it as `calibration.json`,
accepted wherever the toolkit takes `--calibration`. There are three sources:

- `--mp4 FILE`: the copy embedded in every recording. Works on any OS.
- `--uvc [DEVICE]`: the live camera over USB in webcam mode, on Linux, through
  the camera's UVC extension unit. It works while another app is streaming.
- `--ncm [IP]`: the live camera in network (NCM) mode, through
  `GET /api/calibration` on port 8081. The camera's address is found from the
  USB-network interface.

`--bin` also saves the raw on-camera blob, 200 bytes for a single camera or 300
for stereo. The device-binding field is left out of the JSON. Exit codes: 0
written, 1 no calibration stored, 2 error. Library:
`trinet_tools.device_calibration`.

## Unreleased — re-sync long multi-camera takes onto the master clock (`scripts/resync_take.py`)

A synced camera's `.vts` (v3/v4) records the clock offset to the group master
once, at the start of the take. Camera clocks run a few parts per million apart,
so on long takes the recorded timelines slowly separate even though the frames
themselves stay locked together — typically 5–15 ms per hour, and growing.

- `resync_take.py` measures the real clock relationship from the recording:
  it pairs every frame with the master frame it was captured with, fits the
  offset across the take (following slow rate changes as the units warm up),
  and rewrites each camera's frame **and** IMU timestamps onto the master's
  clock. Output files keep the input format with the header offset zeroed, so
  every existing tool reads them unchanged; originals are never modified.
- Also writes a frame-matching CSV (each master frame → the matching frame of
  every camera), a JSON report, and with `--plot` a before/after chart.
- On a 47-minute three-camera take the old timeline had drifted 6.8 / 12.7 ms;
  after re-sync the cameras agree to 0.06 ms (median). On a simulated 2-hour
  take with 9 ppm drift, thermal wander and dropped frames, the offset is
  recovered to under 0.2 ms (`tests/test_resync_take.py`).
- `--check-video` scans each `.mp4` for damaged frames (no decoding, ~2 s per
  file). Decoders drop or stall on them, which shifts every later frame against
  its timestamp in tools that count decoded frames, such as `sync_view.py`.

## Unreleased — stereo calibration field check (`scripts/check_calibration.py`)

A target-free check that a stereo camera's calibration still fits, run on an
ordinary recording. It measures the constant vertical offset between the
rectified eyes and prints ok (≤ 1.5 px), check (1.5–3 px) or recalibrate
(> 3 px), with exit status 0 / 1 / 2 (3 = too few features to measure).

- `stereo_align`: the offset is now measured with sub-pixel optical flow
  (forward-backward checked) over 15 frame pairs instead of whole-pixel ORB
  matches over 5, and reported with its spread across the take
  (`measure_y_offset`, `calibration_verdict`). On the published Stereo GS
  sample it reads +0.69 px (independent measurement: +0.56 px); a 4 px shift of
  one eye's calibration reads +5.0 px → recalibrate.
- `stereo_depth_video.py` always prints the measured offset and its verdict;
  the "consider recalibrating" message now appears only above 1.5 px (it fired
  at 0.5 px before, which healthy units exceed).

## Unreleased — put card recordings on UTC (`scripts/wireless_utc.py`)

Trinet cameras that record to their own memory card can broadcast their status
over Bluetooth LE, and the Trinet Android app (or your own app on the Trinet
SDK) logs that broadcast and exports it. The new `wireless_utc.py` reads the
export together with the card's recordings and gives each take — and optionally
every frame — a UTC time. A camera has no real-time clock, so this is the way to
line card recordings up with anything else you log in wall-clock time.

**How it works.** Every advert carries the camera's clock; the phone notes when
each one arrived. The tool fits camera time to phone time over the whole session
(it keeps the least-delayed advert of every five seconds, rejects late
outliers and follows slow clock drift), then maps phone time to UTC using the
phone's clock references — preferring internet (SNTP) time, then network time,
then the phone's own clock. On a field check with a three-camera kit the phone's
clock was 0.7 s slow; the tool corrected it, and all three cameras agreed on each
take's start within 0.32 ms.

**Which take belongs to which clock.** Recordings from current firmware carry the
camera's boot id; the tool matches on it first. Older recordings are matched by
their take number and the exact time of their first frame, then by time range
(reported as low confidence, or ambiguous with the candidates listed — resolve
with `--pick`). A camera the phone never heard is placed through the other
cameras of its kit. Every result carries a confidence level and two error
estimates: `rel_sigma_ms` (between cameras) and `abs_sigma_ms` (including the
phone's own clock).

**Outputs.** `wireless_utc.json` / `.csv` with one row per file (first and last
frame UTC, duration, match method, confidence, error terms), `--per-frame`
CSVs, `--write-sidecars` `<take>.utc.json` files next to the recordings (never
overwritten without `--force`), a kit-consistency check per session, and
`--inspect` to see what an export contains. Stereo, kit and single-camera card
layouts are all recognised, including chunked recordings.

**Which camera is which.** Exports from the app now carry each camera's model
(Pro Mono / Pro Stereo / Pro Stereo GS), hardware generation, firmware version
and build (`board`, `hw_generation`, `fw_version`, `build` on each `unit`
record; absent for cameras on firmware before 0.5.9). `--inspect` lists them.

**Also new**
- `trinet_tools.tmf.read_tmf_meta()` reads a recording's embedded metadata
  without reading the whole file.
- `docs/wireless_log_format.md`: the export format, and `docs/wireless_utc.md`:
  the field workflow, options and what the error estimates mean.
- A test suite: `python3 -m pytest -q` (see `requirements-dev.txt`).
