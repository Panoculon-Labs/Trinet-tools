# Repairing recordings a power cut left unfinished

`trinet_tools/repair.py` (CLI: `scripts/repair_recordings.py`) finishes a Trinet MP4
the camera did not finish writing, exactly as the camera's own finalize would have,
without moving, re-encoding or deleting a media byte. This page is the algorithm, box
by box, in the order the code runs it. It is also the spec for ports (Trinet Studio's
browser viewer): a port that follows it produces the same sample tables
(`repair.sample_tables` / `repair.tables_dict`, the oracle).

## What the camera leaves

While recording, every MP4 is a **fragmented MP4** written by the muxer
(fragment per keyframe, about 1 s):

```
ftyp
moov            "stub": mvhd, trak (video, audio), mvex/trex — its stbl lists the FIRST GOP only
mdat            the first GOP's samples (chunked, video and audio interleaved)
moof mdat       one per further GOP: moof = mfhd + traf (tfhd, tfdt, trun) per track
moof mdat
...
mfra            only when the muxer closed cleanly
```

Facts the repair relies on (firmware `trinet_stereo_recorder/stereo_recorder.c`,
`trinet_imu_recorder/mp4_flatten.{h,c}`): one video track (H.264 `avc1` or H.265),
no B-frames, SPS/PPS in the `avcC` and in-band before every IDR, video timescale
15360; AAC-LC audio (44.1 or 48 kHz — read `mdhd`), FFmpeg's AAC `roll` sample group
(`sgpd` + `sbgp`) in the stub. The stereo recorder fdatasyncs every 10 s, so a power
cut loses up to ~10 s and can leave the **last box running past the end of the file**
(the muxer writes a box's size before its data), or a tail the card never got (zeros
or an old file's bytes inside the file size).

A **clean stop** appends the TMF metadata `mdat` (`tmfd` payloads), then one complete
flat `moov` (no `mvex`; `udta/tmfm` JSON, `udta/tmfc` calibration), fsyncs, and then
renames the stub `moov`, every `moof` and `mfra` to `free` (4 bytes each). A stereo
camera appends both eyes' indexes before renaming anything (two-phase). The take's
`<take>.inprogress` marker (one line `boot_id=<32 hex>`, or empty; stereo only) is
removed when both eyes are finished. Media and sidecar names are final from byte one.

## 1. Scan the top-level boxes (`scan`)

Walk from offset 0. At each offset `o` read up to 32 bytes:

| what is there | result |
| --- | --- |
| fewer than 8 bytes | **tail** `partial_header`, stop |
| size field 1 and fewer than 16 bytes | **tail** `partial_header`, stop |
| type not 4 printable ASCII bytes (0x20–0x7E), or size ≠ 0 and size < header length | **tail** `garbage`, stop |
| size field 0 ("to the end of the file") | a complete box to EOF, also **tail** `open_ended`, stop |
| `o + size > file size` | **tail** `past_eof` (a torn box), stop |
| otherwise | a complete box; `o += size` |

Size field 1 means a 64-bit size follows (header 16 bytes). For every complete box the
4CC of its first child (the 4 bytes at `hdr + 4`) is kept, to recognise renamed boxes.

Roles, in order:

* `moof` — a live fragment. `moof_renamed` — a `free` box whose first child is `mfhd`
  (a fragment the camera, or an earlier repair, renamed). Together: **the fragments**.
* `moov_renamed` — a `free` box whose first child is `mvhd`.
* `mfra`, `mdat`, `ftyp`; `free` / `skip` / `wide` → `free`; anything else `other`.
* With fragments: the first `moov` or `moov_renamed` **before the first fragment** is the
  **stub** (live or renamed). The last live `moov` **after** the first fragment is the
  **final** (an appended flat index). Every other live `moov` is `old_moov`.
* Without fragments: the last live `moov` is the **index**, or the **stub** when it
  contains `mvex` (power lost in the second second, before the first fragment). Other
  live moovs are `old_moov`.

Data regions: the payload `[offset + hdr, end)` of every `mdat`, and of a torn `mdat`
tail `[offset + hdr, file size)`.

## 2. Classify (`classify`)

| case | condition |
| --- | --- |
| `no_index` | no stub, final or index — nothing indexes the media. **Not repairable.** |
| `header_only` | the rebuilt tables (step 3) hold no sample at all. **Not repairable.** |
| `ok` | an index (no fragments) and no torn tail and no sample dropped; or a final that agrees (step 4) with the rebuild, no live moof, the stub renamed (or no stub), no live `mfra`, no `old_moov`, and no torn tail — except a **harmless tail** after the final (below) |
| `interrupted` | a final exists but the file is not `ok` (renames unfinished, or the final does not agree: the old firmware's doubled index) |
| `cut_short` | no final, the tail is torn (`past_eof` / `partial_header` / `garbage`); an index file whose samples run past the end of the file |
| `fragmented` | no final, no torn tail |

`open_ended` is not "torn" (it is a valid box); it only matters when something is
appended (step 7.1).

**Harmless tail** (`harmless_tail`): a `garbage` or `partial_header` tail that starts at or
after the end of the final, at most 64 MiB long, whose bytes are all zero once every `free`
4CC is taken out. The camera's 0.5.14 boot repair leaves exactly that: it truncates the file at
the last fragment, appends its index, and then still renames the cut-off `mfra` (a 4-byte
write past the new end: a hole ending in `free`). Players read past it, so the file is `ok`
and left untouched. Every file the camera's boot repair (0.5.14, 0.5.16) makes classifies
`ok` (tested by running the camera's own code: `tests/firmware.py`,
`tests/test_firmware_repaired.py`), except 0.5.14's output for a cut 1-7 bytes into a box
header (it left those bytes in front of its index: no reader can walk the file), which is
`cut_short` and repaired here.

## 3. Sample tables (`sample_tables`) — the part a port must match

The **template** is the stub; else the index; else the final. Its tracks are parsed
(`tkhd` track id, `mdhd` timescale, `hdlr` handler, `stsd` verbatim, `edts/elst`,
`stbl`); a track whose sample entry is `tmfd` (TMF) is left out. `mvex/trex` give each
track's defaults `(sample_description_index, duration, size, flags)`.

Per track, samples are collected in this order:

**3.1 Template samples.** Expand the template's own `stbl` (`stsz` sizes, `stco`/`co64`
chunk offsets with `stsc` runs, `stts` durations, `stss` sync; no `stss` = all sync).
Keep only samples lying entirely inside a data region that ends at or before the first
fragment (any data region when there are no fragments). For a stub this is the first GOP.

**3.2 Fragments, in file order** (live and renamed alike — a renamed moof is parsed
exactly like a live one; its header is the `free` box's). Per `traf`:

* `tfhd`: flags `0x000001` base_data_offset (u64), `0x000002` sample_description_index
  (u32, ignored), `0x000008` default_sample_duration, `0x000010` default_sample_size,
  `0x000020` default_sample_flags (each u32, in this order); absent defaults come from
  `trex` (zero when the track has none).
* Base offset: the explicit one; else, when flag `0x020000` (default-base-is-moof) is set
  or this is the moof's first traf, the moof's offset; else the data end of the previous
  traf of this moof.
* `tfdt` (v0 u32 / v1 u64): the decode time of the traf's first sample.
* Each `trun` (flags: `0x001` data_offset s32, `0x004` first_sample_flags u32, then per
  sample in this order `0x100` duration, `0x200` size, `0x400` flags, `0x800` composition
  offset — u32 each, the composition offset signed in trun v1): the run starts at
  base + data_offset, or, without data_offset, where the previous trun of the traf
  ended. Sample `i` is at run start + the sizes before it. Flags: per sample, else the
  default; `first_sample_flags` replaces sample 0's. **Sync** = bit `0x00010000`
  (sample_is_non_sync_sample) clear. A non-zero composition offset → not repairable
  ("reordered frames").
* **Data region rule**: only samples lying entirely inside the payload of the `mdat`
  that directly follows the moof (the torn tail counts when it is an `mdat`, to the
  end of the file) are kept. A fragment not followed by an `mdat` keeps nothing.
  This drops the samples a cut-off fragment never got, and never lets a later run
  index bytes the repair appended.
* **Timeline rule**: `tfdt` is the decode time of the traf's first sample. When that
  sample is kept, the track already has samples, and `tfdt` differs from the track's
  running decode time (the sum of its durations so far), the previous sample's duration
  changes by `tfdt − running` if it stays > 0 (counted as `timeline_fixes`; zero on every
  camera file seen). A traf whose first sample is dropped changes nothing.

**3.3 Tail check** (only when there is no final — the camera never closed the file).
Video samples of the last 15 s of video (decode time ≥ last decode time − 15 s × timescale)
are read in order; the first one that is not a whole chain of length-prefixed NAL units
ends the usable data: its offset is the **usable end**. Chain rule, with the NAL length
size from `avcC` (byte 4 of the payload & 3, + 1) or `hvcC` (byte 21 & 3, + 1): at each
position a length > 0 that fits in the sample, forbidden bit (`0x80` of the NAL header)
clear, AVC `nal_unit_type` (`& 0x1F`) ≠ 0, HEVC `nuh_temporal_id_plus1` (2nd byte `& 7`)
≠ 0, and the lengths end exactly at the sample's end. No `avcC`/`hvcC`: no check.

**3.4 Drop** every sample of every track ending after the usable end (default: the file
size).

**3.5 Audio durations** (tracks whose media header is `smhd`), the camera finalize's snap
(`mp4_flatten.c`): with n ≥ 16 samples, `d0 = round(mean)`; `c = round(mean of the
samples within ±8 of d0)`; if at least 95 % of the samples are within ±3 of `c`, every
sample within ±3 of `c` becomes `c` (a real gap — a dropped frame — stays).
Rounding is integer: `(sum + n // 2) // n`.

An appended final moov is **never** the source of the tables while fragments exist.

## 4. Does an appended index agree? (`agrees`)

The final's tracks (TMF aside) must be the rebuild's handlers, and per track: the
final's samples are the first samples of the rebuild (same offsets and sizes), and at
most 17 s (`TAIL_CHECK_S` + 2) of the rebuild's media is not in it (an earlier repair's
tail check). A doubled index (every sample listed twice) does not agree.

## 5. Sanity checks (`check_tables`) — refuse rather than write a broken index

Every sample inside the file and before the usable end; per track, offsets strictly
increasing without overlap; samples of different tracks never overlap; the video's first
sample is a keyframe; at least one sample. A failure leaves the file unchanged
(`Report.reason`).

## 6. The new index

Built only when something must be appended: no final, or a final that does not agree, or
an index file whose samples were cut off. (A final that agrees is kept: only the renames
of step 7.3 are left.) Layout appended at the **append offset** (the end of the file, or
the end of the closed tail box, step 7.1): `[TMF mdat] moov`.

`moov` =
* `mvhd` — the template's, duration = the longest track (movie timescale), next_track_ID =
  largest track id + 1;
* per track (template order), `trak` =
  * `tkhd` — verbatim, duration = media duration × movie timescale ÷ media timescale
    (integer), or the edit list's total;
  * `edts/elst` — only when the template had one that is not "start at 0": its empty
    edits kept, one normal edit = (media duration − media_time) in movie timescale,
    media_time kept;
  * `mdia` = `mdhd` (verbatim, duration = sum of durations), `hdlr` verbatim, `minf` =
    media header (`vmhd`/`smhd`/...) verbatim, `dinf` verbatim, `stbl`:
    * `stsd` verbatim (avcC / esds intact);
    * `stts` — run-length durations; `stss` — only when some sample is not sync;
    * `stsc` — one entry (1, 1, 1): one sample per chunk; `stsz` — per-sample sizes;
    * `stco`, or `co64` when the track's largest offset exceeds 0xFFFFFFFF;
    * `sgpd` verbatim + `sbgp` = one run over all samples with the template's group
      index — only when the template's `sbgp` was one run covering all its samples
      (else both left out);
  * no `mvex` anywhere.
* the TMF track (sample entry `tmfd`, timescale 1000): the final's, when it has one whose
  samples lie in data regions; else built from the sidecars
  (`tmf_write.encode(imu, vts, tel)` — the camera's encoder, byte for byte), in a new
  `mdat` at the append offset (64-bit header if it exceeds 4 GiB), boxes as the camera
  writes them (`cut._synth_tmf_boxes`), track id = largest + 1.
* `udta` — the final's children when there is a final, else the template's (e.g. FFmpeg's
  `meta`), and:
  * `tmfm` — the final's when it has one; else `tmf_write.build_meta_json` with:
    `device_id` (`.imu` header bytes 40–55 when version ≥ 3 and non-zero, else the mono
    `.json` sidecar's), `eye` / `pair_file` from the `_L`/`_R` names, `codec` from the
    sample entry (`avc1`/`avc3` → h264, `hvc1`/`hev1` → h265), `boot_id` from the marker
    with `boot_id_source: "marker"`, `fw_version` / `hw_generation` from the other eye's
    `tmfm` when it has them, `"repair": {"case": ..., "fragments": n}`, generator
    `trinet-tools-repair`; the sidecar summaries (imu version/rate, vts sync block, frame
    drops, thermal) as the camera computes them;
  * `tmfc` — the final's (or the template's) when it has one, never replaced; else a
    calibration: given, or found
    (`find_calibration`: the other eye's `tmfc`; the card's
    `calibration_<tag>_rig_*.json` beside a stereo eye / a `*<tag>*.json` beside a mono
    camera, packed by `calib_blob`; a remembered calibration for the device id). None
    found: no `tmfc` (calibration is never worth refusing a repair for).

Sidecars folded into TMF are cut to whole records in memory (section 9 rules) — the
files are not changed by `repair_mp4`.

## 7. Order of operations (crash-safe)

Each step is fsync'd before the next; a stop after any step leaves a file that plays and
that a second run finishes (tested by stopping after each step):

1. **Close the tail** (when torn, or open-ended and something is appended): overwrite
   its header with a box of the same start that ends at the end of the file —
   `mdat` stays `mdat`, anything else becomes `free`; 8-byte header when the length
   fits 32 bits, else `size=1` + 64-bit length; fewer than 8 bytes left → an 8-byte box
   (the file grows to it). No byte is truncated or lost. *Stopped here:* a fragmented
   file that ends cleanly → `fragmented`.
2. **Append** `[TMF mdat] moov` at the append offset (skipped when a final agrees).
   *Stopped here:* stub still live + fragments + a final that agrees → `interrupted`; the
   next run only renames (no second index). *Stopped mid-append:* a torn last box →
   `cut_short`, closed and appended again.
3. **Retire the old index**: rename to `free` (4 bytes at offset + 4) the live stub, every
   `old_moov`, and the final / index when it was replaced; fsync; then every live `moof`
   and `mfra`; fsync. *Stopped in between:* a final that agrees + live moofs →
   `interrupted` → renames finished.

A finished file classifies `ok`; repairing it changes nothing.

## 8. What cannot be repaired

`no_index` ("the camera stopped before it saved any of this video: the file has no index
(no moov box)") and `header_only` ("… the file has an index but no frames"): the muxer
writes the stub moov only when the first GOP is complete, so a cut in the first second
leaves just `ftyp` (or a partial stub). Also refused, file unchanged: reordered frames,
and tables that fail section 5.

## 9. Sidecars (`repair_sidecars`)

`.vts` (header 32, entries 12/24/24/36/44 bytes for v1/v2/v3/v4/v5), `.imu` (header 64,
samples 44/76/80 bytes for v1/v2/v3+), `.tel` (header 32, records 24): cut to header +
whole records; then, from the end, records are dropped while the record is all zero, or
its timestamp (`.vts` bytes 4–11, others 0–7) is 0, below the running maximum of the
records before it, or more than 60 s after it. `.tel` `record_count` (**u64 LE at offset
16**, `thermal_telemetry.c`; device id 8 bytes at 24) is set to the records kept. A `.vts` whose `SKEW_VALID` flag (`0x0008`) was never stamped keeps its
skew as is (`skew_unknown`): the offset, quality and per-frame offsets are right from
the first frame. Stale first `.vts` entries (equal times) are kept.

## 10. Takes (`repair_take`)

Per camera MP4 (files found by name: `<base>_L/_R.mp4` + `<base>_L/_R.vts`, shared
`<base>.imu` / `.tel`; mono `<base>.mp4/.vts/.imu/.tel/.json`): its sidecars first, then the
MP4 with the boot id of `<base>.inprogress`, then the marker is removed once every video of
its take is finished (repaired or already `ok`).

## Report (`repair_mp4` → `Report`)

`case` (before), `repaired`, `ok`, `reason`; `fragments`, `video_frames`,
`audio_samples`, `video_seconds`; `vts_frames`, `frames_without_video` (`.vts` entries after
the last kept frame), `seconds_lost` (the end of the sidecars — frame times, motion, log —
minus the last kept frame, on the camera's clock; a cleanly closed muxer still shows the
IMU's natural lead, ~0.7 s on sample 1), `dropped_samples`, `torn_box_bytes`, `tmf`
(`built` / `kept` / `none`), `calibration` (where `tmfc` came from), `boot_id_source`,
`audio_snapped`, `timeline_fixes`, `encrypted` / `encryption`, `actions` (what was written).

## SD-card encryption (firmware 0.5.16, Trinet `docs/sd_encryption.md`)

An encrypted take has a `<base>.tkey` key file (272 bytes, magic `TKEY`; stereo: one per take,
the base without `_L`/`_R`); video slices and SEI are ciphertext (parameter sets — H.264 types
7-13 and 15, H.265 32-38 — stay clear, NAL lengths and headers too), a clear key SEI
(user_data_unregistered, UUID `TRINETSDENCKEYv1`) precedes every keyframe, AAC frames are
XORed, and the sidecars are encrypted from their first byte (their magic is unreadable). The MP4
structure is in the clear. `encryption(mp4)` says why a take is encrypted: `tkey` (the key file
is beside it), `key_sei` (the UUID is in its first video sample), `sidecars` (a `.vts` / `.imu` /
`.tel` at least a header long without its magic); `Report.encrypted` / `.encryption`.

For an encrypted take the structure repair runs as for any other (sample offsets are kept, and
the decryptor needs them: it decrypts samples in place), but: no TMF track is built (a fold of
ciphertext is noise, a plaintext one would undo the encryption — the camera's own finalize is
udta-only too), `tmfm` gets no sidecar summaries (identity from the `.json` sidecar, the names
and the marker only; `"repair": {"encrypted": true}`), and no sidecar is ever touched
(`repair_sidecars` skips any sidecar with a `.tkey` beside it, and one without its magic is never
read as records). The NAL-chain tail check still works (lengths and headers are clear).

## Out of scope

`.wav` header repair (the stereo audio sidecar), and the legacy `-c` part directories
(`recording<S>_<G>/partNNN.*`): not handled here.

## Differences from the camera's own boot-time repair (`mp4_flatten_recover`)

Firmware 0.5.16 (`rel/0.5.16-*`, `project/app/trinet_imu_recorder/mp4_flatten.c`):

* Torn tail (`:912-959`): 0.5.16 fixed the flaw of 0.5.14 and earlier (the trim dropped the
  last real fragment along with a torn `mdat` that followed `mfra` — on sample 1, 4290 of
  4291 frames): it now drops a fragment only for its OWN torn `mdat`, and trims a 1-7 byte
  partial header too. But it **truncates** (`ftruncate`); this repair closes the torn box at
  the end of the file and keeps every byte, and it keeps the whole frames of a cut-off fragment
  (the firmware drops that fragment).
* Interrupted (`:999-1049`): the firmware finishes the renames and keeps the trailing moov it
  finds without checking it; this repair checks an appended moov against the fragments and
  rebuilds when they disagree. (The doubled index that check guards against — an old
  firmware's re-run — was not reproduced on 0.5.16: Trinet `docs/plan_0.5.17.md:186-189`.)
* Recover (`:1394-1455`): the boot sweep writes `udta` only (`tmfm` / `tmfc`) and **never a
  `tmfd` track**; this repair builds the timed TMF track from the sidecars (unless the take is
  encrypted).
* Unwritten data at the end is found by the NAL-chain check (the firmware trusts the file size).

What the camera's boot repair leaves (both versions: truncated file, stub / moofs / `mfra`
renamed `free`, a `udta`-only final moov) is a finished file here: `ok`, never changed.

## Sample 1, the real case

`Data/wrist_kit/sample1/Mono-Left/grp280625_23890f5f_1.mp4.orig` (194 MB): stub moov
(30 frames), 143 fragments, `mfra`, then the finish's TMF `mdat` header claiming 4 897 224
bytes with 607 324 present. Repaired: `cut_short`, all 143 fragments, 4291 frames (=
`.vts`, = the ffmpeg re-mux), nothing dropped; the TMF `mdat` built from the sidecars is
4 897 224 bytes and its first 607 324 bytes equal the camera's; PyAV decodes all 4291
frames, first and last equal to the re-mux's; ~0.2 s on a laptop. The camera's own boot repair of
the same file: 0.5.14 keeps 4290 frames (it drops the last fragment), 0.5.16 all 4291; both
results classify `ok` here and are left as they are.
