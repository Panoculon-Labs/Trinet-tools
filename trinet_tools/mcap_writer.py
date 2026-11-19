# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""A dependency-free MCAP writer (standard library only) with the ROS 2 CDR encoding Trinet's files need.

The byte layout is fixed by ``docs/mcap.md`` ("trinet-mcap/1"), so a second implementation (Studio's browser)
writes the same bytes: records in a fixed order, uncompressed chunks closed by a size rule, every index and CRC,
nothing taken from the clock.

    with open("out.mcap", "wb") as f:
        w = McapWriter(f)
        w.add_metadata("trinet", {"base": "take0001"})
        sid = w.add_schema("sensor_msgs/msg/Imu", "ros2msg", text.encode())
        cid = w.add_channel("/imu", sid, "cdr")
        w.start_messages()                     # schemas / channels are written, chunks start
        w.add_message(cid, t_ns, payload)      # in the file's message order
        w.finish()

Memory: one open chunk (``CHUNK_TARGET`` bytes plus one message) and the summary's indexes (a few dozen bytes per
chunk), whatever the length of the recording.
"""

from __future__ import annotations

import math
import struct
import zlib

MAGIC = b"\x89MCAP0\r\n"
PROFILE = "ros2"
LIBRARY = "trinet-mcap/1"
CHUNK_TARGET = 4 * 1024 * 1024   # a chunk is closed once its records reach this many bytes

OP_HEADER, OP_FOOTER, OP_SCHEMA, OP_CHANNEL, OP_MESSAGE, OP_CHUNK, OP_MESSAGE_INDEX = 0x01, 0x02, 0x03, 0x04, 0x05, \
    0x06, 0x07
OP_CHUNK_INDEX, OP_STATISTICS, OP_METADATA, OP_METADATA_INDEX, OP_SUMMARY_OFFSET, OP_DATA_END = 0x08, 0x0B, 0x0C, \
    0x0D, 0x0E, 0x0F

_U16, _U32, _U64 = struct.Struct("<H"), struct.Struct("<I"), struct.Struct("<Q")
_MSG_HEAD = struct.Struct("<BQHIQQ")          # opcode, record length, channel, sequence, log time, publish time


# ---------------------------------------------------------------------------------------------------- MCAP primitives
def mstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return _U32.pack(len(b)) + b


def mmap_(d: dict[str, str]) -> bytes:
    """A map<string, string>: keys in ascending byte order of their UTF-8 (``docs/mcap.md`` 5.)."""
    items = sorted(((k.encode("utf-8"), v.encode("utf-8")) for k, v in d.items()), key=lambda kv: kv[0])
    body = b"".join(_U32.pack(len(k)) + k + _U32.pack(len(v)) + v for k, v in items)
    return _U32.pack(len(body)) + body


def record(op: int, body: bytes) -> bytes:
    return struct.pack("<BQ", op, len(body)) + body


class McapError(ValueError):
    pass


class McapWriter:
    """Writes one MCAP file to a binary stream (written sequentially, never seeked)."""

    def __init__(self, stream, chunk_target: int = CHUNK_TARGET, library: str = LIBRARY, profile: str = PROFILE):
        self.f = stream
        self.chunk_target = int(chunk_target)
        self.pos = 0
        self.data_crc = 0
        self.schemas: list[bytes] = []          # whole records, by id - 1
        self.channels: list[bytes] = []
        self._channel_ok: set[int] = set()
        self.metadata_index: list[tuple[int, int, str]] = []
        self.chunk_index: list[bytes] = []
        self.counts: dict[int, int] = {}
        self.n_messages = 0
        self.t_min = self.t_max = None
        self._started = False
        self._finished = False
        # the open chunk
        self._buf = bytearray()
        self._idx: dict[int, list[tuple[int, int]]] = {}
        self._c_min = self._c_max = None
        self._write(MAGIC)
        self._write(record(OP_HEADER, mstr(profile) + mstr(library)))

    # ---- output
    def _write(self, b: bytes) -> None:
        self.f.write(b)
        self.data_crc = zlib.crc32(b, self.data_crc)
        self.pos += len(b)

    # ---- the records before the messages
    def add_metadata(self, name: str, data: dict[str, str]) -> None:
        if self._started:
            raise McapError("metadata is written before the messages")
        for k, v in data.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise McapError(f"metadata {name!r}: keys and values must be strings ({k!r})")
        rec = record(OP_METADATA, mstr(name) + mmap_(data))
        self.metadata_index.append((self.pos, len(rec), name))
        self._write(rec)

    def add_schema(self, name: str, encoding: str, data: bytes) -> int:
        if self._started:
            raise McapError("schemas are written before the messages")
        sid = len(self.schemas) + 1
        self.schemas.append(record(OP_SCHEMA, _U16.pack(sid) + mstr(name) + mstr(encoding) + _U32.pack(len(data))
                                   + bytes(data)))
        return sid

    def add_channel(self, topic: str, schema_id: int, message_encoding: str = "cdr",
                    metadata: dict[str, str] | None = None) -> int:
        if self._started:
            raise McapError("channels are written before the messages")
        if not 0 <= schema_id <= len(self.schemas):
            raise McapError(f"channel {topic}: no schema {schema_id}")
        cid = len(self.channels) + 1
        self.channels.append(record(OP_CHANNEL, _U16.pack(cid) + _U16.pack(schema_id) + mstr(topic)
                                    + mstr(message_encoding) + mmap_(metadata or {})))
        self._channel_ok.add(cid)
        return cid

    def start_messages(self) -> None:
        """Writes the schema and channel records (data section, outside chunks); messages may follow."""
        if self._started:
            return
        for r in self.schemas:
            self._write(r)
        for r in self.channels:
            self._write(r)
        self._started = True

    # ---- messages
    def add_message(self, channel_id: int, log_time: int, data, sequence: int = 0,
                    publish_time: int | None = None) -> None:
        if not self._started:
            self.start_messages()
        if channel_id not in self._channel_ok:
            raise McapError(f"no channel {channel_id}")
        t = int(log_time)
        if t < 0 or t >= 1 << 64:
            raise McapError(f"message time {t} is outside 0 .. 2^64")
        pt = t if publish_time is None else int(publish_time)
        buf = self._buf
        off = len(buf)
        buf += _MSG_HEAD.pack(OP_MESSAGE, 22 + len(data), channel_id, sequence & 0xFFFFFFFF, t, pt)
        buf += data
        lst = self._idx.get(channel_id)
        if lst is None:
            lst = self._idx[channel_id] = []
        lst.append((t, off))
        if self._c_min is None:
            self._c_min = self._c_max = t
        else:
            if t < self._c_min:
                self._c_min = t
            if t > self._c_max:
                self._c_max = t
        self.counts[channel_id] = self.counts.get(channel_id, 0) + 1
        self.n_messages += 1
        if self.t_min is None:
            self.t_min = self.t_max = t
        else:
            if t < self.t_min:
                self.t_min = t
            if t > self.t_max:
                self.t_max = t
        if len(buf) >= self.chunk_target:
            self._close_chunk()

    def _close_chunk(self) -> None:
        if not self._buf:
            return
        recs = bytes(self._buf)
        crc = zlib.crc32(recs)
        body = (_U64.pack(self._c_min) + _U64.pack(self._c_max) + _U64.pack(len(recs)) + _U32.pack(crc)
                + mstr("") + _U64.pack(len(recs)))
        start = self.pos
        head = struct.pack("<BQ", OP_CHUNK, len(body) + len(recs)) + body
        self._write(head)
        self._write(recs)
        chunk_len = self.pos - start
        offsets = []
        idx_start = self.pos
        for cid in sorted(self._idx):
            ents = self._idx[cid]
            arr = b"".join(_U64.pack(t) + _U64.pack(o) for t, o in ents)
            offsets.append((cid, self.pos))
            self._write(record(OP_MESSAGE_INDEX, _U16.pack(cid) + _U32.pack(len(arr)) + arr))
        idx_len = self.pos - idx_start
        omap = b"".join(_U16.pack(c) + _U64.pack(o) for c, o in offsets)
        self.chunk_index.append(record(OP_CHUNK_INDEX,
                                       _U64.pack(self._c_min) + _U64.pack(self._c_max) + _U64.pack(start)
                                       + _U64.pack(chunk_len) + _U32.pack(len(omap)) + omap + _U64.pack(idx_len)
                                       + mstr("") + _U64.pack(len(recs)) + _U64.pack(len(recs))))
        self._buf = bytearray()
        self._idx = {}
        self._c_min = self._c_max = None

    # ---- the end
    def finish(self) -> dict:
        """Closes the open chunk, writes DataEnd, the summary, the footer and the closing magic. Returns
        {bytes, messages, chunks}."""
        if self._finished:
            raise McapError("already finished")
        self.start_messages()
        self._close_chunk()
        self._write(record(OP_DATA_END, _U32.pack(self.data_crc)))
        summary_start = self.pos
        groups = []
        out = bytearray()

        def group(op, recs):
            if not recs:
                return
            g0 = summary_start + len(out)
            for r in recs:
                out.extend(r)
            groups.append((op, g0, summary_start + len(out) - g0))

        group(OP_SCHEMA, self.schemas)
        group(OP_CHANNEL, self.channels)
        cm = b"".join(_U16.pack(c) + _U64.pack(self.counts[c]) for c in sorted(self.counts))
        stats = record(OP_STATISTICS, _U64.pack(self.n_messages) + _U16.pack(len(self.schemas))
                       + _U32.pack(len(self.channels)) + _U32.pack(0) + _U32.pack(len(self.metadata_index))
                       + _U32.pack(len(self.chunk_index)) + _U64.pack(self.t_min or 0) + _U64.pack(self.t_max or 0)
                       + _U32.pack(len(cm)) + cm)
        group(OP_STATISTICS, [stats])
        group(OP_CHUNK_INDEX, self.chunk_index)
        group(OP_METADATA_INDEX, [record(OP_METADATA_INDEX, _U64.pack(o) + _U64.pack(n) + mstr(name))
                                  for o, n, name in self.metadata_index])
        summary_offset_start = summary_start + len(out)
        for op, g0, glen in groups:
            out.extend(record(OP_SUMMARY_OFFSET, struct.pack("<BQQ", op, g0, glen)))
        foot_head = struct.pack("<BQQQ", OP_FOOTER, 20, summary_start, summary_offset_start)
        crc = zlib.crc32(foot_head, zlib.crc32(bytes(out)))
        self._write(bytes(out))
        self._write(foot_head + _U32.pack(crc))
        self._write(MAGIC)
        self._finished = True
        return {"bytes": self.pos, "messages": self.n_messages, "chunks": len(self.chunk_index)}


# ----------------------------------------------------------------------------------------------------------- CDR
CDR_HEADER = b"\x00\x01\x00\x00"   # CDR_LE encapsulation (XCDR1, little-endian)


class Cdr:
    """A ROS 2 CDR (XCDR1 little-endian) payload: alignment counted from after the 4-byte header."""

    __slots__ = ("b",)

    def __init__(self):
        self.b = bytearray(CDR_HEADER)

    def _align(self, n: int) -> None:
        pad = (-(len(self.b) - 4)) % n
        if pad:
            self.b += bytes(pad)

    def bool(self, v: bool) -> "Cdr":
        self.b.append(1 if v else 0)
        return self

    def u8s(self, data) -> "Cdr":            # uint8[] (sequence)
        self._align(4)
        self.b += _U32.pack(len(data))
        self.b += data
        return self

    def i32(self, v: int) -> "Cdr":
        self._align(4)
        self.b += struct.pack("<i", v)
        return self

    def u32(self, v: int) -> "Cdr":
        self._align(4)
        self.b += _U32.pack(v)
        return self

    def u64(self, v: int) -> "Cdr":
        self._align(8)
        self.b += _U64.pack(v)
        return self

    def f64(self, v: float) -> "Cdr":
        self._align(8)
        self.b += struct.pack("<d", v)
        return self

    def f64s(self, vals, seq: bool = False) -> "Cdr":   # float64[N] (seq=False) or float64[] (seq=True)
        if seq:
            self._align(4)
            self.b += _U32.pack(len(vals))
        if len(vals):
            self._align(8)
            self.b += struct.pack(f"<{len(vals)}d", *vals)
        return self

    def string(self, s: str) -> "Cdr":
        e = s.encode("utf-8")
        self._align(4)
        self.b += _U32.pack(len(e) + 1)
        self.b += e
        self.b.append(0)
        return self

    def time(self, ns: int) -> "Cdr":
        sec, nsec = divmod(int(ns), 1_000_000_000)
        return self.i32(sec).u32(nsec)

    def header(self, ns: int, frame_id: str) -> "Cdr":
        return self.time(ns).string(frame_id)

    def bytes(self) -> bytes:
        return bytes(self.b)


# ------------------------------------------------------------------------------------------- the message payloads
def compressed_video(ns: int, frame_id: str, data, fmt: str) -> bytes:
    """``foxglove_msgs/msg/CompressedVideo``. The (large) frame is appended, not copied twice."""
    c = Cdr().time(ns).string(frame_id)
    c._align(4)
    c.b += _U32.pack(len(data))
    c.b += data
    c.string(fmt)
    return bytes(c.b)


def camera_info(ns: int, frame_id: str, width: int, height: int, model: str, d, fx, fy, cx, cy) -> bytes:
    c = Cdr().header(ns, frame_id).u32(height).u32(width).string(model).f64s(list(d), seq=True)
    c.f64s([fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0])
    c.f64s([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    c.f64s([fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0])
    c.u32(0).u32(0)
    c.u32(0).u32(0).u32(0).u32(0).bool(False)
    return c.bytes()


def frame_info(ns: int, frame_id: str, frame_number: int, exposure_us: int, readout_us: int, rolling: bool,
               centered: bool, locked: bool, device_sof_ns: int) -> bytes:
    return (Cdr().header(ns, frame_id).u32(frame_number).u32(exposure_us).u32(readout_us).bool(rolling)
            .bool(centered).bool(locked).u64(device_sof_ns).bytes())


def magnetic_field(ns: int, frame_id: str, x: float, y: float, z: float) -> bytes:
    return Cdr().header(ns, frame_id).f64s([x, y, z]).f64s([0.0] * 9).bytes()


def tf_message(transforms) -> bytes:
    """``tf2_msgs/msg/TFMessage``: [(ns, parent, child, (tx, ty, tz), (qx, qy, qz, qw))]."""
    c = Cdr().u32(len(transforms))
    for ns, parent, child, t, q in transforms:
        c.header(ns, parent).string(child).f64s(list(t)).f64s(list(q))
    return c.bytes()


class ImuEncoder:
    """``sensor_msgs/msg/Imu`` payloads of one frame id. The layout is fixed for a frame id, so a block of samples
    is packed at once (numpy) - the same bytes as encoding each with ``Cdr``."""

    def __init__(self, frame_id: str, gyro_cov, accel_cov):
        e = frame_id.encode("utf-8") + b"\x00"
        self.str_len = len(e)
        self.str_bytes = e
        end = 12 + len(e)                         # body offset after the frame id
        self.q_off = end + (-end) % 8             # orientation, 8-aligned (body offsets)
        self.gyro_cov = [float(v) for v in gyro_cov]
        self.accel_cov = [float(v) for v in accel_cov]
        self.size = 4 + self.q_off + 296

    def _dtype(self):
        import numpy as np  # noqa: PLC0415

        q = 4 + self.q_off
        names = ["hdr", "sec", "nsec", "slen", "str", "quat", "qcov", "gyro", "gcov", "acc", "acov"]
        formats = [("u1", (4,)), "<i4", "<u4", "<u4", ("u1", (self.str_len,)), ("<f8", (4,)), ("<f8", (9,)),
                   ("<f8", (3,)), ("<f8", (9,)), ("<f8", (3,)), ("<f8", (9,))]
        offsets = [0, 4, 8, 12, 16, q, q + 32, q + 104, q + 128, q + 200, q + 224]
        return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": self.size})

    def many(self, ns, gyro, accel) -> list[bytes]:
        """Payloads for arrays of times (int64, >= 0), gyro (n, 3) and accel (n, 3)."""
        import numpy as np  # noqa: PLC0415

        n = len(ns)
        if n == 0:
            return []
        ns = np.asarray(ns, dtype=np.int64)
        sec = ns // 1_000_000_000
        rec = np.zeros(n, dtype=self._dtype())
        rec["hdr"] = np.frombuffer(CDR_HEADER, np.uint8)
        rec["sec"] = sec
        rec["nsec"] = ns - sec * 1_000_000_000
        rec["slen"] = self.str_len
        rec["str"] = np.frombuffer(self.str_bytes, np.uint8)
        rec["quat"] = (0.0, 0.0, 0.0, 1.0)
        rec["qcov"] = [-1.0] + [0.0] * 8
        rec["gyro"] = np.asarray(gyro, dtype=np.float64)
        rec["gcov"] = self.gyro_cov
        rec["acc"] = np.asarray(accel, dtype=np.float64)
        rec["acov"] = self.accel_cov
        raw = rec.tobytes()
        s = self.size
        return [raw[i:i + s] for i in range(0, n * s, s)]

    def one(self, ns: int, gyro, accel) -> bytes:
        """The same payload with the generic encoder (the tests compare the two)."""
        c = Cdr().header(ns, self.str_bytes[:-1].decode("utf-8"))
        c.f64s([0.0, 0.0, 0.0, 1.0]).f64s([-1.0] + [0.0] * 8)
        c.f64s([float(v) for v in gyro]).f64s(self.gyro_cov)
        c.f64s([float(v) for v in accel]).f64s(self.accel_cov)
        return c.bytes()


# ------------------------------------------------------------------------------------------- canonical JSON / math
def js_number(x) -> str:
    """A number as JavaScript's ``Number.prototype.toString`` writes it (``JSON.stringify``)."""
    if isinstance(x, bool):
        raise TypeError("a boolean is not a number")
    if isinstance(x, int):
        x = float(x) if abs(x) >= 2 ** 53 else x
        if isinstance(x, int):
            return str(x)
    x = float(x)
    if not math.isfinite(x):
        return "null"
    if x == 0:
        return "0"
    r = repr(x)
    neg = r.startswith("-")
    if neg:
        r = r[1:]
    if "e" in r:
        mant, exp = r.split("e")
        exp = int(exp)
    else:
        mant, exp = r, 0
    if "." in mant:
        ip, fp = mant.split(".")
    else:
        ip, fp = mant, ""
    digits = (ip + fp).lstrip("0")
    lead = len(ip + fp) - len((ip + fp).lstrip("0"))
    n = len(ip) + exp - lead          # position of the decimal point relative to the digits
    digits = digits.rstrip("0") or "0"
    k = len(digits)
    if k <= n <= 21:
        s = digits + "0" * (n - k)
    elif 0 < n <= 21:
        s = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        s = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        es = ("+" if e >= 0 else "-") + str(abs(e))
        s = (digits + "e" + es) if k == 1 else (digits[0] + "." + digits[1:] + "e" + es)
    return ("-" if neg else "") + s


_ESC = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def js_string(s: str) -> str:
    out = ['"']
    for ch in s:
        e = _ESC.get(ch)
        if e is not None:
            out.append(e)
        elif ord(ch) < 0x20 or 0xD800 <= ord(ch) <= 0xDFFF:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def canonical_json(v) -> str:
    """``JSON.stringify(v)`` of a value made of dicts (key order kept), lists, strings, numbers, booleans, None."""
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return js_number(v)
    if isinstance(v, str):
        return js_string(v)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(canonical_json(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(js_string(str(k)) + ":" + canonical_json(x) for k, x in v.items()) + "}"
    raise TypeError(f"not JSON: {type(v).__name__}")


def quaternion(R) -> tuple[float, float, float, float]:
    """(x, y, z, w) of a rotation matrix, by the exact operations of ``docs/mcap.md`` 3.6."""
    m00, m01, m02 = float(R[0][0]), float(R[0][1]), float(R[0][2])
    m10, m11, m12 = float(R[1][0]), float(R[1][1]), float(R[1][2])
    m20, m21, m22 = float(R[2][0]), float(R[2][1]), float(R[2][2])
    tr = (m00 + m11) + m22
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * S, (m21 - m12) / S, (m02 - m20) / S, (m10 - m01) / S
    elif m00 > m11 and m00 > m22:
        S = math.sqrt(((1.0 + m00) - m11) - m22) * 2
        w, x, y, z = (m21 - m12) / S, 0.25 * S, (m01 + m10) / S, (m02 + m20) / S
    elif m11 > m22:
        S = math.sqrt(((1.0 + m11) - m00) - m22) * 2
        w, x, y, z = (m02 - m20) / S, (m01 + m10) / S, 0.25 * S, (m12 + m21) / S
    else:
        S = math.sqrt(((1.0 + m22) - m00) - m11) * 2
        w, x, y, z = (m10 - m01) / S, (m02 + m20) / S, (m12 + m21) / S, 0.25 * S
    n = math.sqrt(((x * x + y * y) + z * z) + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    return x, y, z, w


def rigid_inverse(T):
    """The inverse of a rigid 4x4 (rows 0-2 used) by the exact operations of ``docs/mcap.md`` 3.6."""
    R = [[float(T[i][j]) for j in range(3)] for i in range(3)]
    t = [float(T[i][3]) for i in range(3)]
    Ri = [[R[j][i] for j in range(3)] for i in range(3)]
    ti = [-((R[0][i] * t[0] + R[1][i] * t[1]) + R[2][i] * t[2]) for i in range(3)]
    return [Ri[0] + [ti[0]], Ri[1] + [ti[1]], Ri[2] + [ti[2]], [0.0, 0.0, 0.0, 1.0]]
