# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Panoculon Labs. Part of the Trinet toolkit.
"""A strict MCAP reader for the tests, written from the MCAP specification (https://mcap.dev/spec) and
``docs/mcap.md`` - not from ``trinet_tools.mcap_writer``: every record parsed, every CRC and index checked, the
ROS 2 CDR payloads of Trinet's messages decoded."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field

MAGIC = b"\x89MCAP0\r\n"


class Bad(AssertionError):
    pass


class R:
    def __init__(self, b: bytes, o: int = 0, end: int | None = None):
        self.b, self.o, self.end = b, o, len(b) if end is None else end

    def take(self, n: int) -> bytes:
        if self.o + n > self.end:
            raise Bad(f"read past the end ({self.o} + {n} > {self.end})")
        v = self.b[self.o:self.o + n]
        self.o += n
        return v

    def u8(self):
        return self.take(1)[0]

    def u16(self):
        return struct.unpack("<H", self.take(2))[0]

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def s(self) -> str:
        return self.take(self.u32()).decode("utf-8")

    def smap(self) -> dict:
        n = self.u32()
        r = R(self.b, self.o, self.o + n)
        out = {}
        keys = []
        while r.o < r.end:
            k = r.s()
            out[k] = r.s()
            keys.append(k.encode())
        self.o += n
        if keys != sorted(keys):
            raise Bad(f"map keys not in byte order: {keys}")
        return out


@dataclass
class Mcap:
    header: tuple
    metadata: list = field(default_factory=list)          # [(offset, length, name, map)]
    schemas: dict = field(default_factory=dict)            # id -> (name, encoding, data)
    channels: dict = field(default_factory=dict)           # id -> (schema id, topic, encoding, map)
    messages: list = field(default_factory=list)           # [(channel, seq, log, pub, payload)] in file order
    chunks: list = field(default_factory=list)             # [dict]
    stats: dict = field(default_factory=dict)
    order: list = field(default_factory=list)              # data-section opcodes in order (chunks as 6)

    def topic(self, cid: int) -> str:
        return self.channels[cid][1]

    def by_topic(self, topic: str) -> list:
        ids = {c for c, ch in self.channels.items() if ch[1] == topic}
        return [m for m in self.messages if m[0] in ids]

    def meta(self, name: str) -> dict:
        found = [m for (_o, _n, nm, m) in self.metadata if nm == name]
        if len(found) != 1:
            raise KeyError(name)
        return found[0]


def read(b: bytes) -> Mcap:
    if not (b.startswith(MAGIC) and b.endswith(MAGIC)):
        raise Bad("magic")
    r = R(b, 8, len(b) - 8)

    def rec():
        start = r.o
        op = r.u8()
        n = r.u64()
        return op, start, R(b, r.o, r.o + n), r.take(n)

    op, _s, h, _ = rec()
    if op != 0x01:
        raise Bad("no header first")
    out = Mcap(header=(h.s(), h.s()))
    data_end = None
    while True:
        op, start, x, body = rec()
        out.order.append(op)
        if op == 0x0C:
            name = x.s()
            out.metadata.append((start, r.o - start, name, x.smap()))
        elif op == 0x03:
            sid = x.u16()
            out.schemas[sid] = (x.s(), x.s(), x.take(x.u32()))
        elif op == 0x04:
            cid = x.u16()
            sid = x.u16()
            out.channels[cid] = (sid, x.s(), x.s(), x.smap())
            if sid not in out.schemas:
                raise Bad(f"channel {cid} before its schema")
        elif op == 0x06:
            c = {"start": start, "length": r.o - start, "t0": x.u64(), "t1": x.u64(), "usize": x.u64()}
            crc = x.u32()
            c["compression"] = x.s()
            n = x.u64()
            recs = x.take(n)
            if x.o != x.end or n != c["usize"]:
                raise Bad("chunk length")
            if c["compression"] != "":
                raise Bad("compressed chunk")
            if zlib.crc32(recs) != crc:
                raise Bad("chunk CRC")
            rr = R(recs)
            idx = {}
            times = []
            while rr.o < rr.end:
                ro = rr.o
                rop = rr.u8()
                rn = rr.u64()
                y = R(recs, rr.o, rr.o + rn)
                rr.take(rn)
                if rop != 0x05:
                    raise Bad(f"record {rop:#x} inside a chunk")
                ch, seq, lt, pt = y.u16(), y.u32(), y.u64(), y.u64()
                if ch not in out.channels:
                    raise Bad("message before its channel")
                out.messages.append((ch, seq, lt, pt, recs[y.o:y.end]))
                idx.setdefault(ch, []).append((lt, ro))
                times.append(lt)
            if (min(times), max(times)) != (c["t0"], c["t1"]):
                raise Bad("chunk times")
            c["index"] = idx
            c["mi"] = {}
            out.chunks.append(c)
            # message indexes follow
            mi_start = r.o
            while True:
                save = r.o
                nop = b[r.o]
                if nop != 0x07:
                    break
                op2, s2, y, _ = rec()
                ch = y.u16()
                n = y.u32()
                ents = [(y.u64(), y.u64()) for _ in range(n // 16)]
                if ents != idx.get(ch):
                    raise Bad(f"message index of channel {ch}")
                c["mi"][ch] = s2
                del save
            if sorted(c["mi"]) != sorted(idx) or list(c["mi"]) != sorted(c["mi"]):
                raise Bad("message indexes missing or out of order")
            c["mi_len"] = r.o - mi_start
        elif op == 0x0F:
            data_end = (start, x.u32())
            break
        else:
            raise Bad(f"unexpected record {op:#x} in the data section")
    if zlib.crc32(b[:data_end[0]]) != data_end[1]:
        raise Bad("data section CRC")
    summary_start = r.o
    # footer
    foot = len(b) - 8 - 29
    fr = R(b, foot)
    if fr.u8() != 0x02 or fr.u64() != 20:
        raise Bad("footer")
    s_start, so_start, s_crc = fr.u64(), fr.u64(), fr.u32()
    if s_start != summary_start:
        raise Bad("summary start")
    if zlib.crc32(b[s_start:foot + 1 + 8 + 16]) != s_crc:
        raise Bad("summary CRC")
    # summary records
    sr = R(b, s_start, so_start)
    groups = []
    summ = {"schemas": [], "channels": [], "chunk_index": [], "metadata_index": []}
    while sr.o < sr.end:
        start = sr.o
        op = sr.u8()
        n = sr.u64()
        x = R(b, sr.o, sr.o + n)
        raw = b[start:sr.o + n]
        sr.take(n)
        if not groups or groups[-1][0] != op:
            groups.append([op, start, 0])
        groups[-1][2] = sr.o - groups[-1][1]
        if op == 0x03:
            summ["schemas"].append(raw)
        elif op == 0x04:
            summ["channels"].append(raw)
        elif op == 0x0B:
            st = {"messages": x.u64(), "schemas": x.u16(), "channels": x.u32(), "attachments": x.u32(),
                  "metadata": x.u32(), "chunks": x.u32(), "t0": x.u64(), "t1": x.u64()}
            n = x.u32()
            st["counts"] = [(x.u16(), x.u64()) for _ in range(n // 10)]
            out.stats = st
        elif op == 0x08:
            ci = {"t0": x.u64(), "t1": x.u64(), "start": x.u64(), "length": x.u64()}
            n = x.u32()
            ci["mi"] = dict((x.u16(), x.u64()) for _ in range(n // 10))
            ci["mi_len"], ci["compression"], ci["csize"], ci["usize"] = x.u64(), x.s(), x.u64(), x.u64()
            summ["chunk_index"].append(ci)
        elif op == 0x0D:
            summ["metadata_index"].append((x.u64(), x.u64(), x.s()))
        else:
            raise Bad(f"unexpected summary record {op:#x}")
    offs = []
    sr = R(b, so_start, foot)
    while sr.o < sr.end:
        if sr.u8() != 0x0E or sr.u64() != 17:
            raise Bad("summary offset record")
        offs.append([sr.u8(), sr.u64(), sr.u64()])
    if offs != groups:
        raise Bad(f"summary offsets {offs} != groups {groups}")
    # the summary repeats the data section and indexes it exactly
    data_schemas = [record_bytes(b, s) for s in _starts(b, 0x03, s_start)]
    if summ["schemas"] != data_schemas:
        raise Bad("summary schemas")
    if summ["channels"] != [record_bytes(b, s) for s in _starts(b, 0x04, s_start)]:
        raise Bad("summary channels")
    if [(m[0], m[1], m[2]) for m in out.metadata] != summ["metadata_index"]:
        raise Bad("metadata index")
    if len(summ["chunk_index"]) != len(out.chunks):
        raise Bad("chunk index count")
    for c, ci in zip(out.chunks, summ["chunk_index"]):
        if (ci["t0"], ci["t1"], ci["start"], ci["length"], ci["mi"], ci["mi_len"], ci["compression"], ci["csize"],
                ci["usize"]) != (c["t0"], c["t1"], c["start"], c["length"], c["mi"], c["mi_len"], "", c["usize"],
                                 c["usize"]):
            raise Bad("chunk index")
    counts = {}
    for m in out.messages:
        counts[m[0]] = counts.get(m[0], 0) + 1
    st = out.stats
    if (st["messages"], st["schemas"], st["channels"], st["attachments"], st["metadata"], st["chunks"]) != \
            (len(out.messages), len(out.schemas), len(out.channels), 0, len(out.metadata), len(out.chunks)):
        raise Bad("statistics counts")
    if st["counts"] != sorted(counts.items()):
        raise Bad("statistics channel counts")
    if out.messages and (st["t0"], st["t1"]) != (min(m[2] for m in out.messages), max(m[2] for m in out.messages)):
        raise Bad("statistics times")
    return out


_data_records: dict = {}


def _starts(b: bytes, op: int, end: int) -> list[int]:
    """Offsets of the top-level data-section records of one opcode."""
    o = 8
    found = []
    while o < end:
        rop = b[o]
        (n,) = struct.unpack_from("<Q", b, o + 1)
        if rop == op:
            found.append(o)
        if rop == 0x0F:
            break
        o += 9 + n
    return found


def record_bytes(b: bytes, start: int) -> bytes:
    (n,) = struct.unpack_from("<Q", b, start + 1)
    return b[start:start + 9 + n]


# --------------------------------------------------------------------------------------------- CDR decoding
class Cdr:
    def __init__(self, b: bytes):
        if b[:4] != b"\x00\x01\x00\x00":
            raise Bad("CDR header")
        self.b, self.o = b, 4

    def al(self, n):
        pad = (-(self.o - 4)) % n
        if any(self.b[self.o:self.o + pad]):
            raise Bad("non-zero padding")
        self.o += pad

    def f(self, fmt, size):
        self.al(size)
        v = struct.unpack_from("<" + fmt, self.b, self.o)[0]
        self.o += size
        return v

    def i32(self):
        return self.f("i", 4)

    def u32(self):
        return self.f("I", 4)

    def u64(self):
        return self.f("Q", 8)

    def f64(self):
        return self.f("d", 8)

    def boo(self):
        v = self.b[self.o]
        if v not in (0, 1):
            raise Bad("bool")
        self.o += 1
        return bool(v)

    def s(self):
        n = self.u32()
        v = self.b[self.o:self.o + n]
        if not n or v[-1] != 0:
            raise Bad("string terminator")
        self.o += n
        return v[:-1].decode()

    def f64s(self, n=None):
        if n is None:
            n = self.u32()
        return [self.f64() for _ in range(n)]

    def time(self):
        sec = self.i32()
        ns = self.u32()
        return sec * 1_000_000_000 + ns

    def end(self):
        if self.o != len(self.b):
            raise Bad(f"{len(self.b) - self.o} bytes left over")


def video(p):
    c = Cdr(p)
    t, fid = c.time(), c.s()
    n = c.u32()
    data = c.b[c.o:c.o + n]
    c.o += n
    fmt = c.s()
    c.end()
    return {"t": t, "frame_id": fid, "data": data, "format": fmt}


def camera_info(p):
    c = Cdr(p)
    out = {"t": c.time(), "frame_id": c.s(), "height": c.u32(), "width": c.u32(), "model": c.s(), "d": c.f64s(),
           "k": c.f64s(9), "r": c.f64s(9), "p": c.f64s(12), "binning": (c.u32(), c.u32()),
           "roi": (c.u32(), c.u32(), c.u32(), c.u32(), c.boo())}
    c.end()
    return out


def frame_info(p):
    c = Cdr(p)
    out = {"t": c.time(), "frame_id": c.s(), "frame_number": c.u32(), "exposure_us": c.u32(),
           "readout_time_us": c.u32(), "rolling": c.boo(), "centered": c.boo(), "locked": c.boo(),
           "device_sof_ns": c.u64()}
    c.end()
    return out


def imu(p):
    c = Cdr(p)
    out = {"t": c.time(), "frame_id": c.s(), "q": c.f64s(4), "qcov": c.f64s(9), "gyro": c.f64s(3),
           "gcov": c.f64s(9), "acc": c.f64s(3), "acov": c.f64s(9)}
    c.end()
    return out


def mag(p):
    c = Cdr(p)
    out = {"t": c.time(), "frame_id": c.s(), "m": c.f64s(3), "cov": c.f64s(9)}
    c.end()
    return out


def tf(p):
    c = Cdr(p)
    out = []
    for _ in range(c.u32()):
        out.append({"t": c.time(), "parent": c.s(), "child": c.s(), "t_xyz": c.f64s(3), "q_xyzw": c.f64s(4)})
    c.end()
    return out
