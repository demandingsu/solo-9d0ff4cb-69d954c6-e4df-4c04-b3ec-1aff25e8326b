"""录音档案拆分 / 还原核心（纯标准库、全流式）。

工作流
------
1. ``split_wav`` 接收一块 ``fmt `` 与一块 ``data`` 的 16 位 PCM RIFF/WAVE
   （允许夹带 LIST/INFO、自定义备注等其它块），产出：

   - ``preview.wav``：只含 ``fmt `` 与 ``data`` 两块的规范试听 WAV，
     两块的原始字节（块头、长度字段、载荷、填充）与原档完全一致；
   - ``archive.rarc``：RARC1 留档容器，**不含任何采样数据**。它按原档块顺序
     保存“块清单”：fmt/data 为引用记录（还原时从试听件取字节），
     其余块（场记、设备备注等）连同块头逐字节保存，尾部杂散字节也保存。

   拆分时可选填若干**静音帧区间**（从 0 起算、左闭右开，允许多段、乱序、
   重叠，服务端会归一化）：试听 WAV 仍只含 fmt 与 data、格式与总帧数不变，
   区间内各声道采样归零，其余帧保持原值。此时留档追加一条
   ``KIND_MUTE_SPANS`` 记录，保存归一化区间表（varint 差值编码）、
   非静音段 SHA-256，以及被静音区间的**原始采样**（按区间顺序），
   供还原时合回原档。

2. ``restore_files`` 读回试听 WAV 与留档容器，先做结构与摘要校验
   （魔数、块越界、记录区摘要、fmt/data 原始块 SHA-256），再按原顺序重组，
   最后用整档 SHA-256 确认与原档逐字节相同。
   对带静音区间的留档，还会校验：试听件静音段必须全为零
   （``PREVIEW_MUTE_NONZERO``）、非静音段逐字节摘要必须与留档一致
   （``PREVIEW_UNMUTED_CHANGED``），随后把留档中保存的原始采样合回静音段。
   不含静音记录的既有 RARC1 留档与试听件沿原路径照常还原。

内存约束：所有文件复制/哈希都以 :data:`BLOCK` 小块进行，128 MiB 采样
（即便其中 64 MiB 被静音）不会被整体读入进程内存。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional

# ---------------------------------------------------------------- 常量

RIFF_MAGIC = b"RIFF"
WAVE_MAGIC = b"WAVE"
FMT_ID = b"fmt "
DATA_ID = b"data"

#: 留档容器魔数（8 字节）。选错文件（例如把试听 WAV 当留档）会报魔数错误。
ARCHIVE_MAGIC = b"RARCARC1"
ARCHIVE_VERSION = 1

#: 记录类型
KIND_FMT_REF = 1      # fmt 块：字节在试听 WAV 中
KIND_DATA_REF = 2     # data 块：字节在试听 WAV 中（采样数据不进留档）
KIND_RAW_CHUNK = 3    # 其它 RIFF 块：整条原始块保存在留档中
KIND_TRAILER = 4      # RIFF 信封之外的尾部字节（为保证逐字节还原而保存）
KIND_MUTE_SPANS = 5   # 静音区间：区间表 + 非静音段摘要 + 被静音的原始采样

#: KIND_MUTE_SPANS 记录内容布局（小端）：
#:   u32 span_count    归一化后的区间数（有序、互不重叠）
#:   u32 spans_len     区间表字节数
#:   spans_len 字节    区间表：每段 = varint(起帧 - 上一段止帧) + varint(段长帧数)
#:   32 字节           非静音段 SHA-256（data 载荷中未被静音的字节按序拼接的摘要）
#:   其余字节          被静音区间的原始采样，按区间顺序拼接（还原时合回原档）
MUTE_PREFIX_FIXED = 8 + 32  # span_count/spans_len 两个 u32 + 非静音段摘要

#: 防御性上限：留档中静音区间表的最大条数 / 最大字节数（正常拆分远小于此）。
MAX_MUTE_SPAN_COUNT = 200_000
MAX_MUTE_SPANS_BYTES = 8 * 1024 * 1024

#: 网页单次提交的静音区间段数上限（归一化前）。
MUTE_SPAN_INPUT_LIMIT = 20_000

#: 固定头部结构（小端，无对齐填充）。字段顺序见 HEADER_FIELDS。
HEADER_FORMAT = (
    "<8sHHIQ"          # magic, version, header_size, flags, original_size
    "III"              # riff_size, fmt_size, data_size
    "HH"               # audio_format, channels
    "II"               # sample_rate, byte_rate
    "HH"               # block_align, bits_per_sample
    "32s32s32s32s"     # sha_fmt_raw, sha_data_raw, sha_original, sha_records
    "I"                # record_count
    "128s"             # original_name (UTF-8, NUL 填充)
)
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 312

HEADER_FIELDS = (
    "magic", "version", "header_size", "flags", "original_size",
    "riff_size", "fmt_size", "data_size",
    "audio_format", "channels", "sample_rate", "byte_rate",
    "block_align", "bits_per_sample",
    "sha_fmt_raw", "sha_data_raw", "sha_original", "sha_records",
    "record_count", "original_name",
)

RECORD_HEADER = struct.Struct("<BBI")  # kind, reserved/flags, blob_len
RECORD_HEADER_SIZE = RECORD_HEADER.size  # 6

#: 流式复制 / 哈希块大小（256 KiB）。
BLOCK = 256 * 1024

MAX_NAME_BYTES = 128


class WavError(Exception):
    """面向网页的可预期错误；``code`` 用于程序判断，``message`` 为中文原因。"""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


# ---------------------------------------------------------------- 小工具

def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(BLOCK)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sanitize_stem(name: str) -> str:
    """把原始文件名清理成可安全用于下载文件名的主干。"""
    stem = Path(name or "recording").stem
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", stem).strip().strip(".")
    return stem[:80] or "recording"


def _read_exact(fp: BinaryIO, n: int, code: str, message: str) -> bytes:
    """读满 n 字节；提前 EOF 时抛指定 WavError。"""
    chunks = []
    remaining = n
    while remaining > 0:
        buf = fp.read(remaining)
        if not buf:
            raise WavError(code, message)
        chunks.append(buf)
        remaining -= len(buf)
    return b"".join(chunks)


def _copy_through(
    src: BinaryIO,
    dst: Optional[BinaryIO],
    length: int,
    hasher: Optional["hashlib._Hash"] = None,
    hasher2: Optional["hashlib._Hash"] = None,
) -> None:
    """从 src 复制恰好 length 字节到 dst（可为 None），并可选喂给一/两个 hasher。"""
    remaining = length
    while remaining > 0:
        buf = src.read(min(BLOCK, remaining))
        if not buf:
            raise WavError(
                "CHUNK_OUT_OF_BOUNDS",
                "块越界：读取块内容时遇到文件结束，声明长度超出了实际文件（文件已截断或长度字段损坏）。",
            )
        if dst is not None:
            dst.write(buf)
        if hasher is not None:
            hasher.update(buf)
        if hasher2 is not None:
            hasher2.update(buf)
        remaining -= len(buf)


def _drain(fp: BinaryIO, length: int, hasher: "hashlib._Hash") -> None:
    """跳过（并哈希）length 字节。"""
    _copy_through(fp, None, length, hasher)


_ZERO_BLOCK = b"\0" * BLOCK


def _write_zeros(dst: BinaryIO, length: int) -> None:
    """向 dst 写入 length 个零字节（复用预分配的零块，不额外占内存）。"""
    remaining = length
    while remaining > 0:
        n = min(BLOCK, remaining)
        dst.write(_ZERO_BLOCK[:n])
        remaining -= n


# ---------------------------------------------------------------- WAV 解析

@dataclass
class Chunk:
    index: int
    cid: bytes
    offset: int          # 块起始偏移（chunk id 处）
    size: int             # 声明的载荷字节数
    pad: int              # 奇数载荷的填充字节（0/1）
    raw_len: int          # 整条原始块长度 = 8 + size + pad
    raw_sha: bytes        # 整条原始块（含块头与填充）的 SHA-256
    payload_offset: int


@dataclass
class WavInfo:
    path: str
    file_size: int
    riff_size: int
    riff_end: int
    chunks: list[Chunk]
    full_sha: bytes
    trailing_len: int
    fmt: Optional[Chunk] = None
    data: Optional[Chunk] = None
    fmt_params: dict = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.fmt_params is None:
            self.fmt_params = {}


def analyze_wav(path: str | os.PathLike) -> WavInfo:
    """单遍顺序扫描 WAV，校验魔数与块边界并计算各摘要。

    不把任何块整体读入内存；fmt 参数从 fmt 块前 40 字节中解出。
    """
    path = os.fspath(path)
    try:
        file_size = os.path.getsize(path)
    except OSError as exc:
        raise WavError("FILE_UNREADABLE", f"无法读取上传的录音文件：{exc}") from exc

    h_full = hashlib.sha256()
    chunks: list[Chunk] = []
    fmt_chunk: Optional[Chunk] = None
    data_chunk: Optional[Chunk] = None
    fmt_params: dict = {}

    with open(path, "rb") as f:
        head = _read_exact(
            f, 12, "BAD_MAGIC",
            "文件不足 12 字节，连 RIFF/WAVE 头部都不完整，不是有效的 WAV 录音。",
        )
        h_full.update(head)

        if head[:4] != RIFF_MAGIC:
            raise WavError(
                "NOT_RIFF_MAGIC",
                "魔数错误：文件开头 4 字节不是 “RIFF”，无法按 RIFF/WAVE 录音处理。"
                "请确认上传的是本流程接收的 16 位 PCM WAV 文件，而不是改名的其它文件。",
            )
        riff_size = struct.unpack_from("<I", head, 4)[0]
        if head[8:12] != WAVE_MAGIC:
            raise WavError(
                "NOT_WAVE_MAGIC",
                "魔数错误：“RIFF” 之后的格式标识不是 “WAVE”，不是 WAVE 录音文件。",
            )

        riff_end = 8 + riff_size
        if riff_end > file_size:
            raise WavError(
                "RIFF_OUT_OF_BOUNDS",
                f"块越界/文件截断：RIFF 长度字段声明录音应结束于偏移 {riff_end}（RIFF 长度 "
                f"{riff_size} 字节），但文件实际只有 {file_size} 字节。录音未传完整或头部长度被损坏，"
                "本次无法拆分。",
            )

        offset = 12
        index = 0
        while offset < riff_end:
            index += 1
            hdr = _read_exact(
                f, 8, "CHUNK_OUT_OF_BOUNDS",
                f"块越界：读取第 {index} 个块的 8 字节块头时文件已结束"
                f"（RIFF 范围结束于偏移 {riff_end}），文件已截断。",
            )
            h_full.update(hdr)

            cid = hdr[:4]
            size = struct.unpack_from("<I", hdr, 4)[0]
            pad = size & 1
            raw_len = 8 + size + pad
            end = offset + raw_len
            if end > riff_end:
                label = cid.decode("latin-1", "replace").strip() or "(不可见)"
                raise WavError(
                    "CHUNK_OUT_OF_BOUNDS",
                    f"块越界：第 {index} 个块 “{label}” 声明载荷 {size} 字节，"
                    f"加上块头与填充后结束于偏移 {end}，超出 RIFF 范围（结束于 {riff_end}）。"
                    "该块长度字段损坏或录音被截断，本次无法处理。",
                )

            h_raw = hashlib.sha256()
            h_raw.update(hdr)

            fmt_prefix = b""
            remaining = size
            while remaining > 0:
                buf = f.read(min(BLOCK, remaining))
                if not buf:
                    raise WavError(
                        "CHUNK_OUT_OF_BOUNDS",
                        f"块越界：块 “{cid.decode('latin-1', 'replace')}” 的载荷读取中途遇到文件结束，"
                        "文件已截断。",
                    )
                h_full.update(buf)
                h_raw.update(buf)
                if cid == FMT_ID and len(fmt_prefix) < 40:
                    fmt_prefix += buf[: 40 - len(fmt_prefix)]
                remaining -= len(buf)

            if pad:
                pad_byte = _read_exact(
                    f, 1, "CHUNK_OUT_OF_BOUNDS",
                    f"块越界：块 “{cid.decode('latin-1', 'replace')}” 的奇数字节填充缺失。",
                )
                h_full.update(pad_byte)
                h_raw.update(pad_byte)

            if cid == FMT_ID:
                if size < 16:
                    raise WavError(
                        "BAD_FMT",
                        f"fmt 块长度只有 {size} 字节，少于 16 字节 PCM 基础参数，无法识别录音格式。",
                    )
                (
                    audio_format,
                    channels,
                    sample_rate,
                    byte_rate,
                    block_align,
                    bits_per_sample,
                ) = struct.unpack_from("<HHIIHH", fmt_prefix, 0)
                fmt_params = {
                    "audio_format": audio_format,
                    "channels": channels,
                    "sample_rate": sample_rate,
                    "byte_rate": byte_rate,
                    "block_align": block_align,
                    "bits_per_sample": bits_per_sample,
                }

            chunk = Chunk(
                index=index,
                cid=cid,
                offset=offset,
                size=size,
                pad=pad,
                raw_len=raw_len,
                raw_sha=h_raw.digest(),
                payload_offset=offset + 8,
            )
            chunks.append(chunk)

            if cid == FMT_ID:
                if fmt_chunk is not None:
                    raise WavError(
                        "MULTIPLE_FMT",
                        "发现多个 fmt 块：本流程要求 fmt 块恰好一块，请整理录音后再提交。",
                    )
                fmt_chunk = chunk
            elif cid == DATA_ID:
                if data_chunk is not None:
                    raise WavError(
                        "MULTIPLE_DATA",
                        "发现多个 data 块：本流程要求 data 块恰好一块，请先合并采样数据后再提交。",
                    )
                data_chunk = chunk

            offset = end

        # RIFF 信封之后若有尾部杂散字节，也计入整档摘要并作为 TRAILER 记录保存，
        # 以保证重组结果与原档逐字节一致。
        trailing_len = file_size - riff_end
        if trailing_len > 0:
            remaining = trailing_len
            while remaining > 0:
                buf = f.read(min(BLOCK, remaining))
                if not buf:
                    break
                h_full.update(buf)
                remaining -= len(buf)

    return WavInfo(
        path=path,
        file_size=file_size,
        riff_size=riff_size,
        riff_end=riff_end,
        chunks=chunks,
        full_sha=h_full.digest(),
        trailing_len=trailing_len,
        fmt=fmt_chunk,
        data=data_chunk,
        fmt_params=fmt_params,
    )


def require_pcm16(info: WavInfo) -> None:
    p = info.fmt_params
    tag = p.get("audio_format")
    bits = p.get("bits_per_sample")
    if tag != 1:
        raise WavError(
            "UNSUPPORTED_FORMAT",
            f"仅接收 16 位线性 PCM（fmt 的 wFormatTag=1）；该录音的格式标记为 {tag}"
            "（0xFFFE 为 extensible、3 为 IEEE float 等），请先转成 16 位 PCM WAV。",
        )
    if bits != 16:
        raise WavError(
            "UNSUPPORTED_FORMAT",
            f"仅接收 16 位 PCM；该录音 fmt 声明位深为 {bits} 位，请转换为 16 位后再拆分。",
        )


# ---------------------------------------------------------------- 静音区间

def normalize_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """把任意顺序、可重叠的 [start, end) 区间排序并合并（相邻也合并）。"""
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [list(ordered[0])]
    for s, e in ordered[1:]:
        last = merged[-1]
        if s <= last[1]:  # 重叠或首尾相接
            if e > last[1]:
                last[1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


#: 单段区间：起帧与止帧两个整数，中间可用 - – — ~ ～ , ， : ： 或空白分隔。
_SPAN_RE = re.compile(r"(-?\d+)\s*(?:[-–—~～,，:：]|\s)\s*(-?\d+)")


def parse_mute_intervals(text: str, total_frames: int) -> list[tuple[int, int]]:
    """解析网页填写的静音帧区间文本，返回归一化后的 [(起帧, 止帧), ...]。

    每行（或每个分号分隔段）写一对整数 ``起帧-止帧``，左闭右开、从 0 起算；
    允许乱序与重叠。解析/校验失败抛 :class:`WavError`（网页展示中文原因）。
    """
    spans: list[tuple[int, int]] = []
    for seg in re.split(r"[;\n；]+", text):
        seg = seg.strip()
        if not seg:
            continue
        m = _SPAN_RE.fullmatch(seg)
        if m is None:
            raise WavError(
                "MUTE_INTERVAL_FORMAT",
                f"静音区间格式无法解析：「{seg}」。每段应写成「起帧-止帧」两个整数"
                "（也可用逗号或空格分隔），例如 48000-96000；起帧、止帧均为从 0 起算的帧号。",
            )
        start = int(m.group(1))
        end = int(m.group(2))
        if start >= end:
            raise WavError(
                "MUTE_INTERVAL_ORDER",
                f"静音区间起帧不小于止帧：「{seg}」（起帧 {start}，止帧 {end}）。"
                "左闭右开区间要求起帧严格小于止帧。",
            )
        if start < 0 or end > total_frames:
            raise WavError(
                "MUTE_INTERVAL_RANGE",
                f"静音区间越出有效范围：「{seg}」（起帧 {start}，止帧 {end}）。"
                f"本录音共 {total_frames} 帧，区间须满足 0 ≤ 起帧 < 止帧 ≤ {total_frames}。",
            )
        spans.append((start, end))
        if len(spans) > MUTE_SPAN_INPUT_LIMIT:
            raise WavError(
                "MUTE_INTERVAL_FORMAT",
                f"静音区间段数超过 {MUTE_SPAN_INPUT_LIMIT} 段上限，请合并后再提交。",
            )
    return normalize_spans(spans)


def _varint(value: int) -> bytes:
    """无符号 LEB128 编码。"""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _encode_spans(spans: list[tuple[int, int]]) -> bytes:
    """把归一化区间表编码为 varint 差值序列（起帧差值 + 段长）。"""
    out = bytearray()
    prev_end = 0
    for s, e in spans:
        out += _varint(s - prev_end)
        out += _varint(e - s)
        prev_end = e
    return bytes(out)


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    """从 buf[pos] 解码一个 LEB128 varint，返回 (值, 新 pos)。"""
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise WavError(
                "ARCHIVE_CORRUPT",
                "留档文件损坏：静音区间表在 varint 中途结束，内容不完整。",
            )
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift > 63:
            raise WavError(
                "ARCHIVE_CORRUPT",
                "留档文件损坏：静音区间表 varint 超长，内容异常。",
            )


def _decode_spans(buf: bytes, count: int) -> list[tuple[int, int]]:
    """解码 varint 差值区间表；长度不符视为留档损坏。"""
    spans: list[tuple[int, int]] = []
    pos = 0
    prev_end = 0
    for _ in range(count):
        gap, pos = _read_varint(buf, pos)
        length, pos = _read_varint(buf, pos)
        start = prev_end + gap
        end = start + length
        spans.append((start, end))
        prev_end = end
    if pos != len(buf):
        raise WavError(
            "ARCHIVE_CORRUPT",
            "留档文件损坏：静音区间表字节数与区间数不一致。",
        )
    return spans


# ---------------------------------------------------------------- 拆分

def _write_ref_record(a: BinaryIO, body_hash: "hashlib._Hash", kind: int) -> None:
    rec = RECORD_HEADER.pack(kind, 0, 0)
    a.write(rec)
    body_hash.update(rec)


def _write_raw_record(
    a: BinaryIO,
    body_hash: "hashlib._Hash",
    kind: int,
    src: BinaryIO,
    offset: int,
    length: int,
) -> None:
    rec = RECORD_HEADER.pack(kind, 0, length)
    a.write(rec)
    body_hash.update(rec)
    src.seek(offset)
    _copy_through(src, a, length, body_hash)


def _copy_with_mute(
    src: BinaryIO,
    dst: BinaryIO,
    length: int,
    byte_spans: list[tuple[int, int]],
    unmuted_hasher: "hashlib._Hash",
) -> None:
    """把 src 的 length 字节载荷复制到 dst，byte_spans 区间改写为零。

    ``byte_spans`` 为相对载荷起点、已排序且不重叠的字节区间。未被静音的
    字节原样复制并喂给 ``unmuted_hasher``（供还原时校验“非静音段未被改动”）；
    被静音的原始字节只跳过、不进入试听件（它们由留档的 MUTE 记录保存）。
    """
    pos = 0
    for ms, me in byte_spans:
        if ms > pos:
            _copy_through(src, dst, ms - pos, unmuted_hasher)
        _copy_through(src, None, me - ms)  # 原档静音段采样不进入试听件
        _write_zeros(dst, me - ms)
        pos = me
    if pos < length:
        _copy_through(src, dst, length - pos, unmuted_hasher)


def _write_mute_record(
    a: BinaryIO,
    body_hash: "hashlib._Hash",
    src: BinaryIO,
    payload_offset: int,
    byte_spans: list[tuple[int, int]],
    spans_encoded: bytes,
    sha_unmuted: bytes,
) -> None:
    """写入 KIND_MUTE_SPANS 记录：区间表 + 非静音段摘要 + 被静音的原始采样。

    原始采样从原档按区间 seek 流式复制，不整体进内存（64 MiB 静音也可承受）。
    """
    muted_total = sum(e - s for s, e in byte_spans)
    blob_len = MUTE_PREFIX_FIXED + len(spans_encoded) + muted_total
    rec = RECORD_HEADER.pack(KIND_MUTE_SPANS, 0, blob_len)
    a.write(rec)
    body_hash.update(rec)
    prefix = (
        struct.pack("<II", len(byte_spans), len(spans_encoded))
        + spans_encoded
        + sha_unmuted
    )
    a.write(prefix)
    body_hash.update(prefix)
    for ms, me in byte_spans:
        src.seek(payload_offset + ms)
        _copy_through(src, a, me - ms, body_hash)


def _chunk_role(cid: bytes) -> str:
    table = {
        FMT_ID: "格式块 fmt",
        DATA_ID: "采样数据块 data",
        b"LIST": "列表块 LIST（通常含场记/信息）",
        b"INFO": "信息块 INFO",
        b"fact": "事实块 fact",
        b"JUNK": "填充块 JUNK",
        b"PADS": "填充块 PADS",
        b"EQPT": "设备备注块 EQPT",
        b"NOTE": "备注块 NOTE",
    }
    return table.get(cid, f"备注/自定义块 {cid.decode('latin-1', 'replace').strip()}")


def split_wav(
    src_path: str | os.PathLike,
    original_filename: str,
    jobs_dir: str | os.PathLike,
    mute_text: Optional[str] = None,
) -> dict:
    """拆分原档，在 ``jobs_dir/<job_id>/`` 下生成 preview.wav 与 archive.rarc。

    ``mute_text`` 为网页填写的静音帧区间（每行一段 ``起帧-止帧``，左闭右开、
    从 0 起算，允许乱序重叠）；为空或 None 时不静音、照旧拆分。
    成功返回可直接序列化给网页的元信息字典；失败抛 :class:`WavError` 并清理目录。
    """
    info = analyze_wav(src_path)
    if info.fmt is None:
        raise WavError(
            "NO_FMT",
            "缺少 fmt 块：该 WAV 中没有 fmt 块，无法识别采样格式；本流程要求 fmt 与 data 各一块。",
        )
    if info.data is None:
        raise WavError(
            "NO_DATA",
            "缺少 data 块：该 WAV 中没有采样数据块；本流程要求 fmt 与 data 各一块。",
        )
    require_pcm16(info)

    fmt = info.fmt
    data = info.data
    params = info.fmt_params
    stem = sanitize_stem(original_filename)

    block_align = params.get("block_align") or 0
    total_frames = data.size // block_align if block_align else 0

    # ---- 静音帧区间：解析、校验、归一化，并换算成 data 载荷内的字节区间 ----
    spans: list[tuple[int, int]] = []
    if mute_text and mute_text.strip():
        if block_align <= 0:
            raise WavError(
                "BAD_FMT",
                "fmt 块的 block_align 为 0，无法按帧定位静音区间；该录音 fmt 参数异常。",
            )
        spans = parse_mute_intervals(mute_text, total_frames)
    byte_spans = [(s * block_align, e * block_align) for s, e in spans]
    spans_encoded = _encode_spans(spans) if spans else b""

    job_id = uuid.uuid4().hex
    job_dir = Path(jobs_dir) / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    preview_path = job_dir / "preview.wav"
    archive_path = job_dir / "archive.rarc"

    try:
        # ---- 试听 WAV：规范 RIFF/WAVE，仅 fmt + data；静音区间采样归零 ----
        preview_riff_size = 4 + fmt.raw_len + data.raw_len
        sha_unmuted: Optional[bytes] = None
        with open(src_path, "rb") as s, open(preview_path, "wb") as out:
            out.write(RIFF_MAGIC)
            out.write(struct.pack("<I", preview_riff_size))
            out.write(WAVE_MAGIC)
            s.seek(fmt.offset)
            _copy_through(s, out, fmt.raw_len)
            if byte_spans:
                h_unmuted = hashlib.sha256()
                out.write(DATA_ID)
                out.write(struct.pack("<I", data.size))
                s.seek(data.payload_offset)
                _copy_with_mute(s, out, data.size, byte_spans, h_unmuted)
                if data.pad:
                    pad_byte = _read_exact(
                        s, 1, "CHUNK_OUT_OF_BOUNDS",
                        "块越界：data 块的奇数字节填充缺失，文件已截断。",
                    )
                    out.write(pad_byte)
                sha_unmuted = h_unmuted.digest()
            else:
                s.seek(data.offset)
                _copy_through(s, out, data.raw_len)

        # ---- 留档容器：固定头占位 + 顺序记录（含可选的静音区间记录） ----
        name_field = original_filename.encode("utf-8")[:MAX_NAME_BYTES].ljust(
            MAX_NAME_BYTES, b"\0"
        )
        record_count = (
            len(info.chunks)
            + (1 if info.trailing_len else 0)
            + (1 if byte_spans else 0)
        )
        body_hash = hashlib.sha256()

        with open(archive_path, "wb") as a:
            a.write(b"\0" * HEADER_SIZE)  # 头部最后回填
            with open(src_path, "rb") as s:
                for ch in info.chunks:
                    if ch.cid == FMT_ID:
                        _write_ref_record(a, body_hash, KIND_FMT_REF)
                    elif ch.cid == DATA_ID:
                        _write_ref_record(a, body_hash, KIND_DATA_REF)
                        if byte_spans:
                            assert sha_unmuted is not None
                            _write_mute_record(
                                a, body_hash, s, data.payload_offset,
                                byte_spans, spans_encoded, sha_unmuted,
                            )
                    else:
                        _write_raw_record(
                            a, body_hash, KIND_RAW_CHUNK, s, ch.offset, ch.raw_len
                        )
                if info.trailing_len:
                    _write_raw_record(
                        a,
                        body_hash,
                        KIND_TRAILER,
                        s,
                        info.riff_end,
                        info.trailing_len,
                    )

            header = struct.pack(
                HEADER_FORMAT,
                ARCHIVE_MAGIC,
                ARCHIVE_VERSION,
                HEADER_SIZE,
                0,
                info.file_size,
                info.riff_size,
                fmt.size,
                data.size,
                params["audio_format"],
                params["channels"],
                params["sample_rate"],
                params["byte_rate"],
                params["block_align"],
                params["bits_per_sample"],
                fmt.raw_sha,
                data.raw_sha,
                info.full_sha,
                body_hash.digest(),
                record_count,
                name_field,
            )
            a.seek(0)
            a.write(header)

        duration = (
            data.size / params["byte_rate"] if params.get("byte_rate") else None
        )
        mute_meta = None
        if spans:
            mute_meta = {
                "span_count": len(spans),
                "spans": [[s, e] for s, e in spans],
                "muted_frames": sum(e - s for s, e in spans),
                "muted_bytes": sum((e - s) * block_align for s, e in spans),
                "total_frames": total_frames,
            }
        meta = {
            "job_id": job_id,
            "created_at": time.time(),
            "original_filename": original_filename,
            "stem": stem,
            "preview": {
                "file": "preview.wav",
                "download_name": f"{stem}-试听.wav",
                "size": preview_path.stat().st_size,
                "sha256": sha256_file(preview_path),
            },
            "archive": {
                "file": "archive.rarc",
                "download_name": f"{stem}-场记留档.rarc",
                "size": archive_path.stat().st_size,
                "sha256": sha256_file(archive_path),
            },
            "source": {
                "filename": original_filename,
                "size": info.file_size,
                "riff_size": info.riff_size,
                "sha256": info.full_sha.hex(),
            },
            "format": params,
            "duration_seconds": round(duration, 3) if duration is not None else None,
            "data_size": data.size,
            "total_frames": total_frames if block_align else None,
            "mute": mute_meta,
            "trailing_bytes": info.trailing_len,
            "chunks": [
                {
                    "index": ch.index,
                    "id": ch.cid.decode("latin-1", "replace"),
                    "size": ch.size,
                    "raw_length": ch.raw_len,
                    "role": _chunk_role(ch.cid),
                    "is_notes": ch.cid not in (FMT_ID, DATA_ID),
                }
                for ch in info.chunks
            ],
            "notes_chunk_count": sum(
                1 for ch in info.chunks if ch.cid not in (FMT_ID, DATA_ID)
            ),
        }
        (job_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return meta
    except WavError:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise


# ---------------------------------------------------------------- 还原

@dataclass
class ArchiveRecord:
    kind: int
    blob_offset: Optional[int]  # RAW/TRAILER 记录内容在留档文件中的绝对偏移
    blob_len: int


def _unpack_header(raw: bytes) -> dict:
    values = struct.unpack(HEADER_FORMAT, raw)
    hdr = dict(zip(HEADER_FIELDS, values))
    hdr["original_name"] = (
        hdr["original_name"].rstrip(b"\0").decode("utf-8", "replace")
    )
    return hdr


def read_archive_header(archive_path: str | os.PathLike) -> dict:
    with open(archive_path, "rb") as f:
        raw = _read_exact(
            f,
            HEADER_SIZE,
            "ARCHIVE_CORRUPT",
            f"留档文件损坏：文件不足 {HEADER_SIZE} 字节，缺少完整的 RARC1 头部"
            "（可能被截断或不是留档文件）。",
        )
    hdr = _unpack_header(raw)
    if hdr["magic"] != ARCHIVE_MAGIC:
        raise WavError(
            "ARCHIVE_BAD_MAGIC",
            "魔数错误：留档文件开头不是 “RARCARC1”，它不是本流程拆分生成的留档文件"
            "（请确认选择的是下载得到的“场记留档 .rarc”，而不是试听 WAV 或其它文件）。",
        )
    if hdr["version"] != ARCHIVE_VERSION or hdr["header_size"] != HEADER_SIZE:
        raise WavError(
            "ARCHIVE_VERSION",
            f"留档文件版本/头部不受支持（version={hdr['version']}, "
            f"header_size={hdr['header_size']}），本服务仅支持 RARC1。",
        )
    return hdr


def validate_archive_records(
    archive_path: str | os.PathLike, hdr: dict
) -> list[ArchiveRecord]:
    """顺序校验记录边界并重算记录区 SHA-256。"""
    arc_size = os.path.getsize(archive_path)
    records: list[ArchiveRecord] = []
    body_hash = hashlib.sha256()
    pos = HEADER_SIZE
    count = 0

    with open(archive_path, "rb") as f:
        f.seek(HEADER_SIZE)
        while pos < arc_size:
            hdr_bytes = _read_exact(
                f,
                RECORD_HEADER_SIZE,
                "ARCHIVE_CORRUPT",
                f"留档文件损坏：第 {count + 1} 条记录的记录头不完整（偏移 {pos}），文件已截断。",
            )
            body_hash.update(hdr_bytes)
            kind, _flags, blob_len = RECORD_HEADER.unpack(hdr_bytes)
            pos += RECORD_HEADER_SIZE
            count += 1

            if kind not in (
                KIND_FMT_REF,
                KIND_DATA_REF,
                KIND_RAW_CHUNK,
                KIND_TRAILER,
                KIND_MUTE_SPANS,
            ):
                raise WavError(
                    "ARCHIVE_CORRUPT",
                    f"留档文件损坏：第 {count} 条记录类型标记未知（kind={kind}），文件内容异常。",
                )

            if kind in (KIND_FMT_REF, KIND_DATA_REF):
                if blob_len != 0:
                    raise WavError(
                        "ARCHIVE_CORRUPT",
                        f"留档文件损坏：第 {count} 条引用记录不应携带内容（声明 {blob_len} 字节）。",
                    )
                records.append(ArchiveRecord(kind, None, 0))
                continue

            if kind == KIND_MUTE_SPANS and blob_len < MUTE_PREFIX_FIXED:
                raise WavError(
                    "ARCHIVE_CORRUPT",
                    f"留档文件损坏：第 {count} 条静音区间记录只有 {blob_len} 字节，"
                    f"不足最小头部 {MUTE_PREFIX_FIXED} 字节。",
                )
            if blob_len == 0:
                raise WavError(
                    "ARCHIVE_CORRUPT",
                    f"留档文件损坏：第 {count} 条块记录的长度为 0，无法还原备注块。",
                )
            if pos + blob_len > arc_size:
                raise WavError(
                    "ARCHIVE_RECORD_BOUNDS",
                    f"块越界/留档损坏：第 {count} 条记录声明的 {blob_len} 字节内容结束于偏移 "
                    f"{pos + blob_len}，超出留档文件边界（文件大小 {arc_size}）；留档已截断。",
                )
            _drain(f, blob_len, body_hash)
            records.append(ArchiveRecord(kind, pos, blob_len))
            pos += blob_len

    if count != hdr["record_count"]:
        raise WavError(
            "ARCHIVE_COUNT",
            f"留档文件损坏：实际记录数 {count} 与头部声明的 {hdr['record_count']} 不一致。",
        )
    if body_hash.digest() != hdr["sha_records"]:
        raise WavError(
            "ARCHIVE_RECORD_HASH",
            "留档文件损坏：记录区 SHA-256 校验不通过，内容可能被截断、篡改或在传输中损坏；"
            "本次无法还原，也不会提供下载。",
        )
    return records


def _read_mute_info(
    archive_path: str | os.PathLike, record: ArchiveRecord, hdr: dict
) -> dict:
    """解析并校验 KIND_MUTE_SPANS 记录的前缀（区间表 + 非静音段摘要）。

    只把很小的区间表读入内存；被静音的原始采样留在留档文件中，
    还原时按 :func:`_copy_through` 流式合回。任何自相矛盾都视为留档损坏。
    """
    block_align = hdr["block_align"]
    total_frames = hdr["data_size"] // block_align if block_align else 0

    assert record.blob_offset is not None
    with open(archive_path, "rb") as f:
        f.seek(record.blob_offset)
        prefix = _read_exact(
            f, 8, "ARCHIVE_CORRUPT", "留档文件损坏：静音区间记录头部不完整。"
        )
        span_count, spans_len = struct.unpack("<II", prefix)
        if span_count > MAX_MUTE_SPAN_COUNT or spans_len > MAX_MUTE_SPANS_BYTES:
            raise WavError(
                "ARCHIVE_CORRUPT",
                f"留档文件损坏：静音区间表异常（{span_count} 段 / {spans_len} 字节），"
                "超出合理上限。",
            )
        spans_bytes = _read_exact(
            f, spans_len, "ARCHIVE_CORRUPT", "留档文件损坏：静音区间表不完整。"
        )
        sha_unmuted = _read_exact(
            f, 32, "ARCHIVE_CORRUPT", "留档文件损坏：静音记录的非静音段摘要不完整。"
        )

    prefix_len = 8 + spans_len + 32
    samples_len = record.blob_len - prefix_len
    if samples_len < 0:
        raise WavError(
            "ARCHIVE_CORRUPT",
            "留档文件损坏：静音区间记录长度自相矛盾（内容不足头部声明）。",
        )

    spans = _decode_spans(spans_bytes, span_count)
    muted_frames = 0
    prev_end = 0
    for s, e in spans:
        if e <= s or s < prev_end:
            raise WavError(
                "ARCHIVE_CORRUPT",
                "留档文件损坏：静音区间表未按规范排序或存在重叠/空区间。",
            )
        if e > total_frames:
            raise WavError(
                "ARCHIVE_CORRUPT",
                f"留档文件损坏：静音区间止帧 {e} 越出录音总帧数 {total_frames}。",
            )
        muted_frames += e - s
        prev_end = e
    if muted_frames * block_align != samples_len:
        raise WavError(
            "ARCHIVE_CORRUPT",
            "留档文件损坏：静音区间换算的采样字节数与记录中保存的原始采样长度不一致。",
        )

    return {
        "spans": spans,
        "byte_spans": [(s * block_align, e * block_align) for s, e in spans],
        "sha_unmuted": sha_unmuted,
        "samples_offset": record.blob_offset + prefix_len,
        "samples_len": samples_len,
    }


def _verify_zero_region(
    fp: BinaryIO, length: int, region_start: int, block_align: int
) -> None:
    """校验试听件中 [region_start, region_start+length) 的载荷字节全为零。"""
    remaining = length
    done = 0
    while remaining > 0:
        buf = fp.read(min(BLOCK, remaining))
        if not buf:
            raise WavError(
                "CHUNK_OUT_OF_BOUNDS",
                "块越界：试听件 data 载荷在静音段内提前结束，文件已截断。",
            )
        if any(buf):
            idx = 0
            while buf[idx] == 0:
                idx += 1
            frame = (region_start + done + idx) // block_align if block_align else 0
            raise WavError(
                "PREVIEW_MUTE_NONZERO",
                f"试听件静音段非零：静音区间内第 {frame} 帧附近出现非零采样"
                "（拆分时该区间已归零）。试听件被改动过，或与本留档不配套；"
                "本次无法还原，也不会提供下载。",
            )
        done += len(buf)
        remaining -= len(buf)


def _restore_muted_data(
    p: BinaryIO,
    o: BinaryIO,
    a: BinaryIO,
    preview: WavInfo,
    hdr: dict,
    mute: dict,
    out_hash: "hashlib._Hash",
    unmuted_hasher: "hashlib._Hash",
) -> None:
    """重组带静音区间的 data 块：非静音段取自试听件，静音段从留档合回原采样。

    写出的同时完成两项校验：试听件静音段必须全零、非静音段累计摘要
    （由调用方与留档中的 ``sha_unmuted`` 比对）。
    """
    assert preview.data is not None
    data_size = hdr["data_size"]
    header = DATA_ID + struct.pack("<I", data_size)
    o.write(header)
    out_hash.update(header)

    p.seek(preview.data.payload_offset)
    a.seek(mute["samples_offset"])
    pos = 0
    for ms, me in mute["byte_spans"]:
        if ms > pos:
            _copy_through(p, o, ms - pos, out_hash, unmuted_hasher)
        _verify_zero_region(p, me - ms, ms, hdr["block_align"])
        _copy_through(a, o, me - ms, out_hash)
        pos = me
    if pos < data_size:
        _copy_through(p, o, data_size - pos, out_hash, unmuted_hasher)
    if preview.data.pad:
        pad_byte = _read_exact(
            p, 1, "CHUNK_OUT_OF_BOUNDS",
            "块越界：试听件 data 块的奇数字节填充缺失，文件已截断。",
        )
        o.write(pad_byte)
        out_hash.update(pad_byte)


def restore_files(
    preview_path: str | os.PathLike,
    archive_path: str | os.PathLike,
    out_dir: str | os.PathLike,
) -> tuple[str, str, dict]:
    """用试听 WAV + 留档容器重组原档，输出到 out_dir 下的临时 WAV。

    成功返回 ``(输出路径, 下载文件名主干, 校验信息)``；调用方负责发送并删除输出文件。
    任何校验失败都抛 :class:`WavError`，且不会留下成品文件。
    """
    hdr = read_archive_header(archive_path)
    records = validate_archive_records(archive_path, hdr)

    mute_records = [r for r in records if r.kind == KIND_MUTE_SPANS]
    if len(mute_records) > 1:
        raise WavError(
            "ARCHIVE_CORRUPT",
            "留档文件损坏：出现多条静音区间记录，内容异常。",
        )
    mute = _read_mute_info(archive_path, mute_records[0], hdr) if mute_records else None

    preview = analyze_wav(preview_path)
    if preview.fmt is None or preview.data is None:
        raise WavError(
            "PREVIEW_STRUCTURE",
            "试听 WAV 结构不完整：必须包含一个 fmt 块和一个 data 块；"
            "请选择拆分时下载的“试听 WAV”。",
        )

    if preview.fmt.raw_sha != hdr["sha_fmt_raw"]:
        if preview.fmt.size != hdr["fmt_size"]:
            raise WavError(
                "PREVIEW_FMT_MISMATCH",
                f"试听 WAV 的 fmt 块长度（{preview.fmt.size} 字节）与留档记录"
                f"（{hdr['fmt_size']} 字节）不一致，两份文件不配套。",
            )
        raise WavError(
            "PREVIEW_FMT_MISMATCH",
            "试听 WAV 的 fmt 块与留档记录的 SHA-256 不一致：请使用同一次拆分得到的试听 WAV。",
        )

    if mute is None:
        # 无静音区间的留档（既有 RARC1）：试听件 data 原始块必须逐字节一致。
        if preview.data.raw_sha != hdr["sha_data_raw"]:
            if preview.data.size != hdr["data_size"]:
                raise WavError(
                    "PREVIEW_DATA_SIZE_MISMATCH",
                    f"试听件与留档不匹配：试听 WAV 的 data 长度为 {preview.data.size} 字节，"
                    f"留档记录为 {hdr['data_size']} 字节，长度不同，无法逐字节还原。",
                )
            raise WavError(
                "PREVIEW_DATA_MISMATCH",
                f"试听件与留档不匹配：data 采样块的 SHA-256 不一致。两者采样长度相同"
                f"（均为 {hdr['data_size']} 字节），但采样内容不同——换成了另一段试听件。"
                "请传回与该留档同一次拆分下载的试听 WAV；本次没有可下载的还原成品。",
            )
    else:
        # 带静音区间的留档：试听件静音段已归零，整段 SHA-256 必然不同，
        # 改为校验长度一致；静音段为零、非静音段未改在重组过程中逐项核验。
        if preview.data.size != hdr["data_size"]:
            raise WavError(
                "PREVIEW_DATA_SIZE_MISMATCH",
                f"试听件与留档不匹配：试听 WAV 的 data 长度为 {preview.data.size} 字节，"
                f"留档记录为 {hdr['data_size']} 字节，长度不同，无法逐字节还原。",
            )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fd, out_path = tempfile.mkstemp(prefix="restored-", suffix=".wav", dir=out_dir)
    os.close(fd)

    out_hash = hashlib.sha256()
    unmuted_hasher = hashlib.sha256() if mute is not None else None
    try:
        with open(preview_path, "rb") as p, open(archive_path, "rb") as a, open(
            out_path, "wb"
        ) as o:
            riff_header = RIFF_MAGIC + struct.pack("<I", hdr["riff_size"]) + WAVE_MAGIC
            o.write(riff_header)
            out_hash.update(riff_header)

            for rec in records:
                if rec.kind == KIND_FMT_REF:
                    p.seek(preview.fmt.offset)
                    _copy_through(p, o, preview.fmt.raw_len, out_hash)
                elif rec.kind == KIND_DATA_REF:
                    if mute is None:
                        p.seek(preview.data.offset)
                        _copy_through(p, o, preview.data.raw_len, out_hash)
                    else:
                        assert unmuted_hasher is not None
                        _restore_muted_data(
                            p, o, a, preview, hdr, mute, out_hash, unmuted_hasher
                        )
                elif rec.kind == KIND_MUTE_SPANS:
                    continue  # 已在 _read_mute_info 解析，采样在 DATA_REF 处合回
                else:
                    assert rec.blob_offset is not None
                    a.seek(rec.blob_offset)
                    _copy_through(a, o, rec.blob_len, out_hash)

        if mute is not None and unmuted_hasher is not None:
            if unmuted_hasher.digest() != mute["sha_unmuted"]:
                raise WavError(
                    "PREVIEW_UNMUTED_CHANGED",
                    "试听件非静音段与留档记录的非静音段摘要不一致：静音区间之外的采样"
                    "被改动过，或该试听件与本留档不配套；本次无法还原，也不会提供下载。",
                )

        actual_size = os.path.getsize(out_path)
        if (
            actual_size != hdr["original_size"]
            or out_hash.digest() != hdr["sha_original"]
        ):
            raise WavError(
                "RESTORE_INTEGRITY",
                "还原结果的大小或整档 SHA-256 与留档中保存的原档摘要不符；"
                "为保证逐字节还原，本次不提供下载。两份文件可能不配套或已损坏。",
            )
    except WavError:
        try:
            os.unlink(out_path)
        except OSError:
            pass
        raise
    except Exception:
        try:
            os.unlink(out_path)
        except OSError:
            pass
        raise

    stem = sanitize_stem(hdr.get("original_name") or "recording")
    info = {
        "size": actual_size,
        "sha256": out_hash.hexdigest(),
        "record_count": len(records),
        "original_name": hdr.get("original_name", ""),
        "muted_span_count": len(mute["spans"]) if mute else 0,
    }
    return out_path, stem, info
