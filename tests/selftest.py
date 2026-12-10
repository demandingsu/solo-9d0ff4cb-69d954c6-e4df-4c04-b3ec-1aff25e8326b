#!/usr/bin/env python3
"""端到端自测：启动真实服务，跑通拆分/静音拆分/还原/错误矩阵，并测量 128 MiB 采样下的 RSS 增量。

用法：
    python3 tests/selftest.py            # 自动起服务、造 128 MiB 样例、测 RSS
    BASE_URL=http://127.0.0.1:8080 python3 tests/selftest.py --no-server
                                          # 针对已运行的服务跑功能用例（不测 RSS）

依赖：系统有 curl（用于大文件上传，避免测试进程自身缓冲 128 MiB）。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "tests" / "tmp" / f"selftest-{int(time.time())}"
SAMPLES = ROOT / "samples"

RSS_LIMIT_KB = 32 * 1024  # 题目要求：峰值 RSS 较空闲最多增加 32 MiB
BIG_DATA = 128 * 1024 * 1024  # 128 MiB 采样


def log(msg: str) -> None:
    print(f"[selftest] {msg}", flush=True)


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_health(base: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/healthz", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.2)
    raise RuntimeError(f"服务未就绪: {last}")


def rss_kb(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


class RssSampler:
    def __init__(self, pid: int, interval: float = 0.01):
        self.pid = pid
        self.interval = interval
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = rss_kb(self.pid)
            if v is not None:
                self.samples.append(v)
            self._stop.wait(self.interval)

    def __enter__(self) -> "RssSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    @property
    def peak(self) -> int:
        return max(self.samples) if self.samples else 0


def curl(code_out: Path, *args: str, timeout: int = 300) -> int:
    cmd = [
        "curl", "-sS", "--http1.1", "-H", "Expect:",
        "-o", str(code_out), "-w", "%{http_code}",
        *args,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"curl 失败 ({proc.returncode}): {proc.stderr.strip()}")
    try:
        return int(proc.stdout.strip() or "0")
    except ValueError:
        raise RuntimeError(f"curl 未返回 HTTP 码: {proc.stdout!r} {proc.stderr!r}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def hash_slice(path: Path, offset: int, length: int) -> str:
    """流式计算文件指定区段的 SHA-256（不把大文件读进内存）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(offset)
        remaining = length
        while remaining > 0:
            buf = f.read(min(1 << 20, remaining))
            if not buf:
                break
            h.update(buf)
            remaining -= len(buf)
    return h.hexdigest()


def region_all_zero(path: Path, offset: int, length: int) -> bool:
    """流式检查文件指定区段是否全为零字节。"""
    with open(path, "rb") as f:
        f.seek(offset)
        remaining = length
        while remaining > 0:
            buf = f.read(min(1 << 20, remaining))
            if not buf:
                return False
            if any(buf):
                return False
            remaining -= len(buf)
    return True


def chunk_offsets(path: Path) -> dict:
    """解析 RIFF/WAVE 顶层块，返回 {块ID: (块起始偏移, 载荷字节数)}。"""
    result = {}
    with open(path, "rb") as f:
        head = f.read(12)
        riff_end = 8 + int.from_bytes(head[4:8], "little")
        off = 12
        while off < riff_end:
            f.seek(off)
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            cid = hdr[:4]
            size = int.from_bytes(hdr[4:8], "little")
            result[cid] = (off, size)
            off += 8 + size + (size & 1)
    return result


def build_big_wav(path: Path) -> str:
    """构造含恰好 128 MiB data 载荷、带 LIST 场记块的 16-bit PCM WAV，流式写盘。"""
    sr = 48000
    # 场记块（小）
    note = "SELFTST 128MiB 流式内存验证样例：场记与设备备注保留在留档中。".encode("utf-8")
    list_payload = b"INFO"
    for cid, text in ((b"INAM", "big-memory-sample"), (b"ICMT", note.decode("utf-8"))):
        payload = text.encode("utf-8") if isinstance(text, str) else text
        list_payload += cid + len(payload).to_bytes(4, "little") + payload
        if len(payload) & 1:
            list_payload += b"\0"
    list_chunk = b"LIST" + len(list_payload).to_bytes(4, "little") + list_payload
    if len(list_payload) & 1:
        list_chunk += b"\0"
    fmt_payload = struct_pack_fmt(1, 1, sr, sr * 2, 2, 16)
    fmt_chunk = b"fmt " + len(fmt_payload).to_bytes(4, "little") + fmt_payload
    data_header = b"data" + BIG_DATA.to_bytes(4, "little")
    body_len = len(list_chunk) + len(fmt_chunk) + len(data_header) + BIG_DATA
    riff = b"RIFF" + (4 + body_len).to_bytes(4, "little") + b"WAVE"

    h = hashlib.sha256()
    pattern = bytes((i * 37 + (i >> 8)) & 0xFF for i in range(4096))
    written_data = 0
    with open(path, "wb") as f:
        for block in (riff, list_chunk, fmt_chunk, data_header):
            f.write(block)
            h.update(block)
        while written_data < BIG_DATA:
            n = min(1 << 20, BIG_DATA - written_data)
            block = (pattern * ((n // len(pattern)) + 1))[:n]
            f.write(block)
            h.update(block)
            written_data += n
    return h.hexdigest()


def struct_pack_fmt(tag: int, ch: int, sr: int, br: int, ba: int, bits: int) -> bytes:
    import struct

    return struct.pack("<HHIIHH", tag, ch, sr, br, ba, bits)


def check(cond: bool, msg: str, failures: list[str]) -> None:
    if cond:
        log(f"PASS  {msg}")
    else:
        log(f"FAIL  {msg}")
        failures.append(msg)


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    server_proc: subprocess.Popen | None = None
    base = os.environ.get("BASE_URL", "").rstrip("/")
    spawn = "--no-server" not in sys.argv and not base

    port = free_port() if spawn else None
    if spawn:
        var_dir = WORK / "var"
        var_dir.mkdir(exist_ok=True)
        env = os.environ.copy()
        env.update(
            {
                "HOST": "127.0.0.1",
                "PORT": str(port),
                "APP_VAR_DIR": str(var_dir),
                "MAX_UPLOAD_BYTES": str(512 * 1024 * 1024),
            }
        )
        log_path = WORK / "server.log"
        log_f = open(log_path, "wb")
        server_proc = subprocess.Popen(
            [sys.executable, "-I", str(ROOT / "app" / "server.py")],
            env=env, stdout=log_f, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        base = f"http://127.0.0.1:{port}"
        log(f"启动服务 pid={server_proc.pid} base={base}")
        wait_health(base)
        time.sleep(0.5)
        idle_samples = [rss_kb(server_proc.pid) for _ in range(5)]
        idle_kb = max(v for v in idle_samples if v is not None)
        log(f"空闲 RSS ≈ {idle_kb / 1024:.1f} MiB（/proc VmRSS）")
    else:
        wait_health(base)
        idle_kb = 0
        log(f"针对已有服务 {base} 跑功能用例（不测量 RSS）")

    try:
        # ---------- 页面与静态资源 ----------
        with urllib.request.urlopen(base + "/", timeout=10) as r:
            page = r.read().decode("utf-8")
        check(r.status == 200 and "拆分归档" in page and "还原原档" in page,
              "首页包含中文操作界面", failures)
        for path in ("/app.js", "/styles.css", "/healthz", "/api/samples"):
            with urllib.request.urlopen(base + path, timeout=10) as r:
                check(r.status == 200, f"GET {path} -> 200", failures)

        # ---------- 仓库样例：完好样例拆分 + 还原 ----------
        ok_wav = SAMPLES / "field-notes-ok.wav"
        split_json = WORK / "ok-split.json"
        code = curl(split_json, "-X", "POST", base + "/api/split",
                    "-F", f"wav=@{ok_wav}")
        check(code == 200, f"完好样例拆分 HTTP 200（实际 {code}）", failures)
        meta = json.loads(split_json.read_text(encoding="utf-8"))
        check(meta.get("ok") is True and meta["job"]["notes_chunk_count"] == 2,
              "拆分元信息识别出 LIST 场记与 EQPT 设备备注两块", failures)
        job_id = meta["job"]["job_id"]
        prev = WORK / "ok-preview.wav"
        arc = WORK / "ok-archive.rarc"
        code = curl(prev, f"{base}/api/jobs/{job_id}/download/preview")
        check(code == 200 and prev.stat().st_size == meta["job"]["preview"]["size"],
              "试听 WAV 下载完整", failures)
        code = curl(arc, f"{base}/api/jobs/{job_id}/download/archive")
        check(code == 200 and arc.stat().st_size == meta["job"]["archive"]["size"],
              "留档文件下载完整", failures)
        # 试听件只含 fmt+data
        prev_bytes = prev.read_bytes()
        ids = []
        off = 12
        riff_end = 8 + int.from_bytes(prev_bytes[4:8], "little")
        while off < riff_end:
            ids.append(prev_bytes[off:off + 4])
            size = int.from_bytes(prev_bytes[off + 4:off + 8], "little")
            off += 8 + size + (size & 1)
        check(ids == [b"fmt ", b"data"], f"试听 WAV 仅含 fmt/data（实际 {ids}）", failures)
        check(arc.read_bytes()[:8] == b"RARCARC1", "留档文件魔数正确", failures)
        check(meta["job"]["archive"]["size"] < 4096,
              f"留档文件不含采样、体积极小（{meta['job']['archive']['size']} B）", failures)

        restored = WORK / "ok-restored.wav"
        hdr = WORK / "ok-restore.hdr"
        code = curl(restored, "-D", str(hdr), "-X", "POST", base + "/api/restore",
                    "-F", f"preview=@{prev}", "-F", f"archive=@{arc}")
        check(code == 200, f"样例对还原 HTTP 200（实际 {code}）", failures)
        check(sha256_file(restored) == sha256_file(ok_wav),
              "样例还原与原档 SHA-256 逐字节一致", failures)
        check("filename*=UTF-8''" in hdr.read_text(errors="replace"),
              "还原下载带 UTF-8 中文文件名", failures)

        # ---------- 静音区间拆分（乱序 + 重叠区间） ----------
        # 完好样例：44.1kHz/16bit/单声道，共 88200 帧（每帧 2 字节）。
        mute_spec = "60000-70000\n30000-45000\n44000-50000"  # 归一化 → [30000,50000) [60000,70000)
        mute_split_json = WORK / "mute-split.json"
        code = curl(mute_split_json, "-X", "POST", base + "/api/split",
                    "-F", f"wav=@{ok_wav}", "-F", f"mute={mute_spec}")
        check(code == 200, f"静音拆分 HTTP 200（实际 {code}）", failures)
        mmeta = json.loads(mute_split_json.read_text(encoding="utf-8"))["job"]
        minfo = mmeta.get("mute") or {}
        check(minfo.get("spans") == [[30000, 50000], [60000, 70000]],
              f"静音区间乱序重叠后归一化（实际 {minfo.get('spans')}）", failures)
        check(minfo.get("muted_frames") == 30000 and minfo.get("muted_bytes") == 60000,
              "静音帧数/字节数统计正确", failures)
        check(mmeta.get("total_frames") == 88200, "元信息给出总帧数 88200", failures)
        mjob = mmeta["job_id"]
        mprev = WORK / "mute-preview.wav"
        marc = WORK / "mute-archive.rarc"
        curl(mprev, f"{base}/api/jobs/{mjob}/download/preview")
        curl(marc, f"{base}/api/jobs/{mjob}/download/archive")

        # 试听件仍只含 fmt+data，且大小与无静音试听件一致（格式与帧数不变）
        mp = mprev.read_bytes()
        ids = []
        off = 12
        riff_end = 8 + int.from_bytes(mp[4:8], "little")
        while off < riff_end:
            ids.append(mp[off:off + 4])
            size = int.from_bytes(mp[off + 4:off + 8], "little")
            off += 8 + size + (size & 1)
        check(ids == [b"fmt ", b"data"], f"静音试听件仍仅含 fmt/data（实际 {ids}）", failures)
        check(len(mp) == prev.stat().st_size, "静音试听件大小与无静音一致（帧数不变）", failures)
        pv = prev.read_bytes()
        check(mp[:12] == pv[:12], "静音试听件 RIFF 头与无静音一致", failures)
        di = pv.find(b"data")
        payload_off = di + 8
        data_size = int.from_bytes(pv[di + 4:di + 8], "little")
        check(mp[12:payload_off] == pv[12:payload_off], "fmt 与 data 块头字节不变", failures)
        ok_bytes = ok_wav.read_bytes()
        oi = ok_bytes.find(b"data")
        orig_payload = ok_bytes[oi + 8: oi + 8 + data_size]
        mp_payload = mp[payload_off: payload_off + data_size]
        check(mp_payload[:60000] == orig_payload[:60000], "静音区之前的帧保持原值", failures)
        check(not any(mp_payload[60000:100000]), "区间 [30000,50000) 各声道采样归零", failures)
        check(mp_payload[100000:120000] == orig_payload[100000:120000],
              "两静音区之间的帧保持原值", failures)
        check(not any(mp_payload[120000:140000]), "区间 [60000,70000) 各声道采样归零", failures)
        check(mp_payload[140000:] == orig_payload[140000:], "静音区之后的帧保持原值", failures)
        check(60000 < marc.stat().st_size < 62000,
              f"留档保存了被静音的原始采样（{marc.stat().st_size} B）", failures)

        mrestored = WORK / "mute-restored.wav"
        code = curl(mrestored, "-X", "POST", base + "/api/restore",
                    "-F", f"preview=@{mprev}", "-F", f"archive=@{marc}")
        check(code == 200, f"静音对还原 HTTP 200（实际 {code}）", failures)
        check(sha256_file(mrestored) == sha256_file(ok_wav),
              "静音拆分还原与原档 SHA-256 逐字节一致", failures)

        # 静音 ≤ 4 KiB 采样时留档 ≤ 16 KiB
        tiny_json = WORK / "tiny-split.json"
        code = curl(tiny_json, "-X", "POST", base + "/api/split",
                    "-F", f"wav=@{ok_wav}", "-F", "mute=1000-3048")  # 2048 帧 = 4 KiB 采样
        check(code == 200, f"小静音拆分 HTTP 200（实际 {code}）", failures)
        tmeta = json.loads(tiny_json.read_text(encoding="utf-8"))["job"]
        check(tmeta["archive"]["size"] <= 16 * 1024,
              f"静音 4 KiB 采样 → 留档 ≤ 16 KiB（实际 {tmeta['archive']['size']} B）", failures)

        # ---------- 错误矩阵 ----------
        def expect_error(name: str, out: Path, *curl_args: str, code_expected: str) -> None:
            code = curl(out, *curl_args)
            try:
                data = json.loads(out.read_text(encoding="utf-8"))
                got = data.get("error", {}).get("code")
                msg = data.get("error", {}).get("message", "")
            except Exception:  # noqa: BLE001
                got, msg = None, out.read_text(errors="replace")[:200]
            check(code == 400 and got == code_expected,
                  f"{name}: HTTP400 + {code_expected}（实际 HTTP {code}/{got}）", failures)
            check(bool(msg) and ("魔数" in msg or "越界" in msg or "损坏" in msg
                                 or "不匹配" in msg or "缺少" in msg or "不一致" in msg
                                 or "静音" in msg or "区间" in msg),
                  f"{name}: 网页可展示中文原因", failures)

        bad_magic = WORK / "bad-magic.wav"
        bad_magic.write_bytes(b"NOT A RIFF WAV" * 30)
        expect_error("魔数错误", WORK / "e-magic.json",
                     "-X", "POST", base + "/api/split", "-F", f"wav=@{bad_magic}",
                     code_expected="NOT_RIFF_MAGIC")

        oob = WORK / "oob.wav"
        oob_bytes = bytearray((SAMPLES / "field-notes-ok.wav").read_bytes()[:200])
        oob_bytes[4:8] = (0xFFFFFFFF).to_bytes(4, "little")
        oob.write_bytes(oob_bytes)
        expect_error("块越界", WORK / "e-oob.json",
                     "-X", "POST", base + "/api/split", "-F", f"wav=@{oob}",
                     code_expected="RIFF_OUT_OF_BOUNDS")

        expect_error("截断样例", WORK / "e-trunc.json",
                     "-X", "POST", base + "/api/split",
                     "-F", f"wav=@{SAMPLES / 'field-notes-truncated.wav'}",
                     code_expected="RIFF_OUT_OF_BOUNDS")

        # 等长但内容不同的试听件
        mismatch = WORK / "preview-mismatch.wav"
        mb = bytearray(prev.read_bytes())
        di = mb.find(b"data")
        pay = di + 8
        mb[pay + 100] ^= 0xFF
        mb[pay + 200] ^= 0x01
        mismatch.write_bytes(mb)
        expect_error("等长不同内容试听件", WORK / "e-mismatch.json",
                     "-X", "POST", base + "/api/restore",
                     "-F", f"preview=@{mismatch}", "-F", f"archive=@{arc}",
                     code_expected="PREVIEW_DATA_MISMATCH")

        corrupt = WORK / "arc-corrupt.rarc"
        cb = bytearray(arc.read_bytes())
        cb[400] ^= 0xFF
        corrupt.write_bytes(cb)
        expect_error("留档损坏(摘要)", WORK / "e-arc-hash.json",
                     "-X", "POST", base + "/api/restore",
                     "-F", f"preview=@{prev}", "-F", f"archive=@{corrupt}",
                     code_expected="ARCHIVE_RECORD_HASH")

        trunc_arc = WORK / "arc-trunc.rarc"
        trunc_arc.write_bytes(arc.read_bytes()[:200])
        expect_error("留档截断(头部)", WORK / "e-arc-trunc.json",
                     "-X", "POST", base + "/api/restore",
                     "-F", f"preview=@{prev}", "-F", f"archive=@{trunc_arc}",
                     code_expected="ARCHIVE_CORRUPT")

        bad_arc = WORK / "arc-badmagic.rarc"
        bad_arc.write_bytes(b"RARCWRONG" + b"\0" * 500)
        expect_error("留档魔数错误", WORK / "e-arc-magic.json",
                     "-X", "POST", base + "/api/restore",
                     "-F", f"preview=@{prev}", "-F", f"archive=@{bad_arc}",
                     code_expected="ARCHIVE_BAD_MAGIC")

        # ---------- 静音区间错误矩阵 ----------
        expect_error("起帧等于止帧", WORK / "e-mute-eq.json",
                     "-X", "POST", base + "/api/split",
                     "-F", f"wav=@{ok_wav}", "-F", "mute=5000-5000",
                     code_expected="MUTE_INTERVAL_ORDER")
        expect_error("起帧大于止帧", WORK / "e-mute-gt.json",
                     "-X", "POST", base + "/api/split",
                     "-F", f"wav=@{ok_wav}", "-F", "mute=9000-100",
                     code_expected="MUTE_INTERVAL_ORDER")
        expect_error("区间越出总帧数", WORK / "e-mute-oob.json",
                     "-X", "POST", base + "/api/split",
                     "-F", f"wav=@{ok_wav}", "-F", "mute=0-88201",
                     code_expected="MUTE_INTERVAL_RANGE")
        expect_error("区间起帧为负", WORK / "e-mute-neg.json",
                     "-X", "POST", base + "/api/split",
                     "-F", f"wav=@{ok_wav}", "-F", "mute=-5-100",
                     code_expected="MUTE_INTERVAL_RANGE")
        expect_error("区间无法解析", WORK / "e-mute-fmt.json",
                     "-X", "POST", base + "/api/split",
                     "-F", f"wav=@{ok_wav}", "-F", "mute=abc",
                     code_expected="MUTE_INTERVAL_FORMAT")

        # 试听件静音段被填了非零采样
        mp_bytes = bytearray(mprev.read_bytes())
        mp_di = mp_bytes.find(b"data")
        mp_pay = mp_di + 8
        mp_bytes[mp_pay + 30000 * 2 + 4] = 0x55  # 落在 [30000,50000) 静音段内
        tampered_mute = WORK / "preview-mute-nonzero.wav"
        tampered_mute.write_bytes(mp_bytes)
        expect_error("试听件静音段非零", WORK / "e-mute-nonzero.json",
                     "-X", "POST", base + "/api/restore",
                     "-F", f"preview=@{tampered_mute}", "-F", f"archive=@{marc}",
                     code_expected="PREVIEW_MUTE_NONZERO")

        # 试听件非静音段被改动
        mp_bytes2 = bytearray(mprev.read_bytes())
        mp_bytes2[mp_pay + 100] ^= 0xFF  # 帧 50，在非静音区
        tampered_unmuted = WORK / "preview-unmuted-changed.wav"
        tampered_unmuted.write_bytes(mp_bytes2)
        expect_error("试听件非静音段被改", WORK / "e-unmuted-changed.json",
                     "-X", "POST", base + "/api/restore",
                     "-F", f"preview=@{tampered_unmuted}", "-F", f"archive=@{marc}",
                     code_expected="PREVIEW_UNMUTED_CHANGED")

        # 配对不符：静音试听件 + 无静音留档（旧格式，按整段摘要比对拒绝）
        expect_error("静音试听件配无静音留档", WORK / "e-cross1.json",
                     "-X", "POST", base + "/api/restore",
                     "-F", f"preview=@{mprev}", "-F", f"archive=@{arc}",
                     code_expected="PREVIEW_DATA_MISMATCH")
        # 配对不符：无静音试听件 + 静音留档（静音段出现原始非零采样）
        expect_error("无静音试听件配静音留档", WORK / "e-cross2.json",
                     "-X", "POST", base + "/api/restore",
                     "-F", f"preview=@{prev}", "-F", f"archive=@{marc}",
                     code_expected="PREVIEW_MUTE_NONZERO")

        # 静音留档记录区被改 → 记录区摘要不符
        marc_corrupt = WORK / "mute-arc-corrupt.rarc"
        mcb = bytearray(marc.read_bytes())
        mcb[-10] ^= 0xFF
        marc_corrupt.write_bytes(mcb)
        expect_error("静音留档损坏(摘要)", WORK / "e-mute-arc-hash.json",
                     "-X", "POST", base + "/api/restore",
                     "-F", f"preview=@{mprev}", "-F", f"archive=@{marc_corrupt}",
                     code_expected="ARCHIVE_RECORD_HASH")

        # 错误响应不得是可下载成品（JSON 且无 WAV 内容）
        err_body = (WORK / "e-mismatch.json").read_bytes()
        check(not err_body.startswith(b"RIFF"), "错误当次无 WAV 成品", failures)

        # ---------- 128 MiB 内存与往返 ----------
        if spawn and server_proc is not None:
            big_wav = WORK / "big-128m.wav"
            log("构造 128 MiB 采样 WAV（流式写盘）…")
            big_sha = build_big_wav(big_wav)
            check(big_wav.stat().st_size > BIG_DATA, "128 MiB 样例已生成", failures)

            big_split_json = WORK / "big-split.json"
            with RssSampler(server_proc.pid) as samp:
                code = curl(big_split_json, "-X", "POST", base + "/api/split",
                            "-F", f"wav=@{big_wav}", timeout=600)
            split_peak = samp.peak
            check(code == 200, f"128MiB 拆分 HTTP 200（实际 {code}）", failures)
            big_meta = json.loads(big_split_json.read_text(encoding="utf-8"))["job"]
            big_job = big_meta["job_id"]
            log(f"128MiB 拆分峰值 RSS={split_peak / 1024:.1f} MiB，"
                f"较空闲 +{(split_peak - idle_kb) / 1024:.1f} MiB")

            big_prev = WORK / "big-preview.wav"
            big_arc = WORK / "big-archive.rarc"
            curl(big_prev, f"{base}/api/jobs/{big_job}/download/preview", timeout=600)
            curl(big_arc, f"{base}/api/jobs/{big_job}/download/archive", timeout=600)
            check(big_prev.stat().st_size == big_meta["preview"]["size"],
                  "128MiB 试听件大小正确", failures)
            check(big_arc.stat().st_size < 4096, "128MiB 留档仍只有元数据（<4 KiB）", failures)

            big_restored = WORK / "big-restored.wav"
            with RssSampler(server_proc.pid) as samp:
                code = curl(big_restored, "-D", str(WORK / "big-restore.hdr"),
                            "-X", "POST", base + "/api/restore",
                            "-F", f"preview=@{big_prev}",
                            "-F", f"archive=@{big_arc}", timeout=600)
            restore_peak = samp.peak
            check(code == 200, f"128MiB 还原 HTTP 200（实际 {code}）", failures)
            log(f"128MiB 还原峰值 RSS={restore_peak / 1024:.1f} MiB，"
                f"较空闲 +{(restore_peak - idle_kb) / 1024:.1f} MiB")

            check(sha256_file(big_restored) == big_sha,
                  "128MiB 还原结果与原档 SHA-256 一致（逐字节）", failures)
            check(big_restored.stat().st_size == big_wav.stat().st_size,
                  "128MiB 还原文件大小一致", failures)

            delta_split = split_peak - idle_kb
            delta_restore = restore_peak - idle_kb
            log(f"RSS 增量阈值 32 MiB：拆分 +{delta_split / 1024:.1f} MiB，"
                f"还原 +{delta_restore / 1024:.1f} MiB")
            check(delta_split <= RSS_LIMIT_KB,
                  f"拆分 128MiB RSS 增量 ≤ 32 MiB（实测 +{delta_split / 1024:.1f} MiB）",
                  failures)
            check(delta_restore <= RSS_LIMIT_KB,
                  f"还原 128MiB RSS 增量 ≤ 32 MiB（实测 +{delta_restore / 1024:.1f} MiB）",
                  failures)

            # ---------- 128 MiB 采样 + 64 MiB 静音：RSS 与逐字节 ----------
            mute_frames_64m = BIG_DATA // 2 // 2  # 单声道 16bit：64 MiB 采样 = 33554432 帧
            big_mute_json = WORK / "big-mute-split.json"
            with RssSampler(server_proc.pid) as samp:
                code = curl(big_mute_json, "-X", "POST", base + "/api/split",
                            "-F", f"wav=@{big_wav}",
                            "-F", f"mute=0-{mute_frames_64m}", timeout=600)
            msplit_peak = samp.peak
            check(code == 200, f"64MiB 静音拆分 HTTP 200（实际 {code}）", failures)
            bm_meta = json.loads(big_mute_json.read_text(encoding="utf-8"))["job"]
            check(bm_meta["mute"]["muted_bytes"] == BIG_DATA // 2,
                  "64MiB 静音字节数统计正确", failures)
            bm_job = bm_meta["job_id"]
            bm_prev = WORK / "big-mute-preview.wav"
            bm_arc = WORK / "big-mute-archive.rarc"
            curl(bm_prev, f"{base}/api/jobs/{bm_job}/download/preview", timeout=600)
            curl(bm_arc, f"{base}/api/jobs/{bm_job}/download/archive", timeout=600)
            check(bm_arc.stat().st_size > BIG_DATA // 2,
                  "64MiB 静音留档保存了被静音的原始采样", failures)

            # 试听件：前 64 MiB 载荷全零，后 64 MiB 与原档一致（流式校验）
            bm_off = chunk_offsets(bm_prev)[b"data"][0] + 8
            bo_off = chunk_offsets(big_wav)[b"data"][0] + 8
            check(region_all_zero(bm_prev, bm_off, BIG_DATA // 2),
                  "64MiB 静音段在试听件中全部归零", failures)
            check(hash_slice(bm_prev, bm_off + BIG_DATA // 2, BIG_DATA // 2)
                  == hash_slice(big_wav, bo_off + BIG_DATA // 2, BIG_DATA // 2),
                  "64MiB 非静音段与原档逐字节一致", failures)

            bm_restored = WORK / "big-mute-restored.wav"
            with RssSampler(server_proc.pid) as samp:
                code = curl(bm_restored, "-X", "POST", base + "/api/restore",
                            "-F", f"preview=@{bm_prev}",
                            "-F", f"archive=@{bm_arc}", timeout=600)
            mrestore_peak = samp.peak
            check(code == 200, f"64MiB 静音还原 HTTP 200（实际 {code}）", failures)
            check(sha256_file(bm_restored) == big_sha,
                  "64MiB 静音还原结果与原档 SHA-256 一致（逐字节）", failures)
            delta_msplit = msplit_peak - idle_kb
            delta_mrestore = mrestore_peak - idle_kb
            log(f"64MiB 静音：拆分 RSS +{delta_msplit / 1024:.1f} MiB，"
                f"还原 RSS +{delta_mrestore / 1024:.1f} MiB（阈值 32 MiB）")
            check(delta_msplit <= RSS_LIMIT_KB,
                  f"64MiB 静音拆分 RSS 增量 ≤ 32 MiB（实测 +{delta_msplit / 1024:.1f} MiB）",
                  failures)
            check(delta_mrestore <= RSS_LIMIT_KB,
                  f"64MiB 静音还原 RSS 增量 ≤ 32 MiB（实测 +{delta_mrestore / 1024:.1f} MiB）",
                  failures)

            # ---------- 128 MiB 采样 + ≤4 KiB 静音：留档 ≤ 16 KiB ----------
            tiny_big_json = WORK / "big-tiny-split.json"
            code = curl(tiny_big_json, "-X", "POST", base + "/api/split",
                        "-F", f"wav=@{big_wav}", "-F", "mute=1000-3048", timeout=600)
            check(code == 200, f"128MiB+小静音拆分 HTTP 200（实际 {code}）", failures)
            tb_meta = json.loads(tiny_big_json.read_text(encoding="utf-8"))["job"]
            check(tb_meta["archive"]["size"] <= 16 * 1024,
                  f"128MiB 采样+静音 4 KiB → 留档 ≤ 16 KiB"
                  f"（实际 {tb_meta['archive']['size']} B）", failures)

            hwm = rss_kb(server_proc.pid)
            if hwm:
                log(f"请求后当前 VmRSS={hwm / 1024:.1f} MiB；服务日志见 {WORK / 'server.log'}")

    finally:
        if server_proc is not None:
            server_proc.send_signal(signal.SIGTERM)
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()
            log_f.close()

    print()
    if failures:
        log(f"共 {len(failures)} 项失败：")
        for m in failures:
            print("  -", m)
        return 1
    log("全部自测通过 ✅")
    log(f"工作目录（含 128MiB 夹具，可手动删除）：{WORK}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
