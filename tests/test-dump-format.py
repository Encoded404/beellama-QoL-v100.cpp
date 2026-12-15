#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Byte-level checks for the streaming dump writers (common/dump-io.{h,cpp}).

tests/test-dump-io.cpp writes sample files with the C++ writers; this script
reads them back with the same libraries a consumer would use (Python's zipfile,
numpy) and checks the bytes:

  - NPZ: entry names and order, CRCs against zlib.crc32, .npy payloads load with
    numpy and carry the right dtype and values, header sizes are the 64-byte
    multiple numpy requires
  - NPZ written out of order: identical payloads to the sequential run, which is
    what the crc replay path exists for
  - ZIP64: a sparse 8.8 GB archive opens, and its central directory reports the
    full uncompressed size instead of the 32-bit placeholder
  - safetensors: header length is a multiple of 8, dtype/shape/data_offsets are
    consistent with the payload, and the payload matches the source values

No model, no llama context, no network.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

import numpy as np

N_ROWS = 4
N_COLS = 3


def expected_rows() -> np.ndarray:
    return np.array([[r * 100 + c + 0.25 for c in range(N_COLS)] for r in range(N_ROWS)], dtype=np.float32)


failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    if not cond:
        print(f"FAIL: {what}", file=sys.stderr)
        failures += 1


def check_eq(got, want, what: str) -> None:
    global failures
    if got != want:
        print(f"FAIL: {what} (got {got!r}, want {want!r})", file=sys.stderr)
        failures += 1


# The rows test-dump-io writes for the i8 archive, in order.
I8_ROWS = [
    [1.0, -1.0, 0.0],          # amax 1  -> scale 1/127
    [0.0, 0.0, 0.0],           # all zero -> scale 0
    [0.5, 0.25, -2.0],         # amax 2  -> scale 2/127
]


def check_i8_npz(path: Path, label: str) -> None:
    """
    The int8 contract, verified the way a consumer would: numpy sees |i1 values
    and a float32 scale per row, and q * scale reproduces the source within the
    quantization bound.
    """
    with zipfile.ZipFile(path) as z:
        names = sorted(n[:-4] if n.endswith(".npy") else n for n in z.namelist())

    check_eq(names, ["i8vals", "i8vals_scales"], f"{label}: entry names")

    with np.load(path) as d:
        q = d["i8vals"]
        scales = d["i8vals_scales"]

    # int8, not a float array that happens to hold integers
    check_eq(q.dtype, np.int8, f"{label}: values are int8")
    check_eq(scales.dtype, np.float32, f"{label}: scales are float32")
    check_eq(q.shape, (len(I8_ROWS), N_COLS), f"{label}: value shape")
    check_eq(scales.shape, (len(I8_ROWS),), f"{label}: one scale per row")

    # the .npy descr must be the byte-order-neutral form numpy uses for int8
    with zipfile.ZipFile(path) as z:
        pre = z.read("i8vals")[:128]
    check(b"'descr': '|i1'" in pre, f"{label}: the npy descr is |i1")

    want_scales = [np.max(np.abs(r))/127.0 for r in I8_ROWS]
    # the scale is stored as float32, so compare in that precision
    check(np.allclose(scales, want_scales, rtol=1e-6, atol=0.0),
          f"{label}: scale is max|x| / 127 ({scales.tolist()} vs {want_scales})")
    check_eq(float(scales[1]), 0.0, f"{label}: an all-zero row has scale 0")

    want_q = [
        [127, -127, 0],
        [0, 0, 0],
        [32, 16, -127],   # 0.5 and 0.25 at scale 2/127, -2.0 at -127
    ]
    check_eq(q.tolist(), want_q, f"{label}: quants match round(x / s)")

    # and the reconstruction is the source within the bound
    x = np.array(I8_ROWS, dtype=np.float32)
    xh = q.astype(np.float32)*scales[:, None]

    for r in range(len(I8_ROWS)):
        if want_scales[r] == 0.0:
            check(np.all(xh[r] == 0.0), f"{label}: a zero row reconstructs as zeros")
        else:
            step = want_scales[r]
            check(np.all(np.abs(x[r] - xh[r]) <= step/2 + 1e-6),
                  f"{label}: row {r} reconstructs within half a step")


def check_i8_safetensors(path: Path, label: str) -> None:
    import json
    import struct

    blob = path.read_bytes()
    (hlen,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + hlen])
    base = 8 + hlen

    check_eq(header["i8vals"]["dtype"], "I8", f"{label}: safetensors declares I8")
    check_eq(header["i8vals_scales"]["dtype"], "F32", f"{label}: scales are F32")
    check_eq(header["i8vals"]["shape"], [len(I8_ROWS), N_COLS], f"{label}: value shape")
    check_eq(header["i8vals_scales"]["shape"], [len(I8_ROWS)], f"{label}: scale shape")

    b, e = header["i8vals"]["data_offsets"]
    q = np.frombuffer(blob[base + b:base + e], dtype=np.int8).reshape(len(I8_ROWS), N_COLS)

    b, e = header["i8vals_scales"]["data_offsets"]
    scales = np.frombuffer(blob[base + b:base + e], dtype="<f4")

    xh = q.astype(np.float32)*scales[:, None]
    x = np.array(I8_ROWS, dtype=np.float32)

    check(np.all(np.abs(x[0] - xh[0]) <= scales[0]/2 + 1e-6),
          f"{label}: row 0 reconstructs within half a step")


def check_npz(path: Path, label: str) -> None:
    check(path.is_file(), f"{label}: file exists")

    want = expected_rows()

    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        check_eq(names, ["alpha", "beta"], f"{label}: entry names and order")

        # every entry must carry a real CRC: a store-only entry with a wrong crc
        # is what a truncated or mis-offset stream looks like
        check(zf.testzip() is None, f"{label}: every entry passes its crc check")

        for info in zf.infolist():
            payload = zf.read(info.filename)
            check_eq(zlib.crc32(payload) & 0xFFFFFFFF, info.CRC,
                     f"{label}: {info.filename} crc equals zlib.crc32")
            check_eq(info.compress_type, zipfile.ZIP_STORED, f"{label}: {info.filename} is stored")
            check_eq(len(payload), info.file_size, f"{label}: {info.filename} size")

            # .npy: magic, version, u16 header length, header dict
            check(payload[:6] == b"\x93NUMPY", f"{label}: {info.filename} starts with the npy magic")
            major, minor = payload[6], payload[7]
            check_eq((major, minor), (1, 0), f"{label}: {info.filename} npy version")
            hlen = struct.unpack("<H", payload[8:10])[0]
            check_eq((10 + hlen) % 64, 0, f"{label}: {info.filename} npy header is 64-byte aligned")

            header = payload[10:10 + hlen].decode("latin1")
            check("'fortran_order': False" in header, f"{label}: {info.filename} is C order")
            check("(4, 3)" in header, f"{label}: {info.filename} shape is (4, 3)")

    with np.load(path) as data:
        check_eq(sorted(data.files), ["alpha", "beta"], f"{label}: numpy sees both arrays")

        alpha = data["alpha"]
        beta = data["beta"]

        check_eq(alpha.dtype, np.float32, f"{label}: alpha dtype")
        check_eq(beta.dtype, np.float16, f"{label}: beta dtype")
        check_eq(alpha.shape, (N_ROWS, N_COLS), f"{label}: alpha shape")
        check_eq(beta.shape, (N_ROWS, N_COLS), f"{label}: beta shape")

        check(np.array_equal(alpha, want), f"{label}: alpha values round-trip")
        check(np.array_equal(beta, want.astype(np.float16)), f"{label}: beta values round-trip as f16")


def check_zip64(path: Path) -> None:
    check(path.is_file(), "zip64: file exists")
    check(path.stat().st_size > 0xFFFFFFFF, "zip64: the archive is over 4 GiB")

    # opening it exercises the zip64 end-of-central-directory records; reading
    # the info exercises the per-entry zip64 extra field
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        check_eq(len(infos), 1, "zip64: one entry")

        info = infos[0]
        check_eq(info.filename, "huge", "zip64: entry name")
        # the entry is the npy preamble plus the data; the point is that the
        # 32-bit placeholder was replaced by a real 64-bit size
        data_bytes = 550000000 * 4 * 4
        check_eq(info.file_size, data_bytes + 128, "zip64: the full uncompressed size is reported")
        check_eq(info.compress_type, zipfile.ZIP_STORED, "zip64: stored")


def check_safetensors(path: Path) -> None:
    check(path.is_file(), "safetensors: file exists")

    blob = path.read_bytes()
    (hlen,) = struct.unpack("<Q", blob[:8])

    check_eq(hlen % 8, 0, "safetensors: header length is a multiple of 8")
    check(8 + hlen <= len(blob), "safetensors: the header fits in the file")

    header = json.loads(blob[8:8 + hlen].decode("utf-8"))

    for name in ("alpha", "beta"):
        check(name in header, f"safetensors: {name} is declared")

    alpha = header["alpha"]
    beta = header["beta"]

    check_eq(alpha["dtype"], "F32", "safetensors: alpha dtype")
    check_eq(beta["dtype"], "F16", "safetensors: beta dtype")
    check_eq(alpha["shape"], [N_ROWS, N_COLS], "safetensors: alpha shape")
    check_eq(beta["shape"], [N_ROWS, N_COLS], "safetensors: beta shape")

    check_eq(alpha["data_offsets"][0], 0, "safetensors: alpha starts at 0")
    check_eq(alpha["data_offsets"][1], N_ROWS * N_COLS * 4, "safetensors: alpha length")
    check_eq(beta["data_offsets"][0], N_ROWS * N_COLS * 4, "safetensors: beta follows alpha")
    check_eq(beta["data_offsets"][1], N_ROWS * N_COLS * 6, "safetensors: beta length")

    base = 8 + hlen
    data_end = base + beta["data_offsets"][1]
    check_eq(len(blob), data_end, "safetensors: the file ends where the last array ends")

    want = expected_rows()

    alpha_bytes = blob[base + alpha["data_offsets"][0]:base + alpha["data_offsets"][1]]
    beta_bytes = blob[base + beta["data_offsets"][0]:base + beta["data_offsets"][1]]

    check(np.array_equal(np.frombuffer(alpha_bytes, dtype="<f4").reshape(N_ROWS, N_COLS), want),
          "safetensors: alpha payload matches")
    check(np.array_equal(np.frombuffer(beta_bytes, dtype="<f2").reshape(N_ROWS, N_COLS),
                         want.astype(np.float16)),
          "safetensors: beta payload matches")


def check_dir(path: Path) -> None:
    check(path.is_dir(), "dir: the directory exists")
    check((path / "meta.json").is_file(), "dir: the manifest exists")

    meta = json.loads((path / "meta.json").read_text())
    names = [a["name"] for a in meta["arrays"]]
    check_eq(names, ["alpha", "beta"], "dir: manifest lists both arrays")

    want = expected_rows()

    alpha = np.fromfile(path / "alpha.f32", dtype="<f4").reshape(N_ROWS, N_COLS)
    beta = np.fromfile(path / "beta.f16", dtype="<f2").reshape(N_ROWS, N_COLS)

    check(np.array_equal(alpha, want), "dir: alpha payload matches")
    check(np.array_equal(beta, want.astype(np.float16)), "dir: beta payload matches")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/bin/test-dump-io",
                    help="the C++ writer test binary to drive")
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args()

    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="dump-format-"))
    workdir.mkdir(parents=True, exist_ok=True)

    try:
        proc = subprocess.run([args.bin, str(workdir)], capture_output=True, text=True)
        check_eq(proc.returncode, 0, f"the writer test binary succeeded (stderr: {proc.stderr[-400:]})")

        check_i8_npz(workdir / "i8.npz", "i8 npz")
        check_i8_safetensors(workdir / "i8.safetensors", "i8 safetensors")

        check_npz(workdir / "simple.npz", "npz")
        check_npz(workdir / "simple-ooo.npz", "npz out-of-order")
        check_zip64(workdir / "huge.npz")
        check_safetensors(workdir / "simple.safetensors")
        check_dir(workdir / "simple-dir")

        # the out-of-order payloads must be byte-identical to the sequential ones
        with zipfile.ZipFile(workdir / "simple.npz") as a, zipfile.ZipFile(workdir / "simple-ooo.npz") as b:
            for name in ("alpha", "beta"):
                check_eq(b.read(name), a.read(name), f"npz out-of-order: {name} payload is identical")
                check_eq(b.getinfo(name).CRC, a.getinfo(name).CRC, f"npz out-of-order: {name} crc is identical")

        check(not (workdir / "ghost.npz").exists(), "an unfinished write leaves no final file")
    finally:
        if args.workdir is None:
            shutil.rmtree(workdir, ignore_errors=True)
        else:
            # the sparse 8.8 GB archive is a hole, but keep the tree tidy anyway
            for p in workdir.glob("huge.npz"):
                p.unlink(missing_ok=True)

    if failures:
        print(f"{failures} check(s) failed", file=sys.stderr)
        return 1

    print("test-dump-format: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
