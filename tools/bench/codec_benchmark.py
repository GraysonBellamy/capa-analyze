"""Lossless compression benchmark on real bundle IR frames (uint16 320x240)."""
import sys, time, struct, os, subprocess, shutil
import numpy as np
import imagecodecs as ic

F = sys.argv[1]
FIRST, STRIDE, PAY = 182164, 157164, 3532 + 32
H, W = 240, 320
mm = np.memmap(F, dtype=np.uint8, mode="r")
def frame(i):
    b = (0 if i == 0 else FIRST + (i - 1) * STRIDE) + (28532 + 32 if i == 0 else PAY)
    return np.frombuffer(mm[b:b + H * W * 2], dtype="<u2").reshape(H, W)
NSEG = 256
starts = [300, 8000, 25000, 50000, 70000, 90000]   # baseline, early heat, rising, peak, late, cooldown
segs = [np.stack([frame(i) for i in range(s, s + NSEG)]) for s in starts]
cube = np.concatenate(segs)
raw_bytes = cube.nbytes
print(f"sample: {cube.shape[0]} frames, {raw_bytes/1e6:.0f} MB raw counts; count range {cube.min()}..{cube.max()}")
hdr = STRIDE - H * W * 2
print(f"per-frame header overhead in .csq: {hdr} bytes ({100*hdr/STRIDE:.1f} % of file)")

def report(name, enc_bytes, t_enc, t_dec, n=cube.shape[0]):
    print(f"{name:44s} ratio {raw_bytes/enc_bytes:5.2f}  enc {n/t_enc:7.0f} fps  dec {n/t_dec:7.0f} fps")

def per_frame(name, enc, dec):
    t = time.perf_counter(); blobs = [enc(f) for f in cube]; te = time.perf_counter() - t
    t = time.perf_counter(); out = [dec(b) for b in blobs]; td = time.perf_counter() - t
    assert all(np.array_equal(a, b) for a, b in zip(out, cube)), name
    report(name, sum(len(b) for b in blobs), te, td)

def chunked(name, n, enc, dec, delta=False):
    tot = 0; te = td = 0.0
    for seg in segs:
        for k in range(0, NSEG, n):
            c = np.ascontiguousarray(seg[k:k + n])
            t = time.perf_counter()
            x = c
            if delta:
                x = c.copy(); x[1:] = c[1:] - c[:-1]          # uint16 wraparound, exactly invertible
            b = enc(x); te += time.perf_counter() - t
            t = time.perf_counter()
            y = np.frombuffer(dec(b), dtype="<u2").reshape(c.shape)
            if delta:
                y = np.cumsum(y, axis=0, dtype=np.uint16)
            td += time.perf_counter() - t
            assert np.array_equal(y, c), name
            tot += len(b)
    report(name, tot, te, td)

per_frame("JPEG-LS per frame (FLIR's own scheme)", lambda f: ic.jpegls_encode(f), lambda b: ic.jpegls_decode(b))
per_frame("zstd-3 per frame, no filter", lambda f: ic.zstd_encode(f.tobytes(), level=3), lambda b: np.frombuffer(ic.zstd_decode(b), "<u2").reshape(H, W))
per_frame("PNG 16-bit per frame", lambda f: ic.png_encode(f, level=6), lambda b: ic.png_decode(b))
try:
    per_frame("JPEG 2000 lossless per frame", lambda f: ic.jpeg2k_encode(f, level=0, reversible=True), lambda b: ic.jpeg2k_decode(b))
except Exception as e: print("jpeg2k skipped:", e)
try:
    per_frame("JPEG XL lossless per frame (effort 3)", lambda f: ic.jpegxl_encode(f, lossless=True, effort=3), lambda b: ic.jpegxl_decode(b))
except Exception as e: print("jpegxl skipped:", e)
def bs_zstd(x, lvl=5):
    return ic.zstd_encode(ic.bitshuffle_encode(np.ascontiguousarray(x)).tobytes(), level=lvl)
def bs_zstd_dec_factory(shape):
    def dec(b):
        raw = np.frombuffer(ic.zstd_decode(b), dtype="<u2").reshape(shape)
        return ic.bitshuffle_decode(raw).tobytes()
    return dec
def bs_lz4(x):
    return ic.lz4_encode(ic.bitshuffle_encode(np.ascontiguousarray(x)).tobytes())
def bs_lz4_dec_factory(shape):
    def dec(b):
        raw = np.frombuffer(ic.lz4_decode(b), dtype="<u2").reshape(shape)
        return ic.bitshuffle_decode(raw).tobytes()
    return dec
for n in (1, 32):
    shape = (n, H, W)
    chunked(f"bitshuffle+zstd-5, {n}-frame chunks", n, bs_zstd, bs_zstd_dec_factory(shape))
    chunked(f"bitshuffle+lz4, {n}-frame chunks", n, bs_lz4, bs_lz4_dec_factory(shape))
    if n > 1:
        chunked(f"  frame difference + bitshuffle+zstd-5", n, bs_zstd, bs_zstd_dec_factory(shape), delta=True)
        chunked(f"  frame difference + bitshuffle+lz4", n, bs_lz4, bs_lz4_dec_factory(shape), delta=True)
# spatial predictor then temporal: JPEG-LS on frame-difference is not valid (wraparound), so test
# JPEG-LS of the 32-frame temporal mean removed is skipped; instead test zstd-19 ceiling on shuffled diff
chunked("  frame difference + bitshuffle+zstd-19 (ceiling)", 32, lambda x: bs_zstd(x, 19), bs_zstd_dec_factory((32, H, W)), delta=True)

# FFV1 (lossless archival video codec), intra-only so every frame is a seek point
if shutil.which("ffmpeg"):
    out = "ffv1.mkv"
    t = time.perf_counter()
    p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray16le", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                        "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "4", "-slicecrc", "1", "-threads", "1", out], input=cube.tobytes())
    te = time.perf_counter() - t
    t = time.perf_counter()
    q = subprocess.run(["ffmpeg", "-loglevel", "error", "-threads", "1", "-i", out, "-f", "rawvideo", "-pix_fmt", "gray16le", "-"], capture_output=True)
    td = time.perf_counter() - t
    assert q.stdout == cube.tobytes(), "ffv1 not lossless"
    report("FFV1 in Matroska (intra-only, CRC per slice)", os.path.getsize(out), te, td)
else:
    print("ffmpeg not found; FFV1 skipped")

# raw read speed for reference
t = time.perf_counter(); _ = [frame(i).copy() for i in range(40000, 40000 + 1536)]; print(f"{'uncompressed .csq direct read':44s} ratio  1.00  dec {1536/(time.perf_counter()-t):7.0f} fps")
