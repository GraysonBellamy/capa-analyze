import sys, os, time, numpy as np, h5py, hdf5plugin
F = sys.argv[1]
FIRST, STRIDE, PAY = 182164, 157164, 3532 + 32
H, W = 240, 320
mm = np.memmap(F, dtype=np.uint8, mode="r")
def frame(i):
    b = (0 if i == 0 else FIRST + (i - 1) * STRIDE) + (28532 + 32 if i == 0 else PAY)
    return np.frombuffer(mm[b:b + H * W * 2], dtype="<u2").reshape(H, W)
# one contiguous stretch through the hot part of the run, 4096 frames (~137 s)
N = 4096
cube = np.stack([frame(i) for i in range(48000, 48000 + N)])
raw = cube.nbytes
rng = np.random.default_rng(1); picks = rng.integers(0, N, 300)
def run(name, data, chunks, time_axis, restore=None, **filt):
    p = "t.h5"
    t = time.perf_counter()
    with h5py.File(p, "w") as f:
        f.create_dataset("counts", data=data, chunks=chunks, **filt)
    te = time.perf_counter() - t
    sz = os.path.getsize(p)
    with h5py.File(p, "r") as f:
        d = f["counts"]
        t = time.perf_counter(); out = d[...]
        if restore is not None:                      # undo the per-chunk frame difference
            c = restore
            out = np.cumsum(out.reshape(N // c, c, H, W), axis=1, dtype=np.uint16).reshape(N, H, W)
            assert np.array_equal(out, cube)
        else:
            assert np.array_equal(out, data)
        td = time.perf_counter() - t
        t = time.perf_counter()
        for i in picks:
            if restore is not None:                  # a frame needs its chunk prefix summed
                k0 = (i // restore) * restore
                fr = np.cumsum(d[k0:i + 1], axis=0, dtype=np.uint16)[-1]
                assert np.array_equal(fr, cube[i])
            else:
                _ = d[i] if time_axis == 0 else d[:, :, i]
        tr = (time.perf_counter() - t) / len(picks) * 1e3
    print(f"{name:58s} ratio {raw/sz:5.2f}  write {N/te:6.0f} fps  read-all {N/td:6.0f} fps  random frame {tr:5.1f} ms")
C = 32
run("frames-first (t,y,x), chunk 32 frames, bitshuffle+zstd", cube, (C, H, W), 0, **hdf5plugin.Bitshuffle(cname="zstd", clevel=5))
tl = np.ascontiguousarray(np.moveaxis(cube, 0, -1))
run("time-last (y,x,t), chunk 32 frames, bitshuffle+zstd", tl, (H, W, C), 2, **hdf5plugin.Bitshuffle(cname="zstd", clevel=5))
run("time-last (y,x,t), chunk 64 frames, bitshuffle+zstd", tl, (H, W, 64), 2, **hdf5plugin.Bitshuffle(cname="zstd", clevel=5))
run("time-last (y,x,t), chunk 32 frames, bitshuffle+lz4", tl, (H, W, C), 2, **hdf5plugin.Bitshuffle(cname="lz4"))
run("time-last, chunk 32, blosc2 bitshuffle+zstd", tl, (H, W, C), 2, **hdf5plugin.Blosc2(cname="zstd", clevel=5, filters=hdf5plugin.Blosc2.BITSHUFFLE))
run("time-last, chunk 32, gzip-4 + shuffle (no plugin needed)", tl, (H, W, C), 2, compression="gzip", compression_opts=4, shuffle=True)
# explicit per-chunk frame difference stored as the dataset values (custom transform), for comparison
d = cube.copy().reshape(N // C, C, H, W); d[:, 1:] = d[:, 1:] - d[:, :-1]; d = d.reshape(N, H, W)
run("frames-first, per-chunk frame difference, bitshuffle+zstd (restored)", d, (C, H, W), 0, restore=C, **hdf5plugin.Bitshuffle(cname="zstd", clevel=5))
