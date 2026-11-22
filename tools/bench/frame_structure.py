import sys, numpy as np, imagecodecs as ic, time
F = sys.argv[1]
FIRST, STRIDE, PAY = 182164, 157164, 3532 + 32
H, W = 240, 320
mm = np.memmap(F, dtype=np.uint8, mode="r")
def frame(i):
    b = (0 if i == 0 else FIRST + (i - 1) * STRIDE) + (28532 + 32 if i == 0 else PAY)
    return np.frombuffer(mm[b:b + H * W * 2], dtype="<u2").reshape(H, W)
f = frame(50000).astype(np.int64)
print("2x2 block replication exact?", all(np.array_equal(f[a::2, b::2], f[0::2, 0::2]) for a in (0,1) for b in (0,1)))
for (a, b) in ((0,1),(1,0),(1,1)):
    d = f[a::2, b::2] - f[0::2, 0::2]; print(f"  phase {a},{b} minus phase 0,0: mean {d.mean():.2f}, sd {d.std():.2f}")
# is it a linear interpolation of one phase? test: odd columns == average of neighbouring even columns
e = f[:, 0::2]; o = f[:, 1::2]
pred = (e[:, :-1] + e[:, 1:]) / 2
print("  odd column vs mean of even neighbours: resid sd %.2f (vs odd-even sd %.2f)" % ((o[:, :-1] - pred).std(), (o - e).std()))
e = f[0::2, :]; o = f[1::2, :]
pred = (e[:-1] + e[1:]) / 2
print("  odd row vs mean of even neighbours:    resid sd %.2f" % ((o[:-1] - pred).std()))
# temporal: duplicates and difference size
idx = list(range(50000, 50400))
fr = np.stack([frame(i) for i in idx]).astype(np.int64)
d = np.diff(fr, axis=0)
print("consecutive identical frames: %d of %d; frame-to-frame diff sd %.2f counts; fraction of zero diffs %.2f" % (int((np.abs(d).reshape(len(d), -1).max(1) == 0).sum()), len(d), d.std(), (d == 0).mean()))
print("spatial noise proxy (horizontal neighbour diff sd): %.2f counts" % np.diff(fr[0], axis=1).std())
# chunk-size sweep for the temporal scheme on a peak segment and a cold segment
def enc(x): return ic.zstd_encode(ic.bitshuffle_encode(np.ascontiguousarray(x)).tobytes(), level=5)
for name, s0 in (("baseline (cold)", 300), ("peak", 50000), ("cooldown", 90000)):
    seg = np.stack([frame(i) for i in range(s0, s0 + 512)])
    out = []
    for n in (8, 32, 128, 512):
        tot = 0
        for k in range(0, 512, n):
            c = seg[k:k+n].copy(); x = c.copy(); x[1:] = c[1:] - c[:-1]; tot += len(enc(x))
        out.append(f"{n}: {seg.nbytes/tot:.2f}")
    jl = sum(len(ic.jpegls_encode(g)) for g in seg)
    print(f"{name:16s} temporal scheme ratio by chunk frames -> " + ", ".join(out) + f" | JPEG-LS {seg.nbytes/jl:.2f}")
