# Benchmarks

These scripts check the direct IR read against the FLIR SDK and measure
lossless compression of IR frames, the basis of the packed IR file. They are
kept so the numbers can be rerun. They are not part of the package and are not
run in CI.

The scripts read the bundle's IR file only. Each runs on
one core in well under five minutes.

| Script | Measures | Run with |
|---|---|---|
| `sdk_vs_direct.py` | direct read of a `.csq` against the FLIR File Science SDK: counts, frame times, factory temperature | the capa-tools environment, the only place the SDK installs: `cd ../capa-tools && .venv/bin/python <path>/sdk_vs_direct.py <bundle>/video/ir_cam0.csq` |
| `sdk_vs_reader.py` | capa_analyze's IR reader against the SDK on the same frames: counts, counter, frame times | two steps: `uv run python tools/bench/sdk_vs_reader.py dump <bundle> out.npz` here, then `.venv/bin/python <path>/sdk_vs_reader.py compare <bundle> out.npz` in capa-tools |
| `codec_benchmark.py` | lossless codecs on 1 536 frames: size ratio, encode and decode speed | `uv run --no-project --python 3.12 --with imagecodecs --with numpy python codec_benchmark.py <csq>` (needs ffmpeg for the FFV1 row) |
| `frame_structure.py` | whether frames are an upsample, how much consecutive frames differ, ratio by run phase and chunk size | same as above |
| `hdf5_layouts.py` | HDF5 layouts with standard filters and with the frame-difference transform, including the restore step | `uv run --no-project --python 3.12 --with h5py --with hdf5plugin --with numpy python hdf5_layouts.py <csq>` |

`sdk_vs_direct.py` also documents the byte layout of the recorded file in its
docstring. It is the starting point for `capa_analyze.ir.fff`.

The offsets in these scripts assume the recording profile of the UMD CAPA
(FLIR E40, 320×240, Atlas 2.19.0, compression off).
