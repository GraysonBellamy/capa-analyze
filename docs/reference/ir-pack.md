---
description: The packed IR file of a CAPA run - a lossless copy of the camera's .csq in about a quarter of the space - and the repack.json record that goes with it.
---

# Packed IR files

A run's IR file (`video/ir_cam0.csq`) is about 15 GB. `capa-analyze ir pack`
writes a lossless copy of it, `ir_cam0.irpack.h5`, three to four times
smaller, and proves that the copy holds every byte: it rebuilds the original
from the copy and compares the SHA-256 with the run's seal. Only when asked
does it delete the original. capa-analyze reads and processes a run from
either file with the same numbers.

## Commands

```sh
capa-analyze ir info <bundle>                 # the IR file and whether it is packed
capa-analyze ir pack <bundle>                 # write the packed copy beside the original
capa-analyze ir pack <bundle> --replace       # ... and delete the original once checked
capa-analyze ir pack <bundle> --out <folder>  # write the copy to <folder>/<run_id>/ instead
capa-analyze ir verify <bundle>               # rebuild the original and compare with the seal
capa-analyze ir unpack <bundle>               # restore the original, checked against the seal
capa-analyze verify <bundle> --full           # the whole seal, a replaced file through its copy
capa-analyze ir clip <bundle> --start 600 --end 660 --to h5 --out clips/   # 60 s of frames
```

`ir clip` writes the frames whose clock row lies in a window of run seconds,
from the original or the packed copy: as HDF5 (`/counts` raw counts,
`/frame`, `/t_s`, `/counter`, the first frame's constants and the source's
seal entry in the attributes), or as a `.csq` of the original records byte
for byte (whether FLIR's software opens such a clip is not verified).

In CAPA Analyzer, File, Pack IR file… packs the open run's file beside the
original as a job, with progress and cancel. The original stays. Replacing it,
which deletes the original, is only on the command line (`ir pack --replace`)
until that has been tried on Windows and on the lab's storage.

`ir pack` refuses a bundle without a seal, a file the seal does not list, and
a missing file. It hashes the original while it packs it: a file that fails
its own seal is never packed. The copy is written as
`ir_cam0.irpack.h5.partial` and takes its name only after the rebuilt bytes
matched the seal. A cancelled or failed pack removes the partial file; one
left by a process that was killed is removed by the next pack. The run's
`manifest.json` and `manifest.sha256` are never changed.

`--replace` on a bundle packed earlier checks the copy again before it deletes
the original. `--out` writes nothing into the bundle; check such a copy with
`ir verify <bundle> --packed <file>`.

On a laptop with an NVMe disk, RO-70's 15.0 GB file packed to 4.26 GB (3.5×
smaller) in 103 s, 62 s to pack and 37 s to rebuild and check, with 274 MB of
memory.

## The packed file

HDF5, readable by any HDF5 tool with the bitshuffle filter plugin
([hdf5plugin](https://github.com/silx-kit/hdf5plugin) in Python). Format
version 1:

| Path | Type | Holds |
|---|---|---|
| `/counts` | uint16, `(frames, height, width)` | every physical frame, with or without a clock row; chunks of 32 frames; in each chunk every frame but the first is stored as its difference from the previous frame (uint16 wraparound); bitshuffle + zstd level 5, Fletcher-32 checksum per chunk |
| `/record_bytes` | uint8, one stream | every byte of the original that is not a count, as `frames + 1` segments: before the first frame's counts, between frames, after the last (with any trailing partial record); a segment as long as `/record_template` is stored as its XOR with it; zstd, Fletcher-32 |
| `/record_template` | uint8 | the bytes between the first two frames' counts |
| `/layout/segment_lengths` | int64, `frames + 1` | length of each segment |
| `/layout/record_offsets` | int64, `frames` | where each record started in the original |
| `/layout/counters` | int64, `frames` | the camera's 16-bit frame counter of each record |

Root attributes: `format` (`capa-analyze irpack`), `format_version`,
`source_name`, `source_size`, `source_sha256`, `frames`, `width`, `height`,
`chunk_frames`, `counts_transform`, `counts_filters`,
`record_bytes_transform`, `creator`, `record_version`, `raw_subtype`,
`tail_bytes`, `tail_error`, `camera` (the first record's camera constants as
JSON), `created_utc`, `tool`, `versions` (h5py, HDF5, hdf5plugin, NumPy).

Rebuilding the original without capa-analyze:

```python
import h5py, hdf5plugin, numpy as np

with h5py.File("ir_cam0.irpack.h5") as f, open("ir_cam0.csq", "wb") as out:
    n, c = f.attrs["frames"], f.attrs["chunk_frames"]
    lengths = f["layout/segment_lengths"][...]
    starts = np.concatenate(([0], np.cumsum(lengths)))
    template = f["record_template"][...]
    rb = f["record_bytes"]

    def segment(k):
        s = rb[starts[k] : starts[k + 1]]
        return (s ^ template if s.size == template.size else s).tobytes()

    for c0 in range(0, n, c):
        frames = np.cumsum(f["counts"][c0 : c0 + c], axis=0, dtype=np.uint16)
        for j, frame in enumerate(frames):
            out.write(segment(c0 + j))
            out.write(frame.astype("<u2").tobytes())
    out.write(segment(n))
```

## `repack.json`

Written at the bundle root (or beside a copy made with `--out`). One entry
per packed file:

```json
{
  "format": "capa-analyze repack",
  "version": 1,
  "entries": [
    {
      "original": {"path": "video/ir_cam0.csq", "size": 14954965420, "sha256": "…"},
      "packed": {"path": "video/ir_cam0.irpack.h5", "size": 4400000000, "sha256": "…"},
      "format": "capa-analyze irpack",
      "format_version": 1,
      "frames": 95155,
      "tool": "capa-analyze 0.1.0",
      "packed_utc": "2026-11-20T21:00:00+00:00",
      "operator": "gbellamy",
      "verification": {
        "method": "original rebuilt from the packed file; SHA-256 compared with the seal",
        "result": "passed",
        "verified_utc": "2026-11-20T21:02:00+00:00"
      },
      "replaced": false
    }
  ]
}
```

`original.sha256` is the seal's entry. `replaced` becomes true (with
`replaced_utc`) when the original is deleted and false again (with
`restored_utc`) when `ir unpack` restores it. A copy made with `--out` also
records `bundle`, and its `packed.path` is absolute.

capa's own `catalog verify` reports the IR file missing from a bundle whose
original was replaced until it learns to read this file.
