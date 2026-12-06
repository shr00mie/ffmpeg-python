# Changelog

## 0.3.0

### Added (CUDA / NVENC surface)

- `input_cuda` — CUDA hwaccel input with frames kept on GPU by default
- `input_cuvid` — explicit `*_cuvid` decoder input for decoder-specific options
- `output_nvenc` / `nvenc_encode_args` / `nvenc_codec_name` — NVENC encode helpers (`h264` / `hevc` / `av1`)
- CUDA filters: `hwupload_cuda`, `hwupload`, `hwdownload`, `format`, `scale_cuda`, `overlay_cuda`, `colorspace_cuda`, `yadif_cuda`, `bwdif_cuda`
- `cuda_device` — `-init_hw_device` / `-filter_hw_device` convenience
- Constants: `NVENC_PRESETS` (`p1`–`p7`), common `NVENC_RC_*` / `NVENC_TUNE_*` names

### Deprecated (clear warnings; no silent removals)

- **Python 2.7** — soft-deprecated; still importable, removal planned for a future major bump
- **`overlay(..., rgb=...)`** — emits `DeprecationWarning`; use FFmpeg’s `format=` option instead
- **Legacy NVENC presets** (`slow`, `medium`, `fast`, `hq`, …) via `nvenc_encode_args` / `output_nvenc` — warn; prefer `p1`–`p7`
- **Deprecated NVENC RC modes** (`vbr_2pass`, `vbr_minqp`, `ll_2pass_*`, …) — warn; prefer `vbr` / `cbr` / `constqp` (+ `cq` / bitrate)

### Intentionally not wrapped / pruned from the CUDA surface

- **NPP filters** (`scale_npp`, etc.) — superseded for daily use by `scale_cuda`; require nonfree `--enable-libnpp` builds
- Obscure CUDA filters beyond everyday encode/decode/scale/overlay/deinterlace — still available via `.filter('name', ...)`

### Docs

- README CUDA quickstart and compatibility/deprecations section
- Example: `examples/cuda_nvenc.py`
