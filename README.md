# ComfyUI-StreamRIFE

Single-file, zero-dependency streaming **RIFE v4.26** frame interpolation node for ComfyUI using an asynchronous 3-stage **FFmpeg pipe**.

## Why ComfyUI-StreamRIFE?

Standard ComfyUI VFI nodes materialize the entire interpolated video as a single CPU `float32` `IMAGE` tensor (`[N, H, W, 3]`), which exceeds 64 GB RAM at 4K 60fps (`124 → 620 frames ≈ 67 GB`) and causes OOM crashes or severe swap slowdowns.

**`StreamRIFE`** bypasses the monolithic `IMAGE` tensor completely:
- **3-stage async pipeline:** `FFmpeg decode thread` ↔ `GPU FP16 RIFE (IFNet)` ↔ `FFmpeg encode thread` (bounded 4–8 frame queue)
- **Exact arbitrary FPS:** Directly computes only the needed target timestamps (e.g., `24 → 60fps` = 2.5×, no `5× → drop half` waste, **zero dropped frames**)
- **Ultra-low memory:** **~1.7 GB peak RAM** and **~3.4 GB peak VRAM** even on 4K (`4096×2304`) 5s–30s+ clips
- **Fast:** **~12.9s** for 5 seconds of 4K (`4096×2304`, `24 → 60fps`, `scale=0.5`) on RTX 5090
- **Zero temp disk I/O:** Lossless raw RGB memory pipe + lossless original audio copy (`-c:a copy`)
- **Cross-vendor:** Auto-selects `h264_nvenc` on NVIDIA CUDA GPUs and `libx264` on AMD ROCm / CPU
- **Zero external pip dependencies:** Reuses ComfyUI's built-in `torch`, `numpy`, `ffmpeg`, and `IFNet` (`rife_v4.26.safetensors`)

## Installation

1. Clone into your ComfyUI `custom_nodes` directory:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/ybshim12-ctrl/ComfyUI-StreamRIFE.git
   ```
2. Place `rife_v4.26.safetensors` in `ComfyUI/models/frame_interpolation/` (same folder used by ComfyUI's built-in `FrameInterpolationModelLoader`).
3. Ensure `ffmpeg` and `ffprobe` are on your `PATH`, then restart ComfyUI.

## Node: `Stream RIFE (FFmpeg Pipe)` (`StreamRIFE`)

| Input | Default | Description |
|---|---|---|
| `model_name` | `rife_v4.26.safetensors` | Model from `models/frame_interpolation/` |
| `target_fps` | `60.0` | Target output FPS (arbitrary FPS supported) |
| `scale` | `0.5` | Optical flow scale (`0.5` = UHD 2K flow pyramid + full 4K pixel warp; `1.0` = full-res flow) |
| `filename_prefix` | `MStudio/vfi60` | Output filename prefix under ComfyUI `output/` |
| `crf` | `19` | Quality factor (`-cq` for NVENC, `-crf` for `libx264`) |
| `codec` | `auto` | `auto` (NVIDIA `h264_nvenc` / AMD `libx264`), `h264_nvenc`, or `libx264` |
| `video_file` *(optional)* | `""` | Input video filename in ComfyUI `input/` or absolute path (recommended for 4K streaming) |
| `images` *(optional)* | — | Optional ComfyUI `IMAGE` batch input (streams out to FFmpeg pipe without allocating an output tensor) |
| `audio` *(optional)* | — | Optional ComfyUI `AUDIO` input when using `images` |
| `source_fps` *(optional)* | `24.0` | Source FPS when using `images` (auto-probed when using `video_file`) |

## License

MIT
