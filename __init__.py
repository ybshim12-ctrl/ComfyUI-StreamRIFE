"""
ComfyUI-StreamRIFE — Single-file streaming RIFE v4.26 + async FFmpeg pipe node for ComfyUI.

Eliminates ComfyUI's CPU float32 IMAGE tensor RAM explosion at 4K 60fps:
- Streams 1 frame at a time: FFmpeg decode -> GPU fp16 RIFE -> async FFmpeg encode (~1.7 GB peak RAM, ~3.4 GB VRAM).
- Computes only exact target_fps timesteps directly (e.g. 24->60fps = 2.5x, zero dropped frames, zero temp files).
- Auto-selects h264_nvenc on NVIDIA CUDA GPUs and libx264 on AMD ROCm / CPU.
- Zero external pip dependencies beyond standard ComfyUI (torch, numpy, ffmpeg, IFNet).
"""

import json
import os
import queue
import subprocess
import tempfile
import threading
import wave

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management as model_management
import comfy.utils
import folder_paths
from comfy_extras.frame_interpolation_models.ifnet import IFNet, detect_rife_config


_NVENC_AVAILABLE = None


def _has_nvenc() -> bool:
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE
    try:
        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            _NVENC_AVAILABLE = False
            return False
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        _NVENC_AVAILABLE = "h264_nvenc" in out
    except Exception:
        _NVENC_AVAILABLE = False
    return _NVENC_AVAILABLE


def _ffprobe_video(path: str):
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames",
            "-of", "json", path,
        ],
        text=True,
        timeout=30,
    )
    st = json.loads(out)["streams"][0]
    w = int(st["width"])
    h = int(st["height"])
    rate_str = st.get("avg_frame_rate") or st.get("r_frame_rate") or "24/1"
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        fps = float(num) / float(den) if float(den) else 24.0
    else:
        fps = float(rate_str)
    if fps <= 0 or fps > 240:
        fps = 24.0
    return w, h, fps


def _video_has_audio(path: str) -> bool:
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=codec_type", "-of", "csv=p=0", path,
            ],
            text=True,
            timeout=15,
        ).strip()
        return bool(out)
    except Exception:
        return False


def _write_comfy_audio_wav(audio: dict, wav_path: str) -> bool:
    if not audio or not isinstance(audio, dict):
        return False
    wf = audio.get("waveform")
    sr = int(audio.get("sample_rate", 44100))
    if wf is None:
        return False
    arr = wf.detach().cpu().float().numpy()
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] == 0:
        return False
    pcm = np.clip(arr.T, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(pcm16.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())
    return True


def _load_rife_ifnet(model_path: str, device: torch.device, dtype: torch.dtype, scale: float) -> IFNet:
    sd = comfy.utils.load_torch_file(model_path, safe_load=True)
    sd = comfy.utils.state_dict_prefix_replace(sd, {"module.": "", "flownet.": ""})
    key_map = {}
    for k in sd:
        for i in range(5):
            if k.startswith(f"block{i}."):
                key_map[k] = f"blocks.{i}.{k[len(f'block{i}.'):]}"
                break
    if key_map:
        sd = {key_map.get(k, k): v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not k.startswith(("teacher.", "caltime."))}

    head_ch, channels = detect_rife_config(sd)
    model = IFNet(head_ch=head_ch, channels=channels)
    model.load_state_dict(sd)

    # UHD optical flow scale: scale=0.5 -> [32, 16, 8, 4, 2] (2K flow pyramid, full 4K pixel warp)
    mult = max(1, int(round(1.0 / max(scale, 0.25))))
    model.scale_list = [16 * mult, 8 * mult, 4 * mult, 2 * mult, 1 * mult]
    model.eval().to(device=device, dtype=dtype)
    return model


def _pad_to_64(t: torch.Tensor) -> torch.Tensor:
    _, _, H, W = t.shape
    pad_h = (64 - H % 64) % 64
    pad_w = (64 - W % 64) % 64
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    return t


def _resolve_video_path(video_file: str) -> str:
    vf = (video_file or "").strip()
    if not vf:
        return ""
    if os.path.isabs(vf) and os.path.exists(vf):
        return vf
    cand = os.path.join(folder_paths.get_input_directory(), vf)
    if os.path.exists(cand):
        return cand
    cand_out = os.path.join(folder_paths.get_output_directory(), vf)
    if os.path.exists(cand_out):
        return cand_out
    raise FileNotFoundError(f"StreamRIFE: video_file not found: {vf}")


def _build_encode_cmd(W: int, H: int, target_fps: float, out_path: str, codec: str, crf: int,
                      audio_src: str = "", audio_copy: bool = True) -> list:
    use_nvenc = (codec == "h264_nvenc") or (codec == "auto" and _has_nvenc())
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", f"{target_fps:g}",
        "-i", "pipe:0",
    ]
    if audio_src:
        cmd += ["-i", audio_src, "-map", "0:v:0", "-map", "1:a:0"]
        if audio_copy:
            cmd += ["-c:a", "copy"]
        else:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-shortest"]
    if use_nvenc:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(crf), "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p"]
    cmd += ["-movflags", "+faststart", out_path]
    return cmd


class StreamRIFE:
    @classmethod
    def INPUT_TYPES(cls):
        models = folder_paths.get_filename_list("frame_interpolation") or ["rife_v4.26.safetensors"]
        return {
            "required": {
                "model_name": (models, {"default": "rife_v4.26.safetensors" if "rife_v4.26.safetensors" in models else models[0]}),
                "target_fps": ("FLOAT", {"default": 60.0, "min": 1.0, "max": 240.0, "step": 0.1}),
                "scale": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 2.0, "step": 0.25}),
                "filename_prefix": ("STRING", {"default": "MStudio/vfi60"}),
                "crf": ("INT", {"default": 19, "min": 0, "max": 51}),
                "codec": (["auto", "h264_nvenc", "libx264"], {"default": "auto"}),
            },
            "optional": {
                "video_file": ("STRING", {"default": ""}),
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "source_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    FUNCTION = "execute"
    OUTPUT_NODE = True
    CATEGORY = "video/interpolation"

    @torch.inference_mode()
    def execute(
        self,
        model_name: str,
        target_fps: float = 60.0,
        scale: float = 0.5,
        filename_prefix: str = "MStudio/vfi60",
        crf: int = 19,
        codec: str = "auto",
        video_file: str = "",
        images=None,
        audio=None,
        source_fps: float = 24.0,
    ):
        src_path = _resolve_video_path(video_file) if (images is None and video_file) else ""
        if images is None and not src_path:
            raise ValueError("StreamRIFE requires either 'images' or 'video_file'.")

        model_management.unload_all_models()
        model_management.soft_empty_cache()

        device = model_management.get_torch_device()
        dtype = torch.float16 if model_management.should_use_fp16(device) else torch.float32
        model_path = folder_paths.get_full_path_or_raise("frame_interpolation", model_name)
        model = _load_rife_ifnet(model_path, device, dtype, scale)

        out_dir = folder_paths.get_output_directory()
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, out_dir
        )
        os.makedirs(full_output_folder, exist_ok=True)
        out_name = f"{filename}_{counter:05}_.mp4"
        out_path = os.path.join(full_output_folder, out_name)

        temp_wav = ""
        audio_src = ""
        audio_copy = True
        dec = None

        if src_path:
            W, H, src_fps = _ffprobe_video(src_path)
            if _video_has_audio(src_path):
                audio_src = src_path
                audio_copy = True
        else:
            H, W = int(images.shape[1]), int(images.shape[2])
            src_fps = float(source_fps) if source_fps > 0 else 24.0
            if audio is not None:
                fd, temp_wav = tempfile.mkstemp(suffix=".wav", prefix="stream_rife_")
                os.close(fd)
                if _write_comfy_audio_wav(audio, temp_wav):
                    audio_src = temp_wav
                    audio_copy = False

        frame_bytes = W * H * 3
        enc_cmd = _build_encode_cmd(W, H, target_fps, out_path, codec, crf, audio_src, audio_copy)
        enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=1024 * 1024)

        read_q: queue.Queue = queue.Queue(maxsize=4)
        write_q: queue.Queue = queue.Queue(maxsize=8)
        errors = []

        if src_path:
            dec_cmd = ["ffmpeg", "-v", "error", "-i", src_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
            dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=1024 * 1024)

            def reader_fn():
                try:
                    while True:
                        buf = bytearray(frame_bytes)
                        mv = memoryview(buf)
                        got = 0
                        while got < frame_bytes:
                            chunk = dec.stdout.read(frame_bytes - got)
                            if not chunk:
                                break
                            mv[got:got + len(chunk)] = chunk
                            got += len(chunk)
                        if got < frame_bytes:
                            break
                        read_q.put(buf)
                except Exception as e:
                    errors.append(e)
                finally:
                    read_q.put(None)
        else:
            num_in = int(images.shape[0])

            def reader_fn():
                try:
                    for i in range(num_in):
                        arr = (images[i].clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
                        read_q.put(arr.tobytes())
                except Exception as e:
                    errors.append(e)
                finally:
                    read_q.put(None)

        def writer_fn():
            try:
                while True:
                    item = write_q.get()
                    if item is None:
                        break
                    enc.stdin.write(item)
            except Exception as e:
                errors.append(e)
            finally:
                try:
                    enc.stdin.close()
                except Exception:
                    pass

        th_r = threading.Thread(target=reader_fn, daemon=True)
        th_w = threading.Thread(target=writer_fn, daemon=True)
        th_r.start()
        th_w.start()

        try:
            def to_gpu(raw_buf):
                t = torch.frombuffer(bytearray(raw_buf) if isinstance(raw_buf, bytes) else raw_buf, dtype=torch.uint8)
                t = t.view(H, W, 3).to(device=device, non_blocking=True)
                t = t.permute(2, 0, 1).unsqueeze(0).to(dtype=dtype).div_(255.0)
                return _pad_to_64(t)

            raw0 = read_q.get()
            if raw0 is None:
                raise RuntimeError("StreamRIFE: empty input video/images")

            prev_raw = raw0
            prev_t = to_gpu(raw0)
            prev_feat = model.extract_features(prev_t)
            pH, pW = prev_t.shape[2], prev_t.shape[3]

            step = src_fps / target_fps
            out_k = 0
            pair_idx = 0

            while True:
                raw1 = read_q.get()
                if raw1 is None:
                    if abs(out_k * step - pair_idx) < 1e-3:
                        write_q.put(prev_raw)
                    break

                pair_t_list = []
                emit_plan = []
                while True:
                    pos = out_k * step
                    if pos >= pair_idx + 1.0 - 1e-4:
                        break
                    t = pos - pair_idx
                    if t < 1e-4:
                        emit_plan.append(("raw0", -1))
                    elif 1.0 - t < 1e-4:
                        emit_plan.append(("raw1", -1))
                    else:
                        emit_plan.append(("interp", len(pair_t_list)))
                        pair_t_list.append(t)
                    out_k += 1

                curr_t = to_gpu(raw1)
                curr_feat = model.extract_features(curr_t)

                mids_bytes = []
                if pair_t_list:
                    cache = {"img0": prev_feat, "img1": curr_feat}
                    B = len(pair_t_list)
                    ts = torch.tensor(pair_t_list, device=device, dtype=dtype).view(B, 1, 1, 1).expand(-1, 1, pH, pW)
                    mids = model(prev_t.expand(B, -1, -1, -1), curr_t.expand(B, -1, -1, -1), timestep=ts, cache=cache)
                    u8 = mids[:, :, :H, :W].clamp_(0.0, 1.0).mul_(255.0).add_(0.5).to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
                    for b in range(B):
                        mids_bytes.append(u8[b].tobytes())

                for kind, slot in emit_plan:
                    if kind == "raw0":
                        write_q.put(prev_raw)
                    elif kind == "raw1":
                        write_q.put(raw1)
                    else:
                        write_q.put(mids_bytes[slot])

                prev_raw = raw1
                prev_t = curr_t
                prev_feat = curr_feat
                pair_idx += 1
        finally:
            write_q.put(None)
            th_r.join(timeout=30)
            th_w.join(timeout=60)
            if dec is not None:
                try:
                    dec.stdout.close()
                except Exception:
                    pass
                dec.wait(timeout=15)
            enc.wait(timeout=60)
            del model
            model_management.soft_empty_cache()
            if temp_wav and os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except OSError:
                    pass

        if errors:
            raise RuntimeError(f"StreamRIFE pipe error: {errors[0]}")
        if enc.returncode != 0:
            raise RuntimeError(f"StreamRIFE ffmpeg encode failed (code={enc.returncode})")

        return {
            "ui": {
                "gifs": [
                    {
                        "filename": out_name,
                        "subfolder": subfolder,
                        "type": "output",
                        "format": "video/h264-mp4",
                        "frame_rate": target_fps,
                    }
                ]
            },
            "result": (out_path,),
        }


NODE_CLASS_MAPPINGS = {
    "StreamRIFE": StreamRIFE,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StreamRIFE": "Stream RIFE (FFmpeg Pipe)",
}
