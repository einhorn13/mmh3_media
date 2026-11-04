"""Input-folder media selected in MMH3 Create's optional media tray."""
from __future__ import annotations

import json
from pathlib import Path

from .errors import MMH3ResourceError


def tray_entries(text):
    try:
        entries = json.loads(text or "[]")
    except (TypeError, ValueError) as exc:
        raise MMH3ResourceError("Invalid media tray; select the media again") from exc
    if not isinstance(entries, list):
        raise MMH3ResourceError("Media tray must contain a list of files")
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("kind") not in {"image", "video", "audio"} or not isinstance(entry.get("file"), str):
            raise MMH3ResourceError("Invalid media tray entry")
    return entries


def tray_path(name, root):
    root = Path(root).resolve()
    candidate = (root / name).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise MMH3ResourceError("Media tray files must be inside the ComfyUI input folder")
    return candidate


def tray_fingerprint(text, root):
    result = []
    for entry in tray_entries(text):
        path = tray_path(entry["file"], root)
        try:
            stat = path.stat()
            result.append((str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except FileNotFoundError:
            result.append((str(path), "missing"))
    return result


def load_tray_entry(entry, root):
    path = tray_path(entry["file"], root)
    if not path.is_file():
        raise MMH3ResourceError(f"Media tray file not found: {entry['file']}")
    if entry["kind"] == "image":
        import nodes
        try:
            return nodes.LoadImage().load_image(str(path))[0]
        except Exception as native_error:  # Foreign decoder; Pillow fallback below.
            # Some valid small or unusual images are rejected by the native
            # video-backed loader. Try Pillow before declaring them unusable.
            try:
                import logging
                import numpy as np
                import torch
                from PIL import Image, ImageOps, ImageSequence
                with Image.open(path) as image:
                    frames = []
                    shape = None
                    for frame in ImageSequence.Iterator(image):
                        rgb = np.asarray(ImageOps.exif_transpose(frame).convert("RGB"), dtype=np.float32) / 255.0
                        if shape is None:
                            shape = rgb.shape
                        if rgb.shape == shape:
                            frames.append(torch.from_numpy(rgb.copy()))
                    if not frames:
                        raise ValueError("No image frames")
                logging.getLogger(__name__).warning("Native image loader rejected %s; used Pillow instead: %s", path.name, native_error)
                return torch.stack(frames)
            except Exception as fallback_error:  # Both decoders failed; report one error.
                raise MMH3ResourceError(f"Could not read image {entry['file']}: {fallback_error}") from native_error
    if entry["kind"] == "video":
        from comfy_api.latest import InputImpl
        return InputImpl.VideoFromFile(str(path))
    from comfy_extras.nodes_audio import LoadAudio
    return LoadAudio.execute(str(path)).result[0]
