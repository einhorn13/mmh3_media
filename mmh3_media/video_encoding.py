"""Shared diagnostics for native ComfyUI video encoding failures."""
from __future__ import annotations

from .errors import MMH3ResourceError


def save_video(video, path, **options):
    from av.error import FFmpegError

    try:
        return video.save_to(str(path), **options)
    except FFmpegError as exc:
        # Only diagnose the encoder failure we understand. File copies/remuxes
        # and successful saves must not materialize components for inspection.
        if 'avcodec_open2("libx264"' not in str(exc):
            raise
        try:
            width, height = video.get_dimensions()
        except Exception:  # Diagnosis failed; surface the original encoder error.
            raise exc from None
        if width % 2 or height % 2:
            raise MMH3ResourceError(
                f"Cannot encode VIDEO {width}x{height}: H.264 YUV 4:2:0 requires "
                "even width and height. In Scale Image to Total Pixels, set "
                "resolution_steps to 2 (or another even number), or resize to "
                "even dimensions before Create Video. "
                f"Original encoder error: {exc}"
            ) from exc
        raise
