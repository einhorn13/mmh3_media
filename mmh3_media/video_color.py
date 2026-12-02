"""BT.709 limited-range 8-bit YUV 4:2:0 shared by every MMH3 streaming encoder.

RGB is converted on the tensor's own device (CUDA for decoders, CPU for stitch/import),
so encoders receive yuv420p and swscale never guesses a BT.601 matrix. Streams and
frames carry explicit bt709/tv tags, so players do not guess either.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .errors import MMH3ResourceError

BT709 = 1  # AVCOL_SPC_BT709 == AVCOL_PRI_BT709 == AVCOL_TRC_BT709
TV_RANGE = 1  # AVCOL_RANGE_MPEG
PIXEL_FORMAT = "yuv420p"
COLOR_TAGS = {"colorspace": "bt709", "color_primaries": "bt709", "color_trc": "bt709", "color_range": "tv"}

_KR, _KB = 0.2126, 0.0722
_KG = 1.0 - _KR - _KB
# Rows: Y, Cb, Cr from full-range RGB 0..255 to limited-range code values (without offsets).
_RGB_TO_YUV = (
    tuple(k * 219.0 / 255.0 for k in (_KR, _KG, _KB)),
    tuple(k * 224.0 / 255.0 for k in (-_KR / (2 - 2 * _KB), -_KG / (2 - 2 * _KB), 0.5)),
    tuple(k * 224.0 / 255.0 for k in (0.5, -_KG / (2 - 2 * _KR), -_KB / (2 - 2 * _KR))),
)
_MATRICES: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _matrices(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cached = _MATRICES.get(device)
    if cached is None:
        full = torch.tensor(_RGB_TO_YUV, dtype=torch.float32, device=device)
        # Chroma is computed from the 2x2 RGB sum: fold the box-filter 1/4 into the matrix.
        cached = _MATRICES[device] = (full[0].contiguous(), (full[1:] * 0.25).T.contiguous())
    return cached


def _as_tensor(value: Any) -> torch.Tensor:
    if not isinstance(value, np.ndarray):
        return value
    value = np.ascontiguousarray(value)
    return torch.from_numpy(value if value.flags.writeable else value.copy())  # torch rejects read-only views


def rgb_to_yuv420(rgb: Any) -> torch.Tensor:
    """RGB ``[H,W,3]`` -> uint8 yuv420p ``[H*3/2, W]`` (Y, U, V planes) on the same device.

    Input is uint8, or float32 holding integer codes 0..255 (a quantized decoder frame,
    which skips one uint8 round trip and gives the identical result).
    """
    rgb = _as_tensor(rgb)
    if (not isinstance(rgb, torch.Tensor) or rgb.dtype not in (torch.uint8, torch.float32)
            or rgb.ndim != 3 or rgb.shape[-1] != 3):
        raise MMH3ResourceError("BT.709 conversion requires uint8 RGB [H,W,3]")
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    if height % 2 or width % 2 or not height:
        raise MMH3ResourceError(f"yuv420p output requires even dimensions; got {width}x{height}")
    luma_row, chroma_matrix = _matrices(rgb.device)
    exact = rgb.device.type != "cpu"
    data = rgb.to(torch.float32)
    out = torch.empty(height * width * 3 // 2, dtype=torch.uint8, device=rgb.device)
    # Codes 0..255 map into Y 16..235 and C 16..240, so no clamp is needed before the cast.
    luma = _project(data, luma_row, exact).add_(16.0).round_()
    out[: height * width].view(height, width).copy_(luma)
    del luma
    rows = data.view(height // 2, 2, width, 3)
    rows = (rows[:, 0] + rows[:, 1]).view(height // 2, width // 2, 2, 3)
    block_sum = rows[:, :, 0] + rows[:, :, 1]  # pairwise adds: a strided 2x2 .sum() is ~8x slower on CPU
    del data, rows
    chroma = _project(block_sum, chroma_matrix, exact).add_(128.0).round_()
    out[height * width:].view(2, height // 2, width // 2).copy_(chroma.permute(2, 0, 1))
    return out.view(height * 3 // 2, width)


def _project(data: torch.Tensor, matrix: torch.Tensor, exact: bool) -> torch.Tensor:
    """``data[..., 3] @ matrix``. Off the CPU it is three FP32 multiply-adds: cuBLAS runs a
    float32 matmul in TF32 whenever any loaded node enables it globally, and TF32
    coefficients would move codes by one."""
    if not exact:
        return torch.matmul(data, matrix)
    result = data[..., 0:1] * matrix[0]
    result.add_(data[..., 1:2] * matrix[1]).add_(data[..., 2:3] * matrix[2])
    return result.squeeze(-1) if matrix.ndim == 1 else result


def yuv420_to_rgb(yuv: Any) -> np.ndarray:
    """Inverse BT.709 limited conversion with nearest chroma; for previews and checks."""
    yuv = _as_tensor(yuv)
    height, width = int(yuv.shape[0]) * 2 // 3, int(yuv.shape[1])
    flat = yuv.reshape(-1).to(device="cpu", dtype=torch.float32)
    luma = flat[: height * width].view(height, width).sub(16.0).mul_(255.0 / 219.0)
    chroma = flat[height * width:].view(2, height // 2, width // 2).sub(128.0).mul_(255.0 / 224.0)
    chroma = chroma.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    cb, cr = chroma[0], chroma[1]
    red = luma + (2 - 2 * _KR) * cr
    blue = luma + (2 - 2 * _KB) * cb
    green = (luma - _KR * red - _KB * blue) / _KG
    return torch.stack((red, green, blue), dim=-1).round_().clamp_(0, 255).to(torch.uint8).numpy()


def configure_video_stream(stream: Any, width: int, height: int) -> None:
    """Declare yuv420p BT.709 limited range on an output stream (H.264 VUI and MP4 colr)."""
    if int(width) % 2 or int(height) % 2:
        raise MMH3ResourceError(f"yuv420p output requires even dimensions; got {width}x{height}")
    stream.width, stream.height = int(width), int(height)
    stream.pix_fmt = PIXEL_FORMAT
    context = stream.codec_context
    context.colorspace = context.color_primaries = context.color_trc = BT709
    context.color_range = TV_RANGE


def _tag(frame: Any) -> Any:
    frame.colorspace = frame.color_primaries = frame.color_trc = BT709
    frame.color_range = TV_RANGE
    return frame


def yuv420_frame(yuv: Any, av_module: Any = None) -> Any:
    if av_module is None:
        import av as av_module  # type: ignore
    array = yuv.numpy() if isinstance(yuv, torch.Tensor) else np.asarray(yuv)
    return _tag(av_module.VideoFrame.from_ndarray(array, format=PIXEL_FORMAT))


def is_bt709_yuv420(frame: Any) -> bool:
    """A decoded frame that can reach a BT.709 yuv420p encoder without RGB."""
    try:
        return (frame.format.name == PIXEL_FORMAT and int(frame.colorspace) == BT709
                and int(frame.color_range) in (0, TV_RANGE))
    except AttributeError:
        return False


def frame_to_rgb(frame: Any) -> np.ndarray:
    """RGB24 view of an RGB ndarray or a decoded av.VideoFrame (its own matrix tag is honored)."""
    return frame if isinstance(frame, np.ndarray) else frame.to_ndarray(format="rgb24")


def encoder_frame(image: Any, width: int, height: int, av_module: Any = None) -> Any:
    """Tagged BT.709 yuv420p frame for RGB ``[H,W,3]`` uint8 or a pass-through av.VideoFrame."""
    if isinstance(image, (np.ndarray, torch.Tensor)):
        if tuple(image.shape) != (height, width, 3):
            raise MMH3ResourceError(f"Encoder frame {tuple(image.shape)} does not match {width}x{height}")
        return yuv420_frame(rgb_to_yuv420(image), av_module)
    if is_bt709_yuv420(image) and (image.width, image.height) == (width, height):
        image.pict_type = 0  # never inherit the source GOP's forced I/P/B types
        return _tag(image)
    return encoder_frame(frame_to_rgb(image), width, height, av_module)
