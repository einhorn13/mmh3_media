"""BT.709 limited-range YUV shared by every MMH3 encoder: 8-bit 4:2:0 and the 10-bit 4:2:2 master.

RGB is converted on the tensor's own device (CUDA for decoders, CPU for stitch/import),
so encoders receive yuv420p / yuv422p10le and swscale never guesses a BT.601 matrix.
Streams and frames carry explicit bt709/tv tags, so players do not guess either. Both
depths use one matrix: a 10-bit code is four times the unrounded 8-bit code.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .errors import MMH3ResourceError

BT709 = 1  # AVCOL_SPC_BT709 == AVCOL_PRI_BT709 == AVCOL_TRC_BT709
TV_RANGE = 1  # AVCOL_RANGE_MPEG
PIXEL_FORMAT = "yuv420p"
PIXEL_FORMAT_10 = "yuv422p10le"
COLOR_TAGS = {"colorspace": "bt709", "color_primaries": "bt709", "color_trc": "bt709", "color_range": "tv"}

_KR, _KB = 0.2126, 0.0722
_KG = 1.0 - _KR - _KB
# Rows: Y, Cb, Cr from full-range RGB 0..255 to limited-range code values (without offsets).
_RGB_TO_YUV = (
    tuple(k * 219.0 / 255.0 for k in (_KR, _KG, _KB)),
    tuple(k * 224.0 / 255.0 for k in (-_KR / (2 - 2 * _KB), -_KG / (2 - 2 * _KB), 0.5)),
    tuple(k * 224.0 / 255.0 for k in (0.5, -_KG / (2 - 2 * _KR), -_KB / (2 - 2 * _KR))),
)
_MATRICES: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _matrices(device: torch.device, bits: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    cached = _MATRICES.get((device, bits))
    if cached is None:
        full = torch.tensor(_RGB_TO_YUV, dtype=torch.float32, device=device)
        # Chroma is computed from a 4-weight RGB sum, the 2x2 box (8-bit 4:2:0) or the co-sited
        # [1,2,1] row tap (10-bit 4:2:2): fold the 1/4 and the 10-bit x4 scale into the matrix.
        scale, average = (1.0, 0.25) if bits == 8 else (4.0, 0.25)
        cached = _MATRICES[(device, bits)] = ((full[0] * scale).contiguous(), (full[1:] * scale * average).T.contiguous())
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


def rgb_to_yuv422p10(rgb: Any) -> torch.Tensor:
    """RGB ``[H,W,3]`` on the 0..255 scale -> int16 yuv422p10le codes ``[H*2, W]`` (Y, U, V planes).

    Input is uint8 or float32 *without* 8-bit rounding (a decoder frame times 255), so
    gradients keep 10-bit steps. Values are clamped to 0..255 first; codes are BT.709
    limited range (Y 64..940, C 64..960) on the same device. Chroma is co-sited with the even
    luma column ([1,2,1]/4 filter), the BT.709 4:2:2 siting editors assume for ProRes. int16
    holds the codes (torch has no general uint16); view the host array as uint16 for PyAV.
    """
    rgb = _as_tensor(rgb)
    if (not isinstance(rgb, torch.Tensor) or rgb.dtype not in (torch.uint8, torch.float32)
            or rgb.ndim != 3 or rgb.shape[-1] != 3):
        raise MMH3ResourceError("BT.709 conversion requires RGB [H,W,3] (uint8 or float32 0..255)")
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    if width % 2 or not height:
        raise MMH3ResourceError(f"ProRes 4:2:2 needs an even width; got {width}x{height}. Resize or crop to an even width")
    luma_row, chroma_matrix = _matrices(rgb.device, 10)
    exact = rgb.device.type != "cpu"
    data = rgb.to(torch.float32).clamp(0.0, 255.0)
    out = torch.empty(height * width * 2, dtype=torch.int16, device=rgb.device)
    out[: height * width].view(height, width).copy_(_project(data, luma_row, exact).add_(64.0).round_())
    pairs = data.view(height, width // 2, 2, 3)
    even, odd = pairs[:, :, 0], pairs[:, :, 1]
    # p[2k-1] + 2 p[2k] + p[2k+1]; the left edge repeats column 0.
    taps = torch.cat((even[:, :1], odd[:, :-1]), dim=1).add_(odd).add_(even, alpha=2.0)
    del data, pairs, even, odd
    chroma = _project(taps, chroma_matrix, exact).add_(512.0).round_()
    out[height * width:].view(2, height, width // 2).copy_(chroma.permute(2, 0, 1))
    return out.view(height * 2, width)


def yuv420_to_yuv422p10(yuv: Any) -> torch.Tensor:
    """8-bit yuv420p ``[H*3/2,W]`` -> yuv422p10le codes ``[H*2,W]`` without RGB: codes x4,
    each chroma row repeated. Exact, so an 8-bit BT.709 source keeps every code in the master."""
    yuv = _as_tensor(yuv)
    height, width = int(yuv.shape[0]) * 2 // 3, int(yuv.shape[1])
    flat = yuv.reshape(-1).to(torch.int16)
    out = torch.empty(height * width * 2, dtype=torch.int16, device=yuv.device)
    out[: height * width] = flat[: height * width] * 4
    chroma = flat[height * width:].view(2, height // 2, width // 2).repeat_interleave(2, dim=1)
    out[height * width:] = chroma.reshape(-1) * 4
    return out.view(height * 2, width)


def yuv422p10_to_rgb(yuv: Any) -> np.ndarray:
    """RGB24 preview of yuv422p10le codes (8-bit, nearest chroma)."""
    yuv = _as_tensor(yuv)
    height, width = int(yuv.shape[0]) // 2, int(yuv.shape[1])
    flat = yuv.reshape(-1).to(device="cpu", dtype=torch.float32).div(4.0).round_()
    chroma = flat[height * width:].view(2, height, width // 2)[:, ::2].reshape(-1)
    return yuv420_to_rgb(torch.cat((flat[: height * width], chroma)).view(height * 3 // 2, width))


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


def configure_video_stream(stream: Any, width: int, height: int, pix_fmt: str = PIXEL_FORMAT) -> None:
    """Declare yuv420p (or yuv422p10le) BT.709 limited range on an output stream (VUI and MOV/MP4 colr)."""
    if pix_fmt != PIXEL_FORMAT and int(width) % 2:
        raise MMH3ResourceError(f"ProRes 4:2:2 needs an even width; got {width}x{height}. Resize or crop to an even width")
    if pix_fmt == PIXEL_FORMAT and (int(width) % 2 or int(height) % 2):
        raise MMH3ResourceError(f"yuv420p output requires even dimensions; got {width}x{height}")
    stream.width, stream.height = int(width), int(height)
    stream.pix_fmt = pix_fmt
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


def yuv422p10_frame(yuv: Any, av_module: Any = None) -> Any:
    """Tagged av.VideoFrame from ``rgb_to_yuv422p10`` codes (planes copied row by row into
    FFmpeg's padded lines; PyAV's own from_ndarray decimates chroma instead of averaging)."""
    if av_module is None:
        import av as av_module  # type: ignore
    array = yuv.numpy() if isinstance(yuv, torch.Tensor) else np.asarray(yuv)
    array = array.view(np.uint16) if array.dtype == np.int16 else array.astype(np.uint16, copy=False)
    height, width = array.shape[0] // 2, array.shape[1]
    frame = av_module.VideoFrame(width, height, PIXEL_FORMAT_10)
    flat = array.reshape(-1)
    planes = (flat[: height * width].reshape(height, width),
              flat[height * width: height * width * 3 // 2].reshape(height, width // 2),
              flat[height * width * 3 // 2:].reshape(height, width // 2))
    for plane, data in zip(frame.planes, planes):
        line = plane.line_size // 2
        if line != data.shape[1]:
            data = np.pad(data, ((0, 0), (0, line - data.shape[1])))
        plane.update(np.ascontiguousarray(data))
    return _tag(frame)


def is_bt709_yuv420(frame: Any, pix_fmt: str = PIXEL_FORMAT) -> bool:
    """A decoded frame that can reach a BT.709 ``pix_fmt`` encoder without RGB."""
    try:
        return (frame.format.name == pix_fmt and int(frame.colorspace) == BT709
                and int(frame.color_range) in (0, TV_RANGE))
    except AttributeError:
        return False


def frame_to_rgb(frame: Any) -> np.ndarray:
    """RGB24 view of an RGB ndarray or a decoded av.VideoFrame (its own matrix tag is honored)."""
    return frame if isinstance(frame, np.ndarray) else frame.to_ndarray(format="rgb24")


def encoder_frame_10(image: Any, width: int, height: int, av_module: Any = None) -> Any:
    """Tagged BT.709 yuv422p10le frame for the master.

    Float RGB ``[H,W,3]`` in 0..1 (an IMAGE frame) keeps its precision; uint8 RGB is
    8-bit codes; a BT.709 yuv420p av.VideoFrame is widened code for code; any other
    av.VideoFrame goes through RGB (48-bit when the source has more than 8 bits).
    """
    if isinstance(image, (np.ndarray, torch.Tensor)):
        if tuple(image.shape) != (height, width, 3):
            raise MMH3ResourceError(f"Encoder frame {tuple(image.shape)} does not match {width}x{height}")
        data = _as_tensor(image)
        if data.dtype != torch.uint8:
            data = data.to(torch.float32).mul(255.0)
        return yuv422p10_frame(rgb_to_yuv422p10(data), av_module)
    if (image.width, image.height) != (width, height):
        raise MMH3ResourceError(f"Encoder frame {image.width}x{image.height} does not match {width}x{height}")
    if is_bt709_yuv420(image):
        return yuv422p10_frame(yuv420_to_yuv422p10(image.to_ndarray()), av_module)
    if is_bt709_yuv420(image, PIXEL_FORMAT_10):
        image.pict_type = 0
        return _tag(image)
    if image.format.components[0].bits > 8:
        rgb = image.to_ndarray(format="rgb48le").astype(np.float32) / 65535.0
        return encoder_frame_10(rgb, width, height, av_module)
    return encoder_frame_10(frame_to_rgb(image), width, height, av_module)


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
