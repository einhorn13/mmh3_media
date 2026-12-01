"""Bind ComfyUI's H3 Fun patch to the current native context window."""
from .errors import MMH3ResourceError
from .processing_plan import h3_window_frame_bounds


class WindowAwareFunControl:
    """Mixin for the upstream MiniMaxH3FunControlPatch implementation."""

    def __init__(self, *args):
        super().__init__(*args)
        self._window = None
        self._window_hints = {}

    def diffusion_model_wrapper(self, executor, x, timestep, context, transformer_options=None, **kwargs):
        options = {} if transformer_options is None else transformer_options
        self._window = options.get("context_window")
        try:
            return super().diffusion_model_wrapper(executor, x, timestep, context, options, **kwargs)
        finally:
            if self._window is not None:
                # The upstream whole-clip cache uses only shape as its identity.
                self.control_latent = None
                self.control_latent_shape = None
            self._window = None

    def prepare_control_latent(self, target_shape):
        window = self._window
        if window is None:
            return super().prepare_control_latent(target_shape)

        shape = tuple(target_shape)
        indices = window.index_list
        count = len(indices)
        stream = self.source_video if self.source_video is not None else self.control_video
        frames = len(stream)
        total = 2 + (frames - 5) // 17 * 5
        if (frames < 5 or (frames - 5) % 17 or window.total_frames != total
                or not indices or indices[0] < 0 or indices[-1] >= total
                or list(indices) != list(range(indices[0], indices[0] + count))
                or shape[2] != count):
            raise MMH3ResourceError(
                "H3 Fun window control requires contiguous native H3 windows on the aligned "
                "control timeline, without extra guide or anchor tokens"
            )

        key = (indices[0], shape)
        if key in self._window_hints:
            self.control_latent = self._window_hints[key]
            self.control_latent_shape = shape
            return

        first, end = h3_window_frame_bounds(indices[0], count)
        full = self.control_video, self.mask, self.source_video
        try:
            self.control_video, self.mask, self.source_video = (
                value[first:end] if value is not None and len(value) > 1 else value for value in full
            )
            self.control_latent = None
            super().prepare_control_latent(shape)
            self._window_hints[key] = self.control_latent.detach().cpu()
        finally:
            self.control_video, self.mask, self.source_video = full

    def cleanup(self):
        self._window_hints.clear()
        self._window = None
        super().cleanup()
