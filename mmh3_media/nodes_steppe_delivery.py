from fractions import Fraction

from .errors import MMH3ResourceError
from .node_support import CATEGORY, MMH3, InputImpl, Types, io
from .steppe_delivery import deliver_steppe
from .video_output import DecodedVideo, decode_report


class MMH3SteppeDelivery(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3SteppeDelivery", category=CATEGORY, is_dev_only=True,
            inputs=[MMH3.Input("packet"), io.Latent.Input("latent"), io.Vae.Input("video_vae"),
                    io.Boolean.Input("temporal", default=False), io.Boolean.Input("preserve_audio", default=True),
                    io.Vae.Input("audio_vae", optional=True)],
            outputs=[MMH3.Output("packet"), io.Video.Output("video")])

    @classmethod
    def execute(cls, packet, latent, video_vae, temporal, preserve_audio, audio_vae=None):
        def decode_audio(samples):
            if audio_vae is None:
                raise MMH3ResourceError("Decoding Steppe's source audio latent requires an audio VAE")
            from comfy_extras.nodes_audio import vae_decode_audio
            return vae_decode_audio(audio_vae, samples)

        def make_video(images, audio, fps):
            video = InputImpl.VideoFromComponents(Types.VideoComponents(
                images=images, audio=audio, frame_rate=Fraction(fps)))
            return DecodedVideo(video, decode_report(video_vae, "vae"))

        return io.NodeOutput(*deliver_steppe(packet, latent, temporal=temporal, preserve_audio=preserve_audio,
            decode_video=video_vae.decode, decode_audio=decode_audio, make_video=make_video))
