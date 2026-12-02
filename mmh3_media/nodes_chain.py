from __future__ import annotations

from .stitch import resolve_stitch_transition
from .latent_stitch import inspect_h3_latent_stitch_packets, stitch_h3_continuation_latents

import json
from .node_support import CATEGORY, MMH3, _packet, io
from .errors import MMH3ResourceError
from .process_result import pack_h3_result, unpack_primary
from .stitch import inspect_stitch_packets
from .streaming_stitch import build_streaming_stitch, materialize_streaming_segment
from .nodes_delivery import LOUDNESS_OPTIONS, LOUDNESS_TOOLTIP


class MMH3VideoStitch(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3VideoStitch",
            display_name="MMH3 Video Stitch",
            category=CATEGORY + "/Assemble",
            description=(
                "Streaming decoded RGB/PCM stitch. Auto Seamless analyzes scene continuity and motion inside "
                "the fixed overlap, choosing either a crossfade or a motion-safe ownership cut. Seam-local "
                "exposure/white-balance/contrast correction is suppressed for detected scene changes and decays "
                "back to the source look. Context that a continuation or bridge copied from the adjacent "
                "segment is counted once."
            ),
            inputs=[
                io.Autogrow.Input("segments",
                    template=io.Autogrow.TemplateNames(MMH3.Input("segment"),
                        names=[f"segment_{index}" for index in range(1, 67)], min=2),
                    display_name="Segments"),
                io.Combo.Input("transition", options=["Auto Seamless", "Cut", "Crossfade"], default="Auto Seamless"),
                io.Int.Input("transition_frames", default=0, min=0, max=240, advanced=True,
                             tooltip="0 = automatic (about 0.25 s, shortened for small clips). Positive = manual frames."),
                io.Combo.Input("color_match", options=["Auto", "Off", "Always"], default="Auto", advanced=True,
                               tooltip="Auto corrects exposure/white-balance/contrast only for continuity seams; detected scene changes are left untouched. Always overrides that safeguard."),
                io.Float.Input("color_match_strength", default=0.85, min=0.0, max=1.0, step=0.05, advanced=True),
                io.Int.Input("color_match_decay_frames", default=24, min=0, max=240, advanced=True,
                             tooltip="Fade color/exposure correction back to the source look over this many frames."),
                io.Combo.Input("loudness", options=LOUDNESS_OPTIONS, default="off", advanced=True, optional=True,
                               tooltip=LOUDNESS_TOOLTIP),
            ],
            outputs=[
                MMH3.Output("packet"),
                io.Video.Output("video"),
                io.Audio.Output("audio"),
                io.String.Output("summary"),
                io.String.Output("assembly_report_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        segments,
        transition: str,
        transition_frames: int,
        color_match: str,
        color_match_strength: float,
        color_match_decay_frames: int,
        loudness: str = "off",
    ) -> io.NodeOutput:
        packets = []
        for key in sorted(segments or {}, key=lambda name: int(name.rsplit("_", 1)[-1])):
            if segments[key] is not None:
                packets.append(_packet(segments[key]))
        compatibility = inspect_stitch_packets(packets)
        if not compatibility.ready:
            raise MMH3ResourceError("F05 video stitch compatibility blocked: " + "; ".join(compatibility.reasons))
        timeline_windows = None
        if any(getattr(p, "manifest", {}).get("extensions", {}).get("minimax_h3", {}).get("audio_timeline") for p in packets):
            from .audio_timeline import timeline_stitch_windows
            timeline_windows = timeline_stitch_windows(packets, tail_cuts=True)
        if timeline_windows and transition == "Crossfade":
            raise MMH3ResourceError("Protected audio timelines use their recorded context seam; select Cut or Auto Seamless to keep lip-sync timing")
        video_mode, audio_mode, overlap_frames = ("cut", "cut", 0) if timeline_windows else resolve_stitch_transition(
            transition, transition_frames, [int(fact["frame_count"]) for fact in compatibility.facts])
        facts = list(compatibility.facts)
        if timeline_windows and any(int(fact["frame_count"]) != window["end_frame"] - window["raw_start_frame"]
                                    for fact, window in zip(facts, timeline_windows)):
            raise MMH3ResourceError("Audio timeline video length changed after generation")
        dimensions = facts[0].get("dimensions")
        if not isinstance(dimensions, list) or len(dimensions) != 2:
            raise MMH3ResourceError("F05 streaming assembly requires manifest dimensions")
        streams = [materialize_streaming_segment(packet, fact) for packet, fact in zip(packets, facts)]
        from dataclasses import replace
        frame_counts = [stream.frame_count for stream in streams]
        context_windows = None
        if timeline_windows:
            # A segment continued from an earlier point (Continue from) also drops its parent's cut tail.
            streams = [replace(stream, frame_count=stream.frame_count - window["trim_frames"] - window.get("cut_frames", 0),
                               start_frame=window["trim_frames"],
                               waveform=stream.waveform[..., window["trim_samples"]:window.get("end_samples")])
                       for stream, window in zip(streams, timeline_windows)]
        else:
            from .context_ownership import context_stitch_windows
            context_windows = context_stitch_windows(packets, [stream.frame_count for stream in streams], overlap_frames)
            # The removed context is the incoming side's own pre-roll for the cut-seam audio fade.
            streams = [replace(stream, frame_count=window["end_frame"] - window["start_frame"], start_frame=window["start_frame"],
                               waveform=stream.waveform[..., window["sample_start"]:window["sample_end"]],
                               preroll=stream.waveform[..., :window["sample_start"]] if window["sample_start"] else None)
                       for stream, window in zip(streams, context_windows)]
        color_mode = {"Auto": "auto", "Off": "off", "Always": "always"}[color_match]
        result = build_streaming_stitch(
            streams, dimensions=(int(dimensions[0]), int(dimensions[1])),
            video_mode=video_mode, audio_mode=audio_mode, overlap_frames=int(overlap_frames),
            seam_strategy="auto_seamless" if transition == "Auto Seamless" and not timeline_windows else "manual",
            color_match_mode=color_mode, color_match_strength=float(color_match_strength),
            color_match_decay_frames=int(color_match_decay_frames))
        video = result.video
        from .nodes_delivery import node_progress
        video.on_frame = node_progress()
        report = result.plan.to_dict()
        delivered_audio = result.audio
        if loudness != "off":
            # Delivery only: the video file and the audio output get the gain, the packed PCM stays as assembled.
            from .nodes_delivery import delivery_audio
            delivered_audio, report["loudness"] = delivery_audio(result.audio, loudness)
            video.audio = delivered_audio
            video.mmh3_delivery_loudness = report["loudness"]  # Save Video must not apply it again
        report["audio_mix"] = {"mode": audio_mode, "seam_smoothing": result.seam_smoothing}
        report["compatibility"] = compatibility.to_dict()
        report["assembly_mode"] = "streaming_decoded"
        if timeline_windows:
            report["audio_timeline_windows"] = timeline_windows
            report["requested_transition"] = transition
            report["timeline_policy"] = "remove_context_once_keep_absolute_pcm_clock"
        if context_windows and any(window["kind"] for window in context_windows):
            report["context_windows"] = context_windows
        played = context_windows or [{"start_frame": w["trim_frames"], "end_frame": w["end_frame"] - w["raw_start_frame"]
                                      - w.get("cut_frames", 0)} for w in timeline_windows]
        from .subtitles import packet_prompt, stitch_subtitles
        # Save Video writes the .srt/.vtt from this record: cues already sit on the assembled clock.
        report["subtitles"] = stitch_subtitles([packet_prompt(p) for p in packets], frame_counts, played,
                                               overlap_frames=int(overlap_frames))
        report["transition_length_mode"] = "none" if transition == "Cut" else ("auto" if transition_frames == 0 else "manual")
        report["rgb_buffer_bound_frames"] = 0 if video_mode == "cut" else 2 * int(overlap_frames)
        report["auto_seamless_note"] = (
            "Auto Seamless is evaluated during streaming decode inside the fixed overlap. It preserves total "
            "timeline length, chooses crossfade or ownership_cut from scene/motion evidence, and records per-seam "
            "decisions in StreamingStitchedVideo save stats."
        )
        if timeline_windows:
            report["transition_length_mode"] = "recorded_context"
            report["auto_seamless_note"] = "Recorded continuation context is removed once; PCM and visible frame ownership retain their absolute clock."
        report["color_match_note"] = (
            "Seam-local exposure/white-balance/contrast correction is evaluated during streaming decode. Auto "
            "mode suppresses correction for detected scene changes; actual decisions are stored in save stats."
        )
        from .process_result import prepare_assembly_packet
        base, report["source_controls"] = prepare_assembly_packet(packets)
        packed = pack_h3_result(
            base, video=video, audio=result.audio, operation="video_stitch",
            mode=f"{video_mode}+{audio_mode}", status=result.plan.summary(), process_info=report)
        out = packed.packet.set_extension_value("mmh3_media", "assembly", report)
        return io.NodeOutput(out, video, delivered_audio, result.plan.summary(),
                             json.dumps(report, ensure_ascii=False, indent=2))


class MMH3H3LatentStitch(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3H3LatentStitch",
            display_name="MMH3 H3 Latent Stitch",
            category=CATEGORY + "/Assemble",
            description=(
                "Assemble provenance-linked H3 continuation segments in joint AV latent space. "
                "Trims duplicated continuation prefixes, preserves H3 video phase, and resolves audio ticks "
                "against absolute 40 Hz boundaries. Independent latents and latent blending are rejected."
            ),
            inputs=[
                io.Autogrow.Input("segments",
                    template=io.Autogrow.TemplateNames(MMH3.Input("segment"),
                        names=[f"segment_{index}" for index in range(1, 67)], min=2),
                    display_name="Continuation Segments"),
            ],
            outputs=[
                MMH3.Output("packet"),
                io.Latent.Output("latent"),
                io.String.Output("summary"),
                io.String.Output("assembly_report_json"),
            ],
        )

    @classmethod
    def execute(cls, segments) -> io.NodeOutput:
        packets = []
        for key in sorted(segments or {}, key=lambda name: int(name.rsplit("_", 1)[-1])):
            if segments[key] is not None:
                packets.append(_packet(segments[key]))
        compatibility = inspect_h3_latent_stitch_packets(packets)
        if not compatibility.ready:
            raise MMH3ResourceError("F05 H3 latent stitch compatibility blocked: " + "; ".join(compatibility.reasons))
        result = stitch_h3_continuation_latents(packets)
        report = result.plan.to_dict()
        report["compatibility"] = compatibility.to_dict()
        report["decode_required"] = True
        report["decode_hint"] = "Connect latent to stock VAEDecode + VAEDecodeAudio, then CreateVideo."
        from .subtitles import packet_prompt, stitch_subtitles
        facts = compatibility.facts
        report["subtitles"] = stitch_subtitles(
            [packet_prompt(p) for p in packets], [int(f["frames"]) for f in facts],
            [{"start_frame": int(f["video_handover_frames"]) if i else 0, "end_frame": int(f.get("kept_frames") or f["frames"])}
             for i, f in enumerate(facts)])
        from .process_result import prepare_assembly_packet
        base, report["source_controls"] = prepare_assembly_packet(packets)
        packed = pack_h3_result(
            base, latent=result.latent, operation="latent_stitch", mode="h3_continuation",
            status=result.plan.summary(), process_info=report, latent_origin="derived")
        out = packed.packet.set_extension_value("mmh3_media", "assembly", report)
        return io.NodeOutput(out, result.latent, result.plan.summary(),
                             json.dumps(report, ensure_ascii=False, indent=2))


class MMH3Unpack(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3Unpack", is_deprecated=True,
            display_name="MMH3 Unpack",
            category=CATEGORY + "/Advanced",
            description="Explicit interoperability escape hatch. Materializes primary singleton resources; use typed Get nodes when only one heavy resource is needed.",
            inputs=[MMH3.Input("packet")],
            outputs=[
                io.Latent.Output("latent"),
                io.Video.Output("video"),
                io.Audio.Output("audio"),
                io.Image.Output("first_frame"),
                io.Image.Output("last_frame"),
                io.Boolean.Output("has_latent"),
                io.Boolean.Output("has_video"),
                io.Boolean.Output("has_audio"),
                io.Boolean.Output("has_first_frame"),
                io.Boolean.Output("has_last_frame"),
                io.String.Output("prompt"),
                io.Int.Output("seed"),
                io.Int.Output("width"),
                io.Int.Output("height"),
                io.Int.Output("frames"),
                io.Float.Output("fps"),
                io.String.Output("info_json"),
            ],
        )

    @classmethod
    def execute(cls, packet) -> io.NodeOutput:
        view = unpack_primary(_packet(packet))
        generation = view.generation

        def integer(name: str) -> int:
            try:
                return int(generation.get(name) or 0)
            except (TypeError, ValueError):
                return 0

        try:
            fps = float(generation.get("fps") or 0.0)
        except (TypeError, ValueError):
            fps = 0.0
        has = {role: role in view.resource_ids for role in ("latent", "video", "audio", "first_frame", "last_frame")}
        return io.NodeOutput(
            view.latent,
            view.video,
            view.audio,
            view.first_frame,
            view.last_frame,
            has["latent"],
            has["video"],
            has["audio"],
            has["first_frame"],
            has["last_frame"],
            str(generation.get("prompt") or ""),
            integer("seed"),
            integer("width"),
            integer("height"),
            integer("frames"),
            fps,
            json.dumps(view.to_dict(), ensure_ascii=False, indent=2),
        )
