from __future__ import annotations

import json

from .audio_cues import analyze_audio_cues
from .automation import (
    H3_AUDIO_BOUNDARY_MODES,
    H3_AUDIO_TIMELINE_PLANNERS,
    LONG_VIDEO_BOUNDARY_MODES,
    plan_h3_audio_interactive_sequence,
    plan_h3_audio_timeline_chunks,
    plan_long_video_chunks,
    resolve_chunk_execution,
)
from .resource_model import resource_facts
from .automation_adapters import build_audio_timeline_chunk_expansion, build_video_chunk_expansion, trim_audio_samples, trim_audio_samples_padded
from .automation_estimate import build_prequeue_estimate
from .automation_lipsync import (
    MODES as AUDIO_SYNC_MODES,
    AUDIO_OUTPUT_MODES,
    build_h3_audio_sync_chunk_proof,
    build_long_video_audio_sync_settings,
    drive_audio_resource_id,
    drive_silence_warnings,
    validate_lipsync_chunk_proof,
    validate_audio_sync_source,
)
from .node_support import _json_object, CATEGORY, MMH3, _packet, io
from .errors import MMH3ResourceError
from .inspection import inspect_packet
from .archive import get_resource_payload


def _primary_audio_cues(value, fps: float) -> list[dict]:
    """Pause/beat cut cues from the packet's primary audio, in frames at ``fps``."""
    audio = value.get_primary("audio")
    if audio is None:
        raise MMH3ResourceError("audio_aware boundaries require an explicit primary audio resource")
    pcm = get_resource_payload(value, audio)
    if not isinstance(pcm, dict) or "waveform" not in pcm or "sample_rate" not in pcm:
        raise MMH3ResourceError("audio_aware boundaries could not read the primary audio PCM")
    return list(analyze_audio_cues(pcm["waveform"], int(pcm["sample_rate"]), fps=fps).cues)


class MMH3LongVideoChunkPlan(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3LongVideoChunkPlan",
            display_name="MMH3 Long Video Chunk Plan",
            category=CATEGORY + "/Continue",
            description=(
                "Plan bounded-memory long-video jobs with exact frame/audio ownership. boundary_mode moves each cut "
                "within scene_search_seconds onto a listed scene cut (scene_aware) or onto a speech pause or beat "
                "of the primary audio (audio_aware)."
            ),
            inputs=[
                MMH3.Input("packet"),
                io.Float.Input("chunk_duration_seconds", default=10.0, min=1.0, max=600.0, step=0.5),
                io.Float.Input("overlap_seconds", default=1.0, min=0.0, max=60.0, step=0.25),
                io.Combo.Input("boundary_mode", options=list(LONG_VIDEO_BOUNDARY_MODES), default="fixed"),
                io.String.Input("scene_cuts_json", default="[]", multiline=True, advanced=True),
                io.Float.Input("scene_search_seconds", default=1.5, min=0.0, max=30.0, step=0.25, advanced=True),
                io.Float.Input("min_tail_seconds", default=2.0, min=0.1, max=60.0, step=0.1, advanced=True),
                io.Combo.Input("min_tail_policy", options=["merge_previous", "keep", "drop"], default="merge_previous"),
                io.Int.Input("audio_sample_rate", default=32000, min=8000, max=192000, advanced=True),
            ],
            outputs=[MMH3.Output("packet"), io.String.Output("plan_json"), io.Int.Output("chunks"), io.String.Output("status"), io.String.Output("estimate_json")],
        )

    @classmethod
    def execute(
        cls,
        packet,
        chunk_duration_seconds: float,
        overlap_seconds: float,
        boundary_mode: str,
        scene_cuts_json: str,
        scene_search_seconds: float,
        min_tail_seconds: float,
        min_tail_policy: str,
        audio_sample_rate: int,
    ) -> io.NodeOutput:
        value = _packet(packet)
        info = inspect_packet(value)
        geometry = info.get("geometry", {})
        try:
            scene_cuts = json.loads(scene_cuts_json or "[]")
        except json.JSONDecodeError as exc:
            raise MMH3ResourceError(f"scene_cuts_json is invalid: {exc}") from exc
        if not isinstance(scene_cuts, list) or not all(isinstance(item, int) for item in scene_cuts):
            raise MMH3ResourceError("scene_cuts_json must be an array of frame indices")
        total_frames = geometry.get("frames")
        fps = geometry.get("fps")
        if total_frames in (None, 0) or fps in (None, 0):
            raise MMH3ResourceError("Long-video planning requires packet frame count and FPS metadata")
        plan = plan_long_video_chunks(
            source_id=str(info.get("id") or "unknown"),
            total_frames=int(total_frames),
            fps=float(fps),
            chunk_duration_seconds=chunk_duration_seconds,
            overlap_seconds=overlap_seconds,
            boundary_mode=boundary_mode,
            scene_cuts=scene_cuts,
            audio_cues=_primary_audio_cues(value, float(fps)) if boundary_mode == "audio_aware" else (),
            scene_search_seconds=scene_search_seconds,
            min_tail_seconds=min_tail_seconds,
            min_tail_policy=min_tail_policy,
            audio_sample_rate=audio_sample_rate,
        )
        plan_dict = plan.to_dict()
        estimate = build_prequeue_estimate(
            plan_dict,
            operation="long_video_chunking",
            effective_settings=plan.settings,
        )
        return io.NodeOutput(
            value,
            json.dumps(plan_dict, ensure_ascii=False, indent=2),
            len(plan.chunks),
            plan.summary(),
            json.dumps(estimate, ensure_ascii=False, indent=2),
        )


class MMH3InteractiveAudioTimelinePlan(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3InteractiveAudioTimelinePlan",
            display_name="MMH3 F18 Interactive Music Timeline",
            category=CATEGORY + "/Advanced",
            description=(
                "Start a human-in-the-loop F18 music-video timeline. The first delivered shot can use any "
                "duration; its larger H3 17n+5 generation window and exact master-audio slice are derived automatically."
            ),
            inputs=[
                MMH3.Input("packet"),
                io.Float.Input("first_shot_duration_seconds", default=5.0, min=0.1, max=15.0, step=0.1),
                io.Float.Input("context_seconds", default=0.5, min=0.0, max=4.0, step=0.1),
            ],
            outputs=[MMH3.Output("packet"), io.String.Output("plan_json"), io.String.Output("status"), io.String.Output("estimate_json")],
        )

    @classmethod
    def execute(cls, packet, first_shot_duration_seconds: float, context_seconds: float) -> io.NodeOutput:
        value = _packet(packet)
        info = inspect_packet(value)
        audio = value.get_primary("audio")
        if audio is None:
            raise MMH3ResourceError("Interactive F18 timeline requires an explicit primary master audio resource")
        facts = resource_facts(audio)
        sample_rate = int(facts.get("sample_rate") or 0)
        samples = int(facts.get("samples") or 0)
        if sample_rate != 32000 or samples < 1:
            raise MMH3ResourceError("Interactive F18 timeline requires exact 32000 Hz master-audio sample metadata")
        plan = plan_h3_audio_interactive_sequence(
            source_id=str(info.get("id") or "unknown"),
            total_audio_samples=samples,
            audio_sample_rate=sample_rate,
            first_shot_duration_seconds=float(first_shot_duration_seconds),
            context_seconds=float(context_seconds),
        )
        plan_dict = plan.to_dict()
        first = plan_dict["chunks"][0]
        estimate = build_prequeue_estimate(plan_dict, operation="long_video_lipsync", effective_settings=plan.settings)
        return io.NodeOutput(
            value,
            json.dumps(plan_dict, ensure_ascii=False, indent=2),
            (
                f"READY · F18 interactive · shot={first['actual_shot_duration_seconds']:.3f}s "
                f"H3={first['generation_frames']}f · cursor={first['audio_write_end']/sample_rate:.3f}s"
            ),
            json.dumps(estimate, ensure_ascii=False, indent=2),
        )


class MMH3LongVideoAudioSyncSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3LongVideoAudioSyncSettings",
            display_name="MMH3 Long Video H3 Audio Sync Settings",
            category=CATEGORY + "/Continue",
            description="Freeze native H3 audio-driven or lipsync behavior while keeping source audio immutable for final assembly.",
            inputs=[
                MMH3.Input("packet"),
                io.String.Input("chunk_plan_json", default="{}", multiline=True),
                io.Combo.Input("mode", options=list(AUDIO_SYNC_MODES), default="lipsync"),
                io.Combo.Input("source_mode", options=["auto", "video_reference", "image_reference"], default="auto", optional=True),
                io.Boolean.Input("require_candidate_review", default=True, optional=True,
                                 tooltip="Require review before committing a take. Explicitly switch off for automatic commits."),
                io.Combo.Input("audio_output_mode", options=list(AUDIO_OUTPUT_MODES), default="master_only", optional=True),
                io.Float.Input("master_gain_db", default=0.0, min=-120.0, max=24.0, step=0.5, advanced=True, optional=True),
                io.Float.Input("generated_gain_db", default=-18.0, min=-120.0, max=24.0, step=0.5, advanced=True, optional=True),
                io.Boolean.Input("peak_limit", default=True, advanced=True, optional=True),
                io.String.Input("tracks_json", default="[]", multiline=True),
                io.String.Input(
                    "drive_audio_resource_id", default="", advanced=True, optional=True,
                    tooltip="Optional separate vocal stem (same length and rate as the master) that drives lipsync; "
                            "empty = the master mix drives. Delivery always keeps the master.",
                ),
            ],
            outputs=[io.String.Output("settings_json"), io.Int.Output("tracks"), io.String.Output("status")],
        )

    @classmethod
    def execute(cls, packet, chunk_plan_json: str, mode: str, tracks_json: str, source_mode: str = "auto", require_candidate_review: bool = True, audio_output_mode: str = "master_only", master_gain_db: float = 0.0, generated_gain_db: float = -18.0, peak_limit: bool = True, drive_audio_resource_id: str = "") -> io.NodeOutput:
        value = _packet(packet)
        info = inspect_packet(value)
        chunk_plan = _json_object(chunk_plan_json, "chunk_plan_json")
        try:
            tracks = json.loads(tracks_json)
        except json.JSONDecodeError as exc:
            raise MMH3ResourceError(f"tracks_json is invalid: {exc}") from exc
        if not isinstance(tracks, list) or not all(isinstance(item, dict) for item in tracks):
            raise MMH3ResourceError("tracks_json must be an array of track objects")
        audio = value.get_primary("audio")
        if audio is None:
            raise MMH3ResourceError("H3 audio sync requires an explicit primary audio resource")
        audio_facts = resource_facts(audio)
        audio_rate = int(audio_facts.get("sample_rate") or 0)
        planned_rate = int(chunk_plan.get("audio_sample_rate") or 0)
        if audio_rate and planned_rate and audio_rate != planned_rate:
            raise MMH3ResourceError(f"H3 audio-sync rate mismatch: packet={audio_rate} Hz plan={planned_rate} Hz")
        drive_id = str(drive_audio_resource_id or "").strip()
        drive = value.get_by_id(drive_id) if drive_id else None
        if drive_id and (drive is None or drive.get("kind") != "audio"):
            raise MMH3ResourceError(f"Drive stem {drive_id!r} is not an audio resource in the packet")
        drive_facts = resource_facts(drive) if drive is not None else {}
        drive_content = (drive or {}).get("content") or {}
        settings = build_long_video_audio_sync_settings(
            source_id=str(info.get("id") or ""),
            source_archive=str(value.source_archive or ""),
            source_audio_resource_id=str(audio["id"]),
            source_audio_revision=str((audio.get("content") or {}).get("revision") or (audio.get("content") or {}).get("digest") or "unknown"),
            chunk_plan=chunk_plan,
            tracks=tracks,
            mode=mode,
            source_channels=int(audio_facts.get("channels") or audio_facts.get("channel_count") or 0),
            source_audio_samples=int(audio_facts.get("samples") or 0),
            source_mode=source_mode,
            require_candidate_review=bool(require_candidate_review),
            audio_output_mode=audio_output_mode,
            master_gain_db=float(master_gain_db),
            generated_gain_db=float(generated_gain_db),
            peak_limit=bool(peak_limit),
            drive_audio_resource_id=drive_id,
            drive_audio_revision=str(drive_content.get("revision") or drive_content.get("digest") or "unknown") if drive else "",
            drive_channels=int(drive_facts.get("channels") or drive_facts.get("channel_count") or 0),
            drive_audio_samples=int(drive_facts.get("samples") or 0),
            drive_sample_rate=int(drive_facts.get("sample_rate") or 0),
            source_sample_rate=audio_rate,
        )
        status = (
            f"READY · H3 {mode} · audio={settings['delivery_policy']['audio_output_mode']} · tracks={len(settings['tracks'])} "
            f"· channels={settings['source_audio']['channels'] or 'unknown'}"
        )
        if drive is not None:
            warnings = drive_silence_warnings(settings, get_resource_payload(value, drive)["waveform"])
            status += " · drive=stem" + "".join(f" · WARNING {item}" for item in warnings)
        return io.NodeOutput(json.dumps(settings, ensure_ascii=False, indent=2), len(settings["tracks"]), status)


class MMH3H3AudioSyncProof(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3H3AudioSyncProof",
            display_name="MMH3 H3 Audio Sync Proof",
            category=CATEGORY + "/Advanced",
            description="Record frozen native-H3 conditioning provenance for audio-driven/lipsync chunks before packing the result.",
            inputs=[
                io.String.Input("settings_json", default="{}", multiline=True),
                io.String.Input("job_json", default="{}", multiline=True),
            ],
            outputs=[io.String.Output("process_info_json"), io.String.Output("status")],
        )

    @classmethod
    def execute(cls, settings_json: str, job_json: str) -> io.NodeOutput:
        settings = _json_object(settings_json, "settings_json")
        job = _json_object(job_json, "job_json")
        proof = build_h3_audio_sync_chunk_proof(settings, job)
        process_info = {"audio_sync": proof}
        validate_lipsync_chunk_proof(settings, job, process_info)
        return io.NodeOutput(
            json.dumps(process_info, ensure_ascii=False, indent=2),
            f"READY · native H3 {proof['mode']} proof · job={job.get('job_id', '?')}",
        )


class MMH3AutomationAudioChunk(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3AutomationAudioChunk",
            display_name="MMH3 Automation Audio-Master Chunk",
            category=CATEGORY + "/Advanced",
            description=(
                "Trim one immutable master-audio slice for an H3 generation job, right-pad only the legal "
                "conditioning tail when required, and preserve packet image/reference resources."
            ),
            inputs=[
                MMH3.Input("packet"),
                io.String.Input("plan_json", default="{}", multiline=True),
                io.Int.Input("chunk_index", default=0, min=0, max=999999),
                io.String.Input("job_id", default="", advanced=True),
                io.String.Input("settings_json", default="{}", multiline=True, optional=True, advanced=True),
            ],
            outputs=[MMH3.Output("packet"), io.Audio.Output("audio"), io.String.Output("context_json"), io.Int.Output("generation_frames"), io.String.Output("status")],
            enable_expand=True,
        )

    @classmethod
    def execute(cls, packet, plan_json: str, chunk_index: int, job_id: str, settings_json: str = "{}") -> io.NodeOutput:
        value = _packet(packet)
        plan = _json_object(plan_json, "plan_json")
        settings = _json_object(settings_json, "settings_json")
        if settings:
            validate_audio_sync_source(value, settings)
        if str(plan.get("source_id")) != str(value.manifest.get("id")):
            raise MMH3ResourceError("Chunk plan source_id does not match the input packet")
        if value.get_primary("audio") is None:
            raise MMH3ResourceError("Audio-master chunk requires an explicit primary audio resource")
        planner = str((plan.get("settings") or {}).get("planner") or "")
        if planner not in H3_AUDIO_TIMELINE_PLANNERS:
            raise MMH3ResourceError("Audio-master chunk requires an H3 audio timeline or interactive plan")
        selection = resolve_chunk_execution(plan, chunk_index=int(chunk_index), job_id=job_id)
        expansion = build_audio_timeline_chunk_expansion(
            selection, packet=value, drive_resource_id=drive_audio_resource_id(settings),
        )
        return io.NodeOutput(expansion.packet, expansion.audio, expansion.context_json, expansion.generation_frames, expansion.status, expand=expansion.graph)


class MMH3AutomationVideoChunk(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3AutomationVideoChunk",
            display_name="MMH3 Automation Video Chunk",
            category=CATEGORY + "/Advanced",
            description="Lazily trim one planned VIDEO chunk and its optional AUDIO, then return a self-describing MMH3 packet.",
            inputs=[
                MMH3.Input("packet"),
                io.String.Input("plan_json", default="{}", multiline=True),
                io.Int.Input("chunk_index", default=0, min=0, max=999999),
                io.String.Input("job_id", default="", advanced=True, tooltip="Stable selector; when set, overrides chunk_index."),
                io.String.Input("settings_json", default="{}", multiline=True, optional=True, advanced=True),
            ],
            outputs=[
                MMH3.Output("packet"),
                io.Video.Output("video"),
                io.Audio.Output("audio"),
                io.String.Output("context_json"),
                io.String.Output("status"),
            ],
            enable_expand=True,
        )

    @classmethod
    def execute(cls, packet, plan_json: str, chunk_index: int, job_id: str, settings_json: str = "{}") -> io.NodeOutput:
        value = _packet(packet)
        plan = _json_object(plan_json, "plan_json")
        settings = _json_object(settings_json, "settings_json")
        if settings:
            validate_audio_sync_source(value, settings)
        if str(plan.get("source_id")) != str(value.manifest.get("id")):
            raise MMH3ResourceError("Chunk plan source_id does not match the input packet")
        if value.get_primary("video") is None:
            raise MMH3ResourceError("Automation video chunk requires an explicit primary video resource")
        selection = resolve_chunk_execution(plan, chunk_index=int(chunk_index), job_id=job_id)
        expansion = build_video_chunk_expansion(
            selection,
            packet=value,
            has_audio=value.get_primary("audio") is not None,
            drive_resource_id=drive_audio_resource_id(settings),
        )
        return io.NodeOutput(
            expansion.packet,
            expansion.video,
            expansion.audio,
            expansion.context_json,
            expansion.status,
            expand=expansion.graph,
        )


class MMH3TrimAudioSamples(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3TrimAudioSamples",
            display_name="MMH3 Trim Audio Samples",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description="Trim AUDIO by exact absolute PCM sample boundaries; avoids independent time-rounding drift.",
            inputs=[
                io.Audio.Input("audio"),
                io.Int.Input("start_sample", default=0, min=0, max=0x7FFFFFFFFFFFFFFF),
                io.Int.Input("end_sample", default=1, min=1, max=0x7FFFFFFFFFFFFFFF),
            ],
            outputs=[io.Audio.Output("audio")],
        )

    @classmethod
    def execute(cls, audio, start_sample: int, end_sample: int) -> io.NodeOutput:
        try:
            trimmed = trim_audio_samples(audio, start_sample, end_sample)
        except ValueError as exc:
            raise MMH3ResourceError(str(exc)) from exc
        return io.NodeOutput(trimmed)


class MMH3TrimAudioSamplesPadded(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3TrimAudioSamplesPadded",
            display_name="MMH3 Trim Audio Samples + EOF Pad",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description="Sample-exact audio trim that right-pads only beyond EOF; intended for legal H3 conditioning windows.",
            inputs=[
                io.Audio.Input("audio"),
                io.Int.Input("start_sample", default=0, min=0, max=0x7FFFFFFFFFFFFFFF),
                io.Int.Input("end_sample", default=1, min=1, max=0x7FFFFFFFFFFFFFFF),
            ],
            outputs=[io.Audio.Output("audio")],
        )

    @classmethod
    def execute(cls, audio, start_sample: int, end_sample: int) -> io.NodeOutput:
        try:
            trimmed = trim_audio_samples_padded(audio, start_sample, end_sample)
        except ValueError as exc:
            raise MMH3ResourceError(str(exc)) from exc
        return io.NodeOutput(trimmed)


def plan_audio_master_timeline(
    packet, generation_duration_seconds: float, context_seconds: float, boundary_mode: str = "fixed",
) -> str:
    """Plan legal 17n+5 H3 windows from the packet's primary 32 kHz master audio; return plan JSON.

    ``audio_aware`` ends shots on speech pauses or beats of that master audio.
    """
    if boundary_mode not in H3_AUDIO_BOUNDARY_MODES:
        raise MMH3ResourceError("boundary_mode must be fixed or audio_aware")
    value = _packet(packet)
    info = inspect_packet(value)
    audio = value.get_primary("audio")
    if audio is None:
        raise MMH3ResourceError("Audio-master timeline requires an explicit primary audio resource")
    facts = resource_facts(audio)
    sample_rate = int(facts.get("sample_rate") or 0)
    samples = int(facts.get("samples") or 0)
    if sample_rate != 32000:
        raise MMH3ResourceError(f"H3 audio-master timeline requires 32000 Hz source audio; got {sample_rate or 'unknown'}")
    if samples < 1:
        raise MMH3ResourceError("Audio-master timeline requires exact source audio sample-count metadata")
    plan = plan_h3_audio_timeline_chunks(
        source_id=str(info.get("id") or "unknown"),
        total_audio_samples=samples,
        audio_sample_rate=sample_rate,
        generation_duration_seconds=float(generation_duration_seconds),
        context_seconds=float(context_seconds),
        boundary_mode=boundary_mode,
        audio_cues=_primary_audio_cues(value, 24.0) if boundary_mode == "audio_aware" else (),
    )
    return json.dumps(plan.to_dict(), ensure_ascii=False, indent=2)


__all__ = [
    "MMH3AutomationAudioChunk",
    "MMH3AutomationVideoChunk",
    "MMH3InteractiveAudioTimelinePlan",
    "MMH3LongVideoChunkPlan",
    "MMH3LongVideoAudioSyncSettings",
    "MMH3H3AudioSyncProof",
    "MMH3TrimAudioSamples",
    "MMH3TrimAudioSamplesPadded",
]
