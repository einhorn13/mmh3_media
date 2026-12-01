"""Batch input planning, pre-queue estimates and raw-video import nodes."""
from __future__ import annotations

import json
from .automation import plan_batch_inputs
from .automation_batch_stitch import inspect_batch_stitch_plan
from .raw_video_import import normalize_batch_plan
from .automation_estimate import build_prequeue_estimate, prequeue_summary
from .node_support import _json_object, CATEGORY, folder_paths, io
from .errors import MMH3ResourceError



class MMH3BatchInputPlan(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3BatchInputPlan",
            display_name="MMH3 Batch Input Plan",
            category=CATEGORY + "/Advanced",
            description="Create an ordered, deterministic planned-job manifest without opening or processing media.",
            inputs=[
                io.String.Input("paths_json", default="[]", multiline=True),
                io.Combo.Input("order", options=["natural", "provided"], default="natural"),
            ],
            outputs=[io.String.Output("plan_json"), io.Int.Output("jobs"), io.String.Output("status")],
        )

    @classmethod
    def execute(cls, paths_json: str, order: str) -> io.NodeOutput:
        try:
            paths = json.loads(paths_json)
        except json.JSONDecodeError as exc:
            raise MMH3ResourceError(f"paths_json is invalid: {exc}") from exc
        if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
            raise MMH3ResourceError("paths_json must be an array of file path strings")
        plan = plan_batch_inputs(paths, order=order)
        count = len(plan["jobs"])
        return io.NodeOutput(json.dumps(plan, ensure_ascii=False, indent=2), count, f"READY · batch plan · jobs={count}")


class MMH3BatchPreQueueEstimate(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3BatchPreQueueEstimate",
            display_name="MMH3 Batch Pre-Queue Estimate",
            category=CATEGORY + "/Advanced",
            description=(
                "Inspect MMH3 manifests without decoding media and report planned jobs, exact known AV totals, "
                "output naming, error policy and explicit unknowns before batch execution."
            ),
            inputs=[
                io.String.Input("plan_json", default="{}", multiline=True),
                io.Combo.Input("video_mode", options=["cut", "crossfade"], default="cut"),
                io.Combo.Input("audio_mode", options=["cut", "half_cosine"], default="cut"),
                io.Int.Input("overlap_frames", default=0, min=0, max=240),
                io.Combo.Input("error_policy", options=["stop_on_error", "skip_invalid"], default="stop_on_error"),
                io.String.Input("output_prefix", default="mmh3_automation/batch_stitch/final"),
            ],
            outputs=[
                io.String.Output("estimate_json"),
                io.String.Output("preflight_json"),
                io.String.Output("summary"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, plan_json: str, video_mode: str, audio_mode: str, overlap_frames: int, error_policy: str, output_prefix: str) -> io.NodeOutput:
        plan = _json_object(plan_json, "plan_json")
        prepared = inspect_batch_stitch_plan(
            plan,
            search_roots=(folder_paths.get_input_directory(), folder_paths.get_output_directory()),
            error_policy=error_policy,
            video_mode=video_mode,
            audio_mode=audio_mode,
            overlap_frames=int(overlap_frames),
        )
        settings = {
            "assembly_mode": "streaming",
            "video_mode": video_mode,
            "audio_mode": audio_mode,
            "overlap_frames": int(overlap_frames),
        }
        estimate = build_prequeue_estimate(
            plan,
            operation="batch_stitch",
            effective_settings=settings,
            output_prefix=output_prefix,
            error_policy=error_policy,
            batch_preflight=prepared.report,
        )
        return io.NodeOutput(
            json.dumps(estimate, ensure_ascii=False, indent=2),
            json.dumps(prepared.report, ensure_ascii=False, indent=2),
            prequeue_summary(estimate),
        )


class MMH3BatchNormalizeImport(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3BatchNormalizeImport",
            display_name="MMH3 Batch Normalize / Import Raw Video",
            category=CATEGORY + "/Advanced",
            description=(
                "Normalize raw VIDEO jobs into temporary decoded MMH3 archives using a file-backed "
                "video path and bounded full-PCM audio decode, then emit a stitch-ready batch plan."
            ),
            inputs=[
                io.String.Input("plan_json", default="{}", multiline=True),
                io.Int.Input("target_width", default=0, min=0, max=16384),
                io.Int.Input("target_height", default=0, min=0, max=16384),
                io.Int.Input("target_fps", default=24, min=1, max=240),
                io.Int.Input("target_audio_sample_rate", default=32000, min=8000, max=192000),
                io.Int.Input("target_audio_channels", default=2, min=1, max=2),
                io.Int.Input("max_audio_pcm_mb", default=512, min=1, max=32768, advanced=True),
                io.Combo.Input(
                    "error_policy",
                    options=["stop_on_error", "skip_invalid"],
                    default="stop_on_error",
                ),
            ],
            outputs=[
                io.String.Output("normalized_plan_json"),
                io.String.Output("report_json"),
                io.Int.Output("accepted"),
                io.String.Output("status"),
            ],
        )

    @classmethod
    def execute(
        cls,
        plan_json: str,
        target_width: int,
        target_height: int,
        target_fps: int,
        target_audio_sample_rate: int,
        target_audio_channels: int,
        max_audio_pcm_mb: int,
        error_policy: str,
    ) -> io.NodeOutput:
        normalized, report = normalize_batch_plan(
            _json_object(plan_json, "plan_json"),
            search_roots=(
                folder_paths.get_input_directory(),
                folder_paths.get_output_directory(),
            ),
            temp_root=folder_paths.get_temp_directory(),
            error_policy=error_policy,
            target_width=int(target_width),
            target_height=int(target_height),
            target_fps=int(target_fps),
            target_audio_sample_rate=int(target_audio_sample_rate),
            target_audio_channels=int(target_audio_channels),
            max_audio_pcm_mb=int(max_audio_pcm_mb),
        )
        accepted = int(report["counts"]["accepted"])
        canonical = "canonical" if report["stitch_canonical"] else "noncanonical"
        status = (
            f"READY · raw normalize/import · accepted={accepted} · "
            f"skipped={report['counts']['skipped']} · {canonical}"
        )
        return io.NodeOutput(
            json.dumps(normalized, ensure_ascii=False, indent=2),
            json.dumps(report, ensure_ascii=False, indent=2),
            accepted,
            status,
        )
