"""Resumable automation ledger, checkpoint and final assembly nodes."""
from __future__ import annotations

import json
from pathlib import Path
from .automation_estimate import build_prequeue_estimate, prequeue_summary
from .automation_assembly import assemble_chunk_packets
from .automation_lipsync import AUDIO_OUTPUT_MODES
from .automation_execution import (
    acquire_next_execution_job,
    append_interactive_audio_try,
    build_chunk_assembly_map,
    accept_execution_candidate,
    commit_execution_artifact,
    commit_execution_candidate,
    create_execution_ledger,
    deterministic_artifact_prefix,
    finalize_interactive_audio_sequence,
    save_execution_ledger,
    set_execution_audio_delivery_policy,
    select_resume_jobs,
    transition_execution_job,
)
from .node_support import _json_object, CATEGORY, MMH3, _safe_output_prefix, folder_paths, io
from .errors import MMH3ResourceError



class MMH3AutomationLedger(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3AutomationLedger",
            display_name="MMH3 Automation Ledger",
            category=CATEGORY + "/Advanced",
            description="Acquire/commit resumable jobs with attempt leases, deterministic save prefixes and stale-worker protection.",
            inputs=[
                io.String.Input("plan_json", default="{}", multiline=True),
                io.String.Input("ledger_json", default="{}", multiline=True, advanced=True),
                io.Combo.Input("action", options=["initialize", "inspect", "acquire_next", "append_next", "finalize_sequence", "set_audio_delivery", "start", "commit_artifact", "commit_candidate", "accept_candidate", "reroll", "complete", "fail", "cancel", "reset", "reopen"], default="initialize"),
                io.String.Input("job_id", default="", advanced=True),
                io.String.Input("lease_id", default="", advanced=True),
                io.String.Input("operation", default="process"),
                io.Combo.Input("error_policy", options=["stop_on_error", "continue_on_error"], default="stop_on_error"),
                io.String.Input("effective_settings_json", default="{}", multiline=True, advanced=True),
                io.String.Input("artifact_json", default="{}", multiline=True, advanced=True),
                io.String.Input("packet_path", default="", advanced=True, tooltip="Existing .mmh3 path returned by MMH3 Save for commit_artifact."),
                io.String.Input("packet_id", default="", advanced=True),
                io.String.Input("candidate_id", default="", advanced=True, optional=True, tooltip="Candidate to accept when action=accept_candidate."),
                io.String.Input("candidate_label", default="", advanced=True, optional=True),
                io.String.Input("candidate_notes", default="", multiline=True, advanced=True, optional=True),
                io.Combo.Input("audio_output_mode", options=list(AUDIO_OUTPUT_MODES), default="master_only", advanced=True, optional=True),
                io.Float.Input("master_gain_db", default=0.0, min=-120.0, max=24.0, step=0.5, advanced=True, optional=True),
                io.Float.Input("generated_gain_db", default=-18.0, min=-120.0, max=24.0, step=0.5, advanced=True, optional=True),
                io.Boolean.Input("peak_limit", default=True, advanced=True, optional=True),
                io.Float.Input("next_shot_duration_seconds", default=5.0, min=0.1, max=15.0, step=0.1, advanced=True, optional=True),
                io.Float.Input("next_context_seconds", default=0.5, min=0.0, max=4.0, step=0.1, advanced=True, optional=True),
                io.String.Input("error", default="", multiline=True, advanced=True),
                io.Combo.Input("resume_mode", options=["pending_and_failed", "failed_only", "include_cancelled"], default="pending_and_failed"),
            ],
            outputs=[
                io.String.Output("ledger_json"),
                io.String.Output("resume_job_ids_json"),
                io.String.Output("status"),
                io.Int.Output("revision"),
                io.String.Output("active_job_id"),
                io.String.Output("active_lease_id"),
                io.String.Output("filename_prefix"),
                io.String.Output("job_json"),
                io.String.Output("estimate_json"),
                io.String.Output("estimate_summary"),
            ],
        )

    @classmethod
    def execute(
        cls,
        plan_json: str,
        ledger_json: str,
        action: str,
        job_id: str,
        lease_id: str,
        operation: str,
        error_policy: str,
        effective_settings_json: str,
        artifact_json: str,
        packet_path: str,
        packet_id: str,
        error: str,
        resume_mode: str,
        candidate_id: str = "",
        candidate_label: str = "",
        candidate_notes: str = "",
        audio_output_mode: str = "master_only",
        master_gain_db: float = 0.0,
        generated_gain_db: float = -18.0,
        peak_limit: bool = True,
        next_shot_duration_seconds: float = 5.0,
        next_context_seconds: float = 0.5,
    ) -> io.NodeOutput:
        active: dict = {}
        if action == "initialize":
            ledger = create_execution_ledger(
                _json_object(plan_json, "plan_json"),
                operation=operation,
                effective_settings=_json_object(effective_settings_json, "effective_settings_json"),
                error_policy=error_policy,
            )
        else:
            ledger = _json_object(ledger_json, "ledger_json")
            if action == "acquire_next":
                ledger, lease = acquire_next_execution_job(ledger, mode=resume_mode)
                active = lease or {}
            elif action == "append_next":
                ledger = append_interactive_audio_try(
                    ledger,
                    shot_duration_seconds=float(next_shot_duration_seconds),
                    context_seconds=float(next_context_seconds),
                )
            elif action == "finalize_sequence":
                ledger = finalize_interactive_audio_sequence(ledger)
            elif action == "set_audio_delivery":
                ledger = set_execution_audio_delivery_policy(
                    ledger, audio_output_mode=audio_output_mode, master_gain_db=float(master_gain_db),
                    generated_gain_db=float(generated_gain_db), peak_limit=bool(peak_limit),
                )
            elif action == "commit_artifact":
                ledger = commit_execution_artifact(
                    ledger,
                    job_id.strip(),
                    lease_id=lease_id.strip(),
                    packet_path=packet_path.strip(),
                    packet_id=packet_id.strip(),
                )
            elif action == "commit_candidate":
                ledger = commit_execution_candidate(
                    ledger,
                    job_id.strip(),
                    lease_id=lease_id.strip(),
                    packet_path=packet_path.strip(),
                    packet_id=packet_id.strip(),
                    label=candidate_label,
                    notes=candidate_notes,
                )
            elif action == "accept_candidate":
                ledger = accept_execution_candidate(ledger, job_id.strip(), candidate_id.strip())
            elif action != "inspect":
                artifact = _json_object(artifact_json, "artifact_json") if action == "complete" else None
                ledger = transition_execution_job(
                    ledger,
                    job_id.strip(),
                    action,
                    artifact=artifact,
                    error=error,
                    lease_id=lease_id.strip(),
                )
            if not active:
                running = [item for item in ledger["jobs"] if item["state"] == "running"]
                if len(running) == 1:
                    item = running[0]
                    active = {
                        "job_id": item["job_id"],
                        "lease_id": item["lease_id"],
                        "filename_prefix": "",
                        "job": item["job"],
                    }
        resume_ids = select_resume_jobs(ledger, mode=resume_mode)
        status = f"READY · automation ledger · status={ledger['status']} resume_jobs={len(resume_ids)}"
        first_job_id = ledger["jobs"][0]["job_id"] if ledger.get("jobs") else ""
        prefix_root = ""
        if first_job_id:
            prefix_root = deterministic_artifact_prefix(ledger, first_job_id).rsplit("/", 1)[0]
        estimate = build_prequeue_estimate(
            ledger["plan"],
            operation=str(ledger.get("operation") or "unknown"),
            effective_settings=ledger.get("effective_settings") or {},
            output_prefix=prefix_root,
            error_policy=str(ledger.get("error_policy") or ""),
        )
        estimate_text = json.dumps(estimate, ensure_ascii=False, indent=2)
        estimate_status = prequeue_summary(estimate)
        return io.NodeOutput(
            json.dumps(ledger, ensure_ascii=False, indent=2),
            json.dumps(list(resume_ids), ensure_ascii=False),
            status,
            int(ledger["revision"]),
            str(active.get("job_id") or ""),
            str(active.get("lease_id") or ""),
            str(active.get("filename_prefix") or ""),
            json.dumps(active.get("job") or {}, ensure_ascii=False, indent=2),
            estimate_text,
            estimate_status,
        )


class MMH3AutomationCheckpoint(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3AutomationCheckpoint",
            display_name="MMH3 Automation Checkpoint",
            category=CATEGORY + "/Advanced",
            description="Atomically overwrite one resumable ledger JSON inside the ComfyUI output directory.",
            inputs=[
                io.String.Input("ledger_json", default="{}", multiline=True),
                io.String.Input("filename_prefix", default="mmh3_automation/checkpoints/ledger"),
            ],
            outputs=[io.String.Output("ledger_json"), io.String.Output("path"), io.String.Output("status")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, ledger_json: str, filename_prefix: str) -> io.NodeOutput:
        ledger = _json_object(ledger_json, "ledger_json")
        relative = _safe_output_prefix(filename_prefix)
        target = (Path(folder_paths.get_output_directory()) / relative).with_suffix(".json").resolve()
        output_root = Path(folder_paths.get_output_directory()).resolve()
        try:
            target.relative_to(output_root)
        except ValueError as exc:
            raise MMH3ResourceError("Checkpoint path escapes the ComfyUI output directory") from exc
        saved = save_execution_ledger(ledger, target, output_root=output_root)
        return io.NodeOutput(
            json.dumps(ledger, ensure_ascii=False, indent=2),
            str(saved),
            f"SAVED · automation checkpoint · revision={ledger['revision']}",
        )


class MMH3AutomationAssemblyGate(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3AutomationAssemblyGate",
            display_name="MMH3 Automation Assembly Gate",
            category=CATEGORY + "/Assemble",
            description="Fail-closed final assembly map for completed contiguous long-video chunks.",
            inputs=[io.String.Input("ledger_json", default="{}", multiline=True)],
            outputs=[io.String.Output("assembly_map_json"), io.Int.Output("segments"), io.String.Output("status")],
        )

    @classmethod
    def execute(cls, ledger_json: str) -> io.NodeOutput:
        assembly = build_chunk_assembly_map(_json_object(ledger_json, "ledger_json"))
        count = len(assembly["segments"])
        return io.NodeOutput(
            json.dumps(assembly, ensure_ascii=False, indent=2),
            count,
            f"READY · chunk assembly · segments={count} frames={assembly['output_frames']}",
        )


class MMH3AutomationAssembleChunks(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3AutomationAssembleChunks",
            display_name="MMH3 Automation Assemble Chunks",
            category=CATEGORY + "/Assemble",
            description="Verify committed chunk archives, remove read overlap by ownership and build one bounded-streaming VIDEO with exact PCM.",
            inputs=[io.String.Input("assembly_map_json", default="{}", multiline=True)],
            outputs=[
                MMH3.Output("packet"),
                io.Video.Output("video"),
                io.Audio.Output("audio"),
                io.String.Output("report_json"),
                io.String.Output("status"),
            ],
        )

    @classmethod
    def execute(cls, assembly_map_json: str) -> io.NodeOutput:
        result = assemble_chunk_packets(_json_object(assembly_map_json, "assembly_map_json"))
        count = len(result.report["segments"])
        return io.NodeOutput(
            result.packet,
            result.video,
            result.audio,
            json.dumps(result.report, ensure_ascii=False, indent=2),
            f"READY · bounded assembly · chunks={count} frames={result.report['output_frames']}",
        )
