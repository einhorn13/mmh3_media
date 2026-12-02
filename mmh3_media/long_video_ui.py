"""Persistent, sequential ComfyUI orchestration using the existing F18 contracts.

One path: ``generate`` drafts every scene that has no take (one queued prompt per
scene, chained through a durable handoff), the user reviews and retakes scenes in
any order, and ``assemble`` accepts the chosen or latest take of each reviewed scene.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from .automation_execution import (
    acquire_next_execution_job, accept_execution_candidate, commit_execution_artifact,
    commit_execution_candidate, load_execution_ledger, reopen_execution_job, save_execution_ledger,
    transition_execution_job,
)
from .automation_runner import materialize_job_workflow, materialize_assembly_workflow, stamp_submission_workflow, recover_saved_artifact
from .errors import MMH3ResourceError
from .project_actions import _publication_lock

BOOT_ID = uuid.uuid4().hex
ROOT = Path(__file__).resolve().parents[1]
_TODO = {"pending", "failed", "cancelled"}


def project_directory(output_root, prefix):
    raw = str(prefix).strip().replace("\\", "/")
    relative = Path(raw)
    if not raw or relative.is_absolute() or any(p in {".", ".."} or ":" in p for p in relative.parts):
        raise MMH3ResourceError("Project must be a relative output directory without '..' or ':'")
    root = Path(output_root).resolve()
    directory = (root / relative).resolve()
    if not directory.is_relative_to(root) or directory == root:
        raise MMH3ResourceError("Project directory escapes the output directory")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def lock_project(directory):
    return _publication_lock(Path(directory) / ".studio.lock")


def store(directory, ledger):
    save_execution_ledger(ledger, Path(directory) / "ledger.json")


def read(directory):
    return load_execution_ledger(Path(directory) / "ledger.json")


def next_step(ledger):
    states = [job["state"] for job in ledger["jobs"]]
    if ledger["studio"].get("final_path"):
        return "Done: the final video is assembled."
    if "running" in states:
        return "Drafting scenes. Review finished drafts meanwhile."
    left = sum(state in _TODO for state in states)
    if left:
        return f"{left} scene(s) without a draft: choose generate."
    if "review" in states:
        return "All scenes drafted: retake the weak ones, then assemble (it keeps the chosen or latest take)."
    return "All scenes accepted: choose assemble."


def summary(ledger, note=""):
    rows = [f"{entry['job_id']}: {entry['state']} · takes={len(entry.get('candidates', []))}" for entry in ledger["jobs"]]
    handoff = ledger["studio"].get("handoff")
    if handoff and handoff.get("state") == "failed":
        rows.append("handoff failed: " + str(handoff.get("error", "")))
    latest = ledger["studio"].get("latest_takes")
    if latest:
        rows.append("Latest take used, none chosen: " + ", ".join(latest))
    shots = ledger["studio"].get("shot_list", {}).get("note")
    if shots:
        rows.append(shots)
    return "\n".join([ledger["status"], *rows, note or next_step(ledger)])


def _settle(ledger, job_id):
    """The user decided about this scene: it is redrafted in a running chain and no longer auto-picked."""
    for key in ("attempted", "latest_takes"):
        if key in ledger["studio"]:
            ledger["studio"][key] = [item for item in ledger["studio"][key] if item != job_id]
    return ledger


def _entry(ledger, job_id):
    return next(job for job in ledger["jobs"] if job["job_id"] == job_id)


def _target(ledger, candidate_id, job_id):
    if candidate_id:
        owner = next((job for job in ledger["jobs"] for take in job.get("candidates", []) if take["candidate_id"] == candidate_id), None)
        if owner is None:
            raise MMH3ResourceError(f"Take {candidate_id!r} does not exist; refresh the take list")
        if job_id and owner["job_id"] != job_id:
            raise MMH3ResourceError("The selected take belongs to another scene")
        return owner
    if job_id:
        owner = next((job for job in ledger["jobs"] if job["job_id"] == job_id), None)
        if owner is None:
            raise MMH3ResourceError(f"Scene {job_id!r} does not exist")
        return owner
    reviews = [job for job in ledger["jobs"] if job["state"] == "review"]
    if len(reviews) != 1:
        raise MMH3ResourceError("Choose a take: the action needs to know which scene it changes")
    return reviews[0]


def review_action(ledger, action, candidate_id="", job_id=""):
    """Accept a take or retake a scene; accepted scenes are reopened, never regenerated here."""
    candidate_id = str(candidate_id or "").strip()
    entry = _target(ledger, candidate_id, str(job_id or ""))
    if entry["state"] == "running":
        raise MMH3ResourceError(f"{entry['job_id']} is generating; wait for its draft")
    if entry["state"] == "completed":
        if action == "accept" and candidate_id in {"", entry.get("selected_candidate_id")}:
            return _settle(ledger, entry["job_id"])
        ledger = reopen_execution_job(ledger, entry["job_id"])
        entry = _entry(ledger, entry["job_id"])
    if action == "accept":
        takes = entry.get("candidates", [])
        selected = candidate_id or entry.get("selected_candidate_id") or (takes[-1]["candidate_id"] if takes else "")
        if not selected:
            raise MMH3ResourceError(f"{entry['job_id']} has no take yet; choose generate")
        updated = accept_execution_candidate(ledger, entry["job_id"], selected)
    elif entry["state"] == "review":
        updated = transition_execution_job(ledger, entry["job_id"], "reroll")
    elif entry["state"] == "cancelled":
        updated = transition_execution_job(ledger, entry["job_id"], "reset")
    else:
        return _settle(ledger, entry["job_id"])  # Already waiting for generate.
    updated["studio"].pop("final_path", None)
    return _settle(updated, entry["job_id"])


def prepare_assembly(ledger):
    """Keep the chosen (or latest) take of every reviewed scene; refuse undrafted scenes.

    Scenes assembled from their latest take without a choice are listed in the status.
    """
    missing = [job["job_id"] for job in ledger["jobs"] if job["state"] not in {"review", "completed"}]
    if missing:
        raise MMH3ResourceError("Scenes still generating or without a take: " + ", ".join(missing) + ". Choose generate first.")
    latest = list(ledger["studio"].get("latest_takes", []))
    for job in [job for job in ledger["jobs"] if job["state"] == "review"]:
        chosen = job.get("selected_candidate_id")
        ledger = accept_execution_candidate(ledger, job["job_id"], chosen or job["candidates"][-1]["candidate_id"])
        ledger["studio"].pop("final_path", None)
        if not chosen and job["job_id"] not in latest:
            latest.append(job["job_id"])
    if latest:
        ledger["studio"]["latest_takes"] = latest
    return ledger


def control(directory, reset=False):
    """Pause/cancel written by the MMH3 Runs panel for ``ledger.json``; ``reset`` resumes."""
    from .runner_control import read_runner_control, write_runner_control
    from .runner_status import control_path
    path = control_path(Path(directory) / "ledger.json")
    try:
        value = read_runner_control(path)
    except MMH3ResourceError:
        value = "pause"  # An unreadable request must not start more GPU work.
    if reset and value != "run":
        write_runner_control(path, "run")
        value = "run"
    return value


def acquire(directory, ledger, output_root, prompt_id, exclude_job_ids=()):
    if any(job["state"] == "running" for job in ledger["jobs"]):
        raise MMH3ResourceError("A scene is already generating; wait for it or choose generate after it stops")
    updated, lease = acquire_next_execution_job(ledger, mode="include_cancelled", exclude_job_ids=tuple(exclude_job_ids))
    if lease is None:
        return ledger, None
    # One attempt per scene and run: a run of N scenes queues at most N steps.
    updated["studio"]["attempted"] = [*updated["studio"].get("attempted", []), lease["job_id"]]
    prefix = Path(directory).relative_to(Path(output_root).resolve()).as_posix()
    lease["filename_prefix"] = f"{prefix}/shots/{lease['job_id']}/take_{lease['attempt']:03d}"
    receipt = {"contract": "mmh3_ui_submission_v1", "job_id": lease["job_id"], "lease_id": lease["lease_id"]}
    if (Path(directory) / "source.mmh3").is_file():
        from .studio_projects import materialize_scene
        materialize_scene(directory, updated, lease)
    updated["studio"]["submission"] = {"receipt": receipt, "filename_prefix": lease["filename_prefix"], "prompt_id": str(prompt_id), "boot_id": BOOT_ID, "lease": lease}
    store(directory, updated)
    return updated, lease


def recover(directory, ledger, output_root, running_prompt_ids, failed_prompt_ids):
    handoff = ledger["studio"].get("handoff")
    if handoff and handoff.get("state") in {"pending", "queued", "failed"}:
        if handoff["prompt_id"] in running_prompt_ids:
            raise MMH3ResourceError("Studio is already drafting scenes (its next prompt is queued)")
        handoff["state"] = "recovered"
        store(directory, ledger)
    submission = ledger["studio"].get("submission")
    if not submission or not any(j["state"] == "running" for j in ledger["jobs"]):
        return ledger
    prompt_id = submission["prompt_id"]
    if prompt_id in running_prompt_ids:
        raise MMH3ResourceError("Studio is already drafting a scene (its prompt is queued or running)")
    packet_path = recover_saved_artifact(output_root, submission)
    lease = submission["lease"]
    if packet_path:
        updated = commit_saved(ledger, lease, packet_path)
    elif prompt_id in failed_prompt_ids or submission.get("boot_id") != BOOT_ID:
        updated = transition_execution_job(ledger, lease["job_id"], "fail", lease_id=lease["lease_id"], error="Interrupted UI prompt; no matching saved artifact")
    else:
        raise MMH3ResourceError("Prompt outcome is unknown. Recovery retained the lease to avoid a duplicate generation.")
    updated["studio"].pop("submission", None)
    store(directory, updated)
    return updated


def next_lease(directory, ledger, output_root, prompt_id, queue, *, manual):
    """Settle the previous attempt, then lease the next scene without a draft.

    ``queue`` is ``(active, failed, interrupted)`` prompt IDs. A manual generate
    starts a new run: it resumes a paused chain and retries every failed scene once.
    A chained step skips scenes already attempted in this run (no retry loop) and
    stops after a cancelled prompt or a pause request. Returns ``(ledger, lease_or_None, note)``.
    """
    active, failed, interrupted = queue
    handoff = ledger["studio"].get("handoff") or {}
    if manual and handoff.get("state") in {"pending", "queued"} and handoff.get("prompt_id") in active:
        control(directory, reset=True)  # A paused chain keeps going; retaken scenes join this run.
        return ledger, None, "Already drafting scenes; retaken scenes join the current run."
    submission = ledger["studio"].get("submission")
    cancelled = bool(submission and submission["prompt_id"] in interrupted)
    ledger = recover(directory, ledger, output_root, active, set(failed) | set(interrupted))
    if cancelled and not manual:
        return ledger, None, "Stopped after a cancelled scene. Choose generate to continue."
    requested = control(directory, reset=manual)
    if requested != "run":
        return ledger, None, f"Paused from MMH3 Runs ({requested}). Choose generate to continue."
    if manual:
        ledger["studio"]["attempted"] = []
    updated, lease = acquire(directory, ledger, output_root, prompt_id, ledger["studio"].get("attempted", []))
    return updated, lease, ""


def commit_saved(ledger, lease, packet_path):
    function = commit_execution_candidate if ledger["effective_settings"].get("review_policy") == "candidate_required" else commit_execution_artifact
    updated = function(ledger, lease["job_id"], lease_id=lease["lease_id"], packet_path=packet_path)
    scene = ledger.get("studio", {}).get("scene_sources", {}).get(lease["job_id"])
    if scene:
        entry = next(e for e in updated["jobs"] if e["job_id"] == lease["job_id"])
        if entry.get("candidates"):
            entry["candidates"][-1].update(scene_revision=scene["revision"], scene_source=scene["path"],
                scene_prompt=scene.get("source_prompt", scene["prompt"]), scene_references=scene.get("references"))
    return updated


def render_settings(prompt, width, height, steps, engine=None, *, list_files=None):
    """Frozen render settings of a new project: models chosen once, like H3 Engine's Auto.

    Files selected in a connected H3 Engine win; every slot left on Auto is resolved
    together, so a missing or ambiguous install is reported in one error.
    """
    from .engine_selection import parse_engine_config, resolve_engine_assets
    assets = resolve_engine_assets(parse_engine_config(engine), "ref2va", list_files=list_files)
    checkpoint = assets["checkpoint"].lower()
    if "fl2va" in checkpoint and "ref2va" not in checkpoint:
        raise MMH3ResourceError(f"Studio needs H3 Ref2VA (identity image and references); H3 Engine selects "
                                f"FL2VA {assets['checkpoint']}. Select a Ref2VA file or leave the checkpoint on Auto.")
    return {"prompt": prompt, "model_name": assets["checkpoint"], "clip_name": assets["clip_name"],
            "video_vae_name": assets["video_vae_name"], "audio_vae_name": assets["audio_vae_name"],
            "width": width, "height": height, "steps": steps}


_RENDER_SLOTS = (("checkpoint", "model_name"), ("clip_name", "clip_name"),
                 ("video_vae_name", "video_vae_name"), ("audio_vae_name", "audio_vae_name"))


def check_engine(render, engine):
    """An existing project keeps its frozen models; an H3 Engine selecting other files is an error, not a switch."""
    from .engine_selection import parse_engine_config
    config = parse_engine_config(engine)
    changed = [f"{key}: project {render.get(key)!r}, H3 Engine {config[slot]!r}" for slot, key in _RENDER_SLOTS
               if config.get(slot, "Auto") != "Auto" and config[slot] != render.get(key)]
    if changed:
        raise MMH3ResourceError("This Studio project keeps the models it was created with, so all scenes match ("
                                + "; ".join(changed) + "). Set these H3 Engine fields to Auto or to the project files, "
                                "or use a new project name for other models.")


def job_workflow(ledger, lease):
    template = json.loads((ROOT / "example_workflows/automation/mmh3_f18_image_lipsync_api.json").read_text(encoding="utf-8"))
    workflow = materialize_job_workflow(template, ledger, lease)
    settings = ledger["studio"]["render"]
    for key, input_name, setting in (("6", "clip_name", "clip_name"), ("7", "vae_name", "video_vae_name"), ("8", "vae_name", "audio_vae_name"), ("10", "unet_name", "model_name")):
        workflow[key]["inputs"][input_name] = settings[setting]
    workflow["9"]["inputs"].update(prompt_override=settings["prompt"], width_override=settings["width"], height_override=settings["height"])
    scene = ledger["studio"].get("scene_sources", {}).get(lease["job_id"])
    if scene:
        workflow["1"]["inputs"]["path_override"] = scene["path"]
        if "scene_id" in scene:
            # Master insertion changes native reference numbering. Compile only after it.
            workflow["3"]["inputs"]["mode"] = "add"
            workflow["StudioMasterAlias"] = {"class_type": "MMH3ReferenceAlias", "inputs": {
                "packet": ["3", 0], "resource_id": ["3", 1], "alias": "master_audio",
                "scenes_json": json.dumps([scene["scene_id"]])}}
            workflow["StudioSceneReferences"] = {"class_type": "MMH3SceneReferences", "inputs": {
                "packet": ["StudioMasterAlias", 0], "scene_id": scene["scene_id"], "prompt": scene["source_prompt"]}}
            workflow["9"]["inputs"].update(packet=["StudioSceneReferences", 0], prompt_override=["StudioSceneReferences", 1])
        else:
            workflow["9"]["inputs"]["prompt_override"] = scene["prompt"]
    workflow["15"]["inputs"]["steps"] = settings["steps"]
    return stamp_submission_workflow(workflow, ledger["studio"]["submission"]["receipt"])


def assembly_workflow(ledger, prefix):
    template = json.loads((ROOT / "example_workflows/automation/mmh3_f18_long_video_lipsync_assembly_api.json").read_text(encoding="utf-8"))
    template["3"]["inputs"]["filename_prefix"] = prefix + "/final_video"
    template["4"]["inputs"]["filename_prefix"] = prefix + "/final"
    return materialize_assembly_workflow(template, ledger)


def expand_api(graph, workflow, external_nodes=None):
    """Convert a flattened API template into real ComfyUI expansion links."""
    built, visiting = dict(external_nodes or {}), set()
    def build(key):
        if key in built:
            return built[key]
        if key in visiting:
            raise MMH3ResourceError("Expansion dependency cycle")
        visiting.add(key)
        definition = workflow[key]
        def resolve(value):
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and (value[0] in workflow or value[0] in built) and type(value[1]) is int:
                return build(value[0]).out(value[1])
            return value
        built[key] = graph.node(definition["class_type"], **{name: resolve(value) for name, value in definition["inputs"].items()})
        visiting.remove(key)
        return built[key]
    for key in workflow:
        build(key)
    return built
