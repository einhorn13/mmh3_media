from __future__ import annotations

import json

from .node_support import CATEGORY, MMH3, io, folder_paths
from .errors import MMH3ResourceError
from . import long_video_ui as studio


def _prompt_id():
    from comfy_execution.utils import get_executing_context
    return get_executing_context().prompt_id


def _client_id():
    try:
        from server import PromptServer
        return PromptServer.instance.client_id
    except (ImportError, AttributeError):
        return None


def _result(ledger, project, path="", note=""):
    text = studio.summary(ledger, note)
    previews = ledger["studio"].get("previews", {})
    candidates = [{**candidate, "preview": previews.get(candidate["packet_path"]), "scene_state": job["state"],
                   "accepted": job["state"] == "completed" and candidate["candidate_id"] == job.get("selected_candidate_id")}
                  for job in ledger["jobs"] for candidate in job.get("candidates", [])]
    view = {"project": project, "candidates": candidates, "path": str(path), "preview": previews.get(str(path)), "status": text}
    return io.NodeOutput(json.dumps(ledger), str(path), text, ui={"text": [text], "mmh3_studio": [view]})


def _queue_state():
    """Prompt IDs that are queued/running, ended with an error, or were cancelled by the user."""
    from server import PromptServer
    queue = PromptServer.instance.prompt_queue
    running, pending = queue.get_current_queue()
    active = {str(entry[1]) for entry in running + pending}
    failed, interrupted = set(), set()
    for key, value in queue.get_history().items():
        status = value.get("status") or {}
        if status.get("status_str") == "error":
            cancelled = any(m and m[0] == "execution_interrupted" for m in status.get("messages") or [])
            (interrupted if cancelled else failed).add(str(key))
    return active, failed, interrupted


class MMH3LongVideoStudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3LongVideoStudio", display_name="MMH3 Long Video Studio", category=CATEGORY + "/Continue",
            description="Audio-master long video. generate drafts every scene in one run (one queued prompt per scene; run again after a restart to continue). "
                        "Watch the takes, retake weak scenes and generate again, then assemble: it keeps the chosen or latest take of each scene. "
                        "Models are chosen automatically (Ref2VA, text encoder, both VAEs) or taken from a connected H3 Engine. "
                        "Sources, models and render settings are frozen per project; edit scene prompts, durations and references in Project Manager.",
            inputs=[
                io.String.Input("project", default="mmh3_studio/my_video"),
                io.Combo.Input("action", options=["generate", "accept", "retake", "assemble"], default="generate",
                    tooltip="generate: draft every scene without a take. accept: keep the selected take. retake: discard the selected take's scene for a new draft (takes are kept). assemble: build the final video."),
                io.String.Input("prompt", default="Use <Picture 1> as the identity reference. Follow @master_audio exactly for singing timing and mouth articulation. Stable identity, natural motion.", multiline=True),
                io.Int.Input("width", default=768, min=256, max=2048, step=32),
                io.Int.Input("height", default=448, min=256, max=2048, step=32),
                io.Float.Input("scene_seconds", default=8.0, min=5.0, max=15.1, step=0.1),
                io.Float.Input("context_seconds", default=0.5, min=0.0, max=4.0, step=0.1),
                io.String.Input("shot_list", default="", multiline=True, advanced=True,
                    tooltip="Optional: one scene per paragraph (or per line when there are no blank lines), each added to the prompt above. "
                            "Start or end a scene with [6s] (1 to 15 s) to set its length; scenes without one share the rest of the soundtrack. "
                            "The soundtrack sets the video length, and list timing replaces audio_aware cuts. Applied on generate when the text changes; "
                            "taken scenes keep their length and accepted ones their prompt."),
                io.Int.Input("steps", default=20, min=1, max=100, advanced=True, tooltip="Sampling steps of every scene. Applies when the project is created."),
                io.Combo.Input("boundary_mode", options=["fixed", "audio_aware"], default="fixed", advanced=True,
                    tooltip="fixed: equal scene lengths. audio_aware: end scenes on speech pauses or music beats of the master audio. Applies when the project is created."),
                io.String.Input("candidate_id", default="", advanced=True, tooltip="Take for accept/retake; the take picker fills this automatically."),
                io.Image.Input("image", optional=True), io.Audio.Input("audio", optional=True),
                MMH3.Input("references", optional=True, tooltip="Optional reference library from H3 Reference Cards. Frozen when creating the project; scene selections are edited in Project Manager."),
                io.String.Input("engine", force_input=True, optional=True,
                    tooltip="Optional H3 Engine: its selected model files replace Auto. Studio samples with its own steps. Models are frozen when the project is created; "
                            "later runs refuse an H3 Engine that selects other files."),
            ],
            outputs=[io.String.Output("ledger_json"), io.String.Output("path"), io.String.Output("status")],
            is_output_node=True, enable_expand=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        # Filesystem ledger actions must run even when the graph's widgets are unchanged.
        return float("nan")

    @classmethod
    def execute(cls, project, action, prompt, width, height, scene_seconds, context_seconds, shot_list="",
                steps=20, boundary_mode="fixed", candidate_id="", image=None, audio=None, references=None, engine=None):
        from .archive import save_archive
        from .core import MMH3Media
        from .media_metadata import describe_media_payload
        from .resource_model import descriptor_from_media_metadata
        from .h3_resource_semantics import make_reference_contract
        from .nodes_automation import MMH3LongVideoAudioSyncSettings, plan_audio_master_timeline
        from .automation_execution import create_execution_ledger
        from .shot_list import parse_shot_list
        from .studio_projects import apply_shot_list, shot_list_is_new
        shots = action == "generate" and bool(str(shot_list or "").strip())
        output_root = folder_paths.get_output_directory()
        directory = studio.project_directory(output_root, project)
        with studio.lock_project(directory):
            if (directory / "ledger.json").exists():
                ledger = studio.read(directory)
                if engine is not None:
                    studio.check_engine(ledger["studio"].get("render", {}), engine)
                if shots and shot_list_is_new(ledger, shot_list):
                    # The same list again changes nothing (nor undoes Project Manager edits made after it);
                    # a changed list sets prompts and untaken durations.
                    ledger, changed = apply_shot_list(ledger, shot_list)
                    if changed:
                        studio.store(directory, ledger)
            else:
                if action != "generate" or (image is None and references is None) or audio is None:
                    raise MMH3ResourceError("New project: connect an identity image and master audio, then choose generate")
                if width % 32 or height % 32:
                    raise MMH3ResourceError("H3 width and height must be multiples of 32")
                if shots:
                    parse_shot_list(shot_list)  # Report text mistakes before anything is saved.
                render = studio.render_settings(prompt, width, height, steps, engine)
                import torchaudio.functional as AF
                rate = int(audio["sample_rate"])
                waveform = audio["waveform"]
                if rate != 32000:
                    waveform = AF.resample(waveform, rate, 32000)
                master = {"waveform": waveform, "sample_rate": 32000}
                if references is not None:
                    from .node_support import _packet
                    packet = _packet(references).edit_metadata(name=project, task="ref2va", prompt=prompt, seed=0)
                    if not any(r["role"] == "reference" and r["kind"] == "image" for r in packet.manifest["resources"]):
                        raise MMH3ResourceError("Studio reference library needs at least one identity image")
                else:
                    packet = MMH3Media.create(name=project, generation={"task": "ref2va", "prompt": prompt, "seed": 0})
                    packet = packet.put(image, kind="image", role="reference", order=0,
                        descriptor=descriptor_from_media_metadata("image", describe_media_payload(image, "image")),
                        extensions={"minimax_h3": {"reference": make_reference_contract(kind="image")}})
                packet, _ = packet.put_primary(master, kind="audio", descriptor=descriptor_from_media_metadata("audio", describe_media_payload(master, "audio")))
                packet, _ = save_archive(packet, directory / "source.mmh3")
                plan_json = plan_audio_master_timeline(packet, scene_seconds, context_seconds, boundary_mode=boundary_mode)
                settings_json = MMH3LongVideoAudioSyncSettings.execute(packet, plan_json, "lipsync", "[]", source_mode="image_reference", require_candidate_review=True)[0]
                ledger = create_execution_ledger(json.loads(plan_json), operation="long_video_lipsync", effective_settings=json.loads(settings_json))
                ledger["studio"] = {"default_scene_seconds": scene_seconds, "render": render}
                if shots:
                    ledger, _ = apply_shot_list(ledger, shot_list)
                studio.store(directory, ledger)
            if action in {"accept", "retake"}:
                ledger = studio.review_action(ledger, "accept" if action == "accept" else "reroll", candidate_id)
                studio.store(directory, ledger)
                return _result(ledger, project)
            if action == "assemble":
                active, failed, interrupted = _queue_state()
                ledger = studio.prepare_assembly(studio.recover(directory, ledger, output_root, active, failed | interrupted))
                studio.store(directory, ledger)
        return MMH3LongVideoStudioStep.execute(project, action == "assemble", manual=True)


class MMH3LongVideoStudioStep(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3LongVideoStudioStep", category=CATEGORY + "/Advanced", is_dev_only=True,
            inputs=[io.String.Input("project"), io.Boolean.Input("assemble", default=False)],
            outputs=[io.String.Output("ledger_json"), io.String.Output("path"), io.String.Output("status")],
            is_output_node=True, enable_expand=True)

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, project, assemble=False, manual=False):
        """Draft one scene and queue the next step first, so a failed scene does not stop the run.

        ``manual`` is set only by the Studio node; queued handoff steps leave it off.
        """
        from comfy_execution.graph_utils import GraphBuilder
        from .studio_handoff import claim_handoff, reserve_handoff, schedule_handoff
        output_root = folder_paths.get_output_directory()
        directory = studio.project_directory(output_root, project)
        graph = GraphBuilder()
        handoff = None
        with studio.lock_project(directory):
            ledger = studio.read(directory)
            if assemble:
                if ledger["studio"].get("final_path"):
                    return _result(ledger, project, ledger["studio"]["final_path"])
                nodes = studio.expand_api(graph, studio.assembly_workflow(ledger, project))
                finish = graph.node("MMH3LongVideoStudioComplete", project=project, packet=nodes["4"].out(0), path=nodes["4"].out(1), video=nodes["3"].out(0), lease_id="", job_id="")
            else:
                if not manual:
                    if not claim_handoff(ledger, _prompt_id()):
                        return _result(ledger, project, note="This queued Studio step was superseded; nothing to do.")
                    studio.store(directory, ledger)
                ledger, lease, note = studio.next_lease(directory, ledger, output_root, _prompt_id(), _queue_state(), manual=manual)
                if lease is None:
                    return _result(ledger, project, ledger["studio"].get("final_path", ""), note)
                nodes = studio.expand_api(graph, studio.job_workflow(ledger, lease))
                finish = graph.node("MMH3LongVideoStudioComplete", project=project, packet=nodes["20"].out(0), path=nodes["20"].out(1),
                    video=nodes["21"].out(0), lease_id=lease["lease_id"], job_id=lease["job_id"])
                # Queued behind this prompt: it settles this scene (even if it fails) and drafts the next one.
                handoff = reserve_handoff(ledger, lease["job_id"], lease["lease_id"], _client_id())
                studio.store(directory, ledger)
        if handoff:
            schedule_handoff(directory, project, handoff)
        return io.NodeOutput(finish.out(0), finish.out(1), finish.out(2), expand=graph.finalize())


class MMH3LongVideoStudioComplete(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3LongVideoStudioComplete", category=CATEGORY + "/Advanced", is_dev_only=True,
            inputs=[MMH3.Input("packet"), io.String.Input("path"), io.String.Input("project"),
                    io.String.Input("lease_id"), io.String.Input("job_id"), io.Video.Input("video", optional=True)],
            outputs=[io.String.Output("ledger_json"), io.String.Output("path"), io.String.Output("status")],
            is_output_node=True)

    @classmethod
    def execute(cls, packet, path, project, lease_id, job_id, video=None):
        directory = studio.project_directory(folder_paths.get_output_directory(), project)
        with studio.lock_project(directory):
            ledger = studio.read(directory)
            if job_id:
                ledger = studio.commit_saved(ledger, {"job_id": job_id, "lease_id": lease_id}, path)
                ledger["studio"].pop("submission", None)
            else:
                ledger["studio"]["final_path"] = str(path)
            # SaveVideo has already encoded this file; reuse it for browser preview.
            from pathlib import Path
            if video is not None:
                source = video.get_stream_source() if hasattr(video, "get_stream_source") else None
                if isinstance(source, str):
                    root = Path(folder_paths.get_output_directory()).resolve()
                    file = Path(source).resolve()
                    if file.is_relative_to(root):
                        relative = file.relative_to(root)
                        ledger["studio"].setdefault("previews", {})[str(path)] = {"filename": relative.name, "subfolder": relative.parent.as_posix(), "type": "output"}
            studio.store(directory, ledger)
        return _result(ledger, project, path)
