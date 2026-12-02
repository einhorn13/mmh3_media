from __future__ import annotations

import inspect
import json

from .node_support import CATEGORY, MMH3, _packet, io
from .errors import MMH3ResourceError
from .av_edit import apply_av_edit_policy, restore_av_protection
from .av_bridge import prepare_av_bridge, encode_av_bridge
from .scheduled_references import compile_scene_references


def require_joint_masks():
    import comfy.samplers
    source = inspect.getsource(comfy.samplers.CFGGuider)
    if "denoise_mask.is_nested" not in source or "pack_latents(denoise_masks)" not in source:
        raise MMH3ResourceError("This ComfyUI sampler does not expose the supported joint AV mask contract")


class MMH3AVEditPolicy(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3AVEditPolicy", display_name="MMH3 AV Edit Policy", category=CATEGORY + "/Continue",
            inputs=[MMH3.Input("packet"), io.Latent.Input("latent"),
                    io.Combo.Input("video_policy", options=["mask", "all", "preserve"], default="mask"),
                    io.Combo.Input("audio_policy", options=["preserve", "all", "intervals", "follow_video"], default="preserve", advanced=True,
                                   tooltip="Audio regeneration when Keep source audio is off: all, selected intervals, or follow the video mask."),
                    io.String.Input("audio_intervals_json", default="[]", multiline=True, advanced=True),
                    io.Mask.Input("video_mask", optional=True),
                    io.Boolean.Input("preserve_audio", display_name="Keep source audio", default=True, optional=True,
                                     tooltip="Protect all audio during editing. Off regenerates audio using the advanced audio policy.")],
            outputs=[MMH3.Output("packet"), io.Latent.Output("latent"), io.String.Output("info_json")])

    @classmethod
    def execute(cls, packet, latent, video_policy, audio_policy, audio_intervals_json, video_mask=None, preserve_audio=None):
        require_joint_masks()
        if preserve_audio is not None:
            audio_policy = "preserve" if preserve_audio else ("all" if audio_policy == "preserve" else audio_policy)
        out, report = apply_av_edit_policy(latent, video_policy=video_policy, audio_policy=audio_policy,
            video_mask=video_mask, audio_intervals=json.loads(audio_intervals_json))
        packet = _packet(packet).set_extension_value("minimax_h3", "av_edit_policy", report)
        if audio_policy != "preserve":
            packet = packet.set_extension_value("minimax_h3", "audio_preservation", {"enabled": False})
        return io.NodeOutput(packet, out, json.dumps(report, ensure_ascii=False, indent=2))


class MMH3AVProtectionRestore(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3AVProtectionRestore", display_name="MMH3 AV Protection Restore", category=CATEGORY + "/Continue",
            inputs=[io.Latent.Input("protected_source"), io.Latent.Input("sampled")],
            outputs=[io.Latent.Output("latent")])

    @classmethod
    def execute(cls, protected_source, sampled):
        return io.NodeOutput(restore_av_protection(protected_source, sampled))


class MMH3TwoClipAVBridge(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3TwoClipAVBridge", display_name="MMH3 Two-Clip AV Bridge",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            inputs=[MMH3.Input("packet_a"), MMH3.Input("packet_b"),
                    io.Vae.Input("video_vae"), io.Vae.Input("audio_vae"),
                    io.Int.Input("context_a", default=39, min=0, max=1000, tooltip="0 prepends new frames before clip B."),
                    io.Int.Input("context_b", default=39, min=1, max=1000),
                    io.Int.Input("gap_frames", default=46, min=1, max=3600),
                    io.Combo.Input("missing_audio", options=["error", "silence", "generate"], default="error"),
                    io.Boolean.Input("loop", default=False, optional=True,
                                     tooltip="Bridge the end of clip A back to its own start; clip B is ignored.")],
            outputs=[MMH3.Output("packet"), io.Latent.Output("latent"), io.String.Output("info_json"),
                     io.Int.Output("frames"), io.Int.Output("width"), io.Int.Output("height")])

    @classmethod
    def execute(cls, packet_a, packet_b, video_vae, audio_vae, context_a, context_b, gap_frames, missing_audio, loop=False):
        require_joint_masks()
        packets = [_packet(packet_a), _packet(packet_b)]
        videos, provenance = [], []
        from types import SimpleNamespace
        for packet in packets:
            descriptor = packet.get_primary("video")
            if descriptor is None:
                raise MMH3ResourceError("Both bridge packets need decoded primary video")
            video = packet.ref(descriptor["id"]).materialize()
            components = video.get_components()
            audio = packet.get_primary("audio")
            if audio is not None:
                selected = packet.ref(audio["id"]).materialize()
                values = SimpleNamespace(images=components.images, frame_rate=components.frame_rate, audio=selected)
                video = SimpleNamespace(get_components=lambda values=values: values)
            videos.append(video)
            provenance.append({"packet_id": packet.manifest["id"], "video_resource_id": descriptor["id"],
                               "video_content": packet.ref(descriptor["id"]).descriptor.get("content"),
                               "audio_resource_id": audio["id"] if audio else None,
                               "audio_content": packet.ref(audio["id"]).descriptor.get("content") if audio else None})
        if loop:
            # Both contexts come from clip A; the provenance names it for both sides.
            videos, provenance = [videos[0], None], [provenance[0], provenance[0]]
        prepared = prepare_av_bridge(*videos, context_a=context_a, context_b=context_b,
                                     gap_frames=gap_frames, missing_audio=missing_audio, loop=bool(loop))
        latent, report = encode_av_bridge(prepared, video_vae=video_vae, audio_vae=audio_vae)
        report["provenance"] = provenance
        from .core import MMH3Media
        height, width = prepared[0].shape[1:3]
        generation = {"prompt": packets[0].manifest.get("generation", {}).get("prompt", ""),
                      "seed": packets[0].manifest.get("generation", {}).get("seed", 0),
                      "width": width, "height": height, "frames": report["frames"], "fps": 24}
        name = {"loop": "AV Loop", "prepend": "AV Prepend"}.get(report["mode"], "Two-Clip AV Bridge")
        packet = MMH3Media.create(name=name, generation=generation)
        packet = packet.set_extension_value("minimax_h3", "av_bridge", report)
        return io.NodeOutput(packet, latent, json.dumps(report, ensure_ascii=False, indent=2), report["frames"], width, height)


class MMH3SceneReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3SceneReferences", display_name="MMH3 Scene References / Prompt Preview", category=CATEGORY + "/References",
            inputs=[MMH3.Input("packet"), io.String.Input("scene_id", default="scene_1"),
                    io.String.Input("prompt", default="", multiline=True, dynamic_prompts=False)],
            outputs=[MMH3.Output("packet"), io.String.Output("prompt"), io.String.Output("info_json")], is_output_node=True)

    @classmethod
    def execute(cls, packet, scene_id, prompt):
        from comfy_api.latest import ui
        out, compiled, report = compile_scene_references(_packet(packet), scene_id, prompt)
        return io.NodeOutput(out, compiled, json.dumps(report, ensure_ascii=False, indent=2), ui=ui.PreviewText(compiled))


class MMH3ReferenceAlias(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3ReferenceAlias", display_name="MMH3 Reference Alias", category=CATEGORY + "/References",
            inputs=[MMH3.Input("packet"), io.String.Input("resource_id", default="", force_input=True),
                    io.String.Input("alias", default="hero_face"),
                    io.String.Input("scenes_json", default='["scene_1"]', multiline=True)],
            outputs=[MMH3.Output("packet")])

    @classmethod
    def execute(cls, packet, resource_id, alias, scenes_json):
        from .scheduled_references import add_reference_alias
        return io.NodeOutput(add_reference_alias(_packet(packet), resource_id, alias, json.loads(scenes_json)))


class MMH3AVEditAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3AVEditAudio", display_name="MMH3 AV Edit Delivery Audio",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            inputs=[MMH3.Input("packet"), io.Audio.Input("decoded_audio"),
                    io.Combo.Input("delivery_policy", options=["original_when_preserved", "decoded_latent", "repair_interval"], default="original_when_preserved"),
                    io.Combo.Input("audio_fit", options=["cut", "stretch"], default="cut", optional=True,
                                   tooltip="cut trims excess and pads short tracks with silence; stretch fits the entire track without changing pitch."),
                    io.String.Input("audio_source", default="auto", optional=True, advanced=True,
                                    tooltip="auto, audio:0, video:0, or a resource ID. Multiple sources require an explicit choice.")],
            outputs=[io.Audio.Output("audio"), MMH3.Output("packet")])

    @classmethod
    def execute(cls, packet, decoded_audio, delivery_policy, audio_fit=None, audio_source="auto"):
        from .av_edit import select_edit_delivery_audio
        value = _packet(packet)
        policy = value.manifest.get("extensions", {}).get("minimax_h3", {}).get("av_edit_policy", {})
        if delivery_policy == "repair_interval":
            from .segment_repair import deliver_repaired_audio
            return io.NodeOutput(deliver_repaired_audio(value, decoded_audio, audio_source), value)
        if delivery_policy == "original_when_preserved" and policy.get("audio_policy") == "preserve" and audio_fit is not None:
            from .audio_preservation import prepare_audio_packet
            value, _ = prepare_audio_packet(value, policy["frames"], fit=audio_fit, source=audio_source)
            audio = value.ref(value.get_primary("audio")["id"]).materialize()
        else:
            audio = select_edit_delivery_audio(value, decoded_audio, delivery_policy=delivery_policy,
                                              audio_fit=audio_fit, audio_source=audio_source)
            if delivery_policy == "decoded_latent" or policy.get("audio_policy") != "preserve":
                value = value.set_extension_value("minimax_h3", "audio_preservation", {"enabled": False})
        return io.NodeOutput(audio, value)


class MMH3BridgeMiddle(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3BridgeMiddle", display_name="MMH3 Bridge Delivery",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description="Deliver a decoded bridge: the middle for Bridge two clips, source + middle for Loop, "
                        "middle + source for Prepend. Source PCM is kept exactly.",
            inputs=[io.Video.Input("video"), io.String.Input("bridge_info_json", default="{}", force_input=True),
                    MMH3.Input("packet", optional=True, tooltip="Result packet; it also stores the delivered video for Save."),
                    MMH3.Input("source", optional=True, tooltip="Loop and Prepend: the source clip (primary video and audio).")],
            outputs=[io.Video.Output("video"), MMH3.Output("packet")])

    @classmethod
    def execute(cls, video, bridge_info_json, packet=None, source=None):
        from types import SimpleNamespace
        from .av_bridge import deliver_bridge
        from .node_support import InputImpl, Types
        report = json.loads(bridge_info_json)
        clip = None
        if source is not None:
            value = _packet(source)
            descriptor = value.get_primary("video")
            if descriptor is None:
                raise MMH3ResourceError("Loop and Prepend need a source packet with decoded video")
            clip = value.ref(descriptor["id"]).materialize().get_components()
            audio = value.get_primary("audio")
            if audio is not None:
                # The bridge context used the packet's primary audio too.
                clip = SimpleNamespace(images=clip.images, frame_rate=clip.frame_rate, audio=value.ref(audio["id"]).materialize())
        images, audio, frame_rate = deliver_bridge(video.get_components(), report, clip)
        out = InputImpl.VideoFromComponents(Types.VideoComponents(images=images, audio=audio, frame_rate=frame_rate))
        result = None
        if packet is not None:
            # The packet keeps the bridge timeline as primary; the delivery is an extra video Save can bind.
            result = _packet(packet).put(out, kind="video", role="auxiliary", name=f"{report.get('mode', 'bridge')} delivery",
                                         tags=["bridge-delivery"])
        return io.NodeOutput(out, result)


class MMH3MaskTimeline(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3MaskTimeline", is_deprecated=True, display_name="MMH3 Mask Timeline", category=CATEGORY + "/Continue",
            description="Store a static mask or a tracked MASK batch with its FPS and source start, so every "
                        "segment and repeated context selects the mask shown at the same source instant.",
            inputs=[MMH3.Input("packet"), io.Mask.Input("mask"),
                    io.Combo.Input("mode", options=["tracked", "static"], default="tracked",
                                   tooltip="tracked: one mask per source frame at mask_fps. static: one mask for every frame."),
                    io.Float.Input("mask_fps", default=24.0, min=0.1, max=240.0, step=0.001,
                                   tooltip="Frame rate of the tracked MASK batch (for example the source video FPS)."),
                    io.Float.Input("source_start_seconds", default=0.0, min=0.0, max=86400.0, step=0.001,
                                   tooltip="Timeline instant of mask frame 0, on the same clock as Follow timeline references."),
                    io.String.Input("name", default="mask_track", advanced=True)],
            outputs=[MMH3.Output("packet"), io.String.Output("resource_id")])

    @classmethod
    def execute(cls, packet, mask, mode, mask_fps, source_start_seconds, name="mask_track"):
        from .mask_timeline import build_mask_timeline
        timeline = build_mask_timeline(mask, mode=mode, fps=float(mask_fps), source_start_seconds=float(source_start_seconds))
        out, rid = _packet(packet).put_with_id(mask, kind="mask", role="control", name=str(name or "mask_track"),
            extensions={"minimax_h3": {"mask_timeline": timeline.as_dict()}})
        return io.NodeOutput(out, rid)


class MMH3MaskForSegment(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3MaskForSegment", is_deprecated=True, display_name="MMH3 Mask For Segment", category=CATEGORY + "/Continue",
            description="Select the stored mask for this segment's source interval (never stretched) and size it "
                        "to the latent. Connect MASK to MMH3 AV Edit Policy; preview shows the effective mask.",
            inputs=[MMH3.Input("packet"),
                    io.Latent.Input("latent", optional=True,
                                    tooltip="H3 AV latent of the segment; sets frames and size. Without it, frames is used."),
                    io.Int.Input("frames", default=121, min=1, max=100000, optional=True),
                    io.Float.Input("segment_start_seconds", default=-1.0, min=-1.0, max=86400.0, step=0.001, optional=True,
                                   tooltip="-1 follows the packet AV timeline (continuations reuse the parent context interval)."),
                    io.String.Input("resource_id", default="", optional=True, advanced=True,
                                    tooltip="Mask resource; empty selects the last mask stored by MMH3 Mask Timeline.")],
            outputs=[io.Mask.Output("mask"), io.Image.Output("preview"), io.String.Output("info_json")])

    @classmethod
    def execute(cls, packet, latent=None, frames=121, segment_start_seconds=-1.0, resource_id=""):
        from .h3 import validate_h3_av_latent
        from .mask_timeline import mask_preview, mask_timeline_from_resource, segment_window, select_segment_mask
        value = _packet(packet)
        rid = str(resource_id or "").strip()
        if not rid:
            timed = [r for r in value.resources() if r["kind"] == "mask"
                     and (r.get("extensions") or {}).get("minimax_h3", {}).get("mask_timeline")]
            if not timed:
                raise MMH3ResourceError("Packet has no timed mask; add one with MMH3 Mask Timeline")
            rid = timed[-1]["id"]
        resource = value.get_by_id(rid)
        if resource is None or resource["kind"] != "mask":
            raise MMH3ResourceError(f"Mask resource {rid!r} was not found")
        height = width = None
        if latent is not None:
            info = validate_h3_av_latent(latent, strict_audio_length=True)
            if info.frames is None:
                raise MMH3ResourceError("Mask selection requires the H3 temporal grid")
            frames, height, width = info.frames, info.height, info.width
        start = None if segment_start_seconds is None or segment_start_seconds < 0 else float(segment_start_seconds)
        window = segment_window(value, int(frames), start)
        mask, report = select_segment_mask(value.ref(rid).materialize(), mask_timeline_from_resource(resource), window,
                                           height=height, width=width)
        report["resource_id"] = rid
        return io.NodeOutput(mask, mask_preview(mask), json.dumps(report, ensure_ascii=False, indent=2))


class MMH3RepairSegmentPlan(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3RepairSegmentPlan", display_name="MMH3 Repair Segment Plan", category=CATEGORY + "/Continue",
            description="Regenerate one time interval of an H3 clip while the rest stays protected. Shows the effective "
                        "boundaries after rounding to VAE frame groups before sampling. Sample the latent, then use "
                        "MMH3 AV Protection Restore and MMH3 Repair Compare.",
            inputs=[MMH3.Input("packet"), io.Latent.Input("latent"),
                    io.Combo.Input("mode", options=["replace", "masked", "seam"], default="replace",
                                   tooltip="replace: whole frames. masked: only the mask area. seam: a window centred on start_seconds."),
                    io.Float.Input("start_seconds", default=1.0, min=0.0, max=86400.0, step=0.001),
                    io.Float.Input("end_seconds", default=2.0, min=0.0, max=86400.0, step=0.001,
                                   tooltip="End of the interval (ignored in seam mode)."),
                    io.Combo.Input("audio", options=["preserve", "regenerate", "follow_video", "new_line"], default="preserve",
                                   tooltip="preserve: keep the source audio. regenerate: the repaired interval. follow_video: where "
                                           "video changes. new_line: put new_audio into the interval and redraw the picture "
                                           "(lips) to it; the source background inside the interval is replaced too."),
                    io.Int.Input("seam_width_frames", default=16, min=2, max=1000, advanced=True),
                    io.Mask.Input("mask", optional=True, tooltip="Masked mode: [H,W], [interval,H,W] or [frames,H,W]."),
                    io.Int.Input("prompt_line", default=0, min=0, max=100, optional=True,
                                 tooltip="0 uses start/end seconds. N uses the time code of the N-th timed quoted line "
                                         'of the packet prompt, for example [2.0-3.5s] "new words".'),
                    io.Audio.Input("new_audio", optional=True, tooltip="Audio new_line: the recording of the new line."),
                    io.Combo.Input("line_fit", options=["cut", "stretch"], default="cut", optional=True, advanced=True,
                                   tooltip="cut keeps the recording's speed (trims a longer one, pads a shorter one with "
                                           "silence); stretch fits the whole recording to the interval, keeping pitch."),
                    io.Vae.Input("audio_vae", optional=True, tooltip="Audio new_line: encodes the line into the latent.")],
            outputs=[MMH3.Output("packet"), io.Latent.Output("latent"), io.String.Output("repair_info_json")],
            is_output_node=True)

    @classmethod
    def execute(cls, packet, latent, mode, start_seconds, end_seconds, audio, seam_width_frames=16, mask=None,
                prompt_line=0, new_audio=None, line_fit="cut", audio_vae=None):
        from comfy_api.latest import ui
        from .segment_repair import apply_new_line, plan_segment_repair, repair_summary
        require_joint_masks()
        value = _packet(packet)
        out, report = plan_segment_repair(latent, mode=mode, start_seconds=float(start_seconds),
            end_seconds=float(end_seconds), seam_width_frames=int(seam_width_frames), audio=audio, mask=mask,
            prompt=value.manifest.get("generation", {}).get("prompt", ""), prompt_line=int(prompt_line), line_fit=line_fit)
        if audio == "new_line":
            value, out, report = apply_new_line(value, out, report, new_audio, audio_vae)
        value = value.set_extension_value("minimax_h3", "av_edit_policy", report["av_edit"])
        value = value.set_extension_value("minimax_h3", "segment_repair", {k: v for k, v in report.items() if k != "av_edit"})
        if audio != "preserve":
            value = value.set_extension_value("minimax_h3", "audio_preservation", {"enabled": False})
        return io.NodeOutput(value, out, json.dumps(report, ensure_ascii=False, indent=2),
                             ui=ui.PreviewText(repair_summary(report)))


class MMH3RepairCompare(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3RepairCompare", is_deprecated=True, display_name="MMH3 Repair Compare", category=CATEGORY + "/Continue",
            description="Side-by-side original | repaired frames and seam metrics, to check both seams before accepting.",
            inputs=[io.Image.Input("original"), io.Image.Input("repaired"),
                    io.String.Input("repair_info_json", default="{}", force_input=True)],
            outputs=[io.Image.Output("comparison"), io.String.Output("metrics_json")], is_output_node=True)

    @classmethod
    def execute(cls, original, repaired, repair_info_json):
        from comfy_api.latest import ui
        from .segment_repair import compare_repair
        try:
            report = json.loads(repair_info_json or "{}")
        except json.JSONDecodeError as exc:
            raise MMH3ResourceError(f"repair_info_json is invalid: {exc}") from exc
        comparison, metrics = compare_repair(original, repaired, report)
        seams = ", ".join(f"{s['seconds']:.2f}s x{s['ratio']}" for s in metrics["seams"]) or "none"
        text = f"Seam jump vs. source motion: {seams}; protected drift {metrics['protected_mean_abs_diff']:.4f}"
        return io.NodeOutput(comparison, json.dumps(metrics, ensure_ascii=False, indent=2), ui=ui.PreviewText(text))
