from __future__ import annotations

import importlib
import logging

from .node_support import ComfyExtension, io, override


LOGGER = logging.getLogger(__name__)

# Explicit registry: owning ``nodes_*`` module -> node classes it registers.
# Literal data so offline tools/tests can read it with ``ast.literal_eval``.
# Preserve node IDs even when a node is absent from the example workflows.
NODE_MODULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nodes_motion_transfer", ("MMH3MotionTransfer", "MMH3MotionCanvas", "MMH3MotionDelivery")),
    ("nodes_processing", ("MMH3ProcessingPlan",)),
    ("nodes_f01", (
        "MMH3H3Engine", "MMH3F01Generate", "MMH3F01Save", "MMH3F02Continue", "MMH3H3Edit",
        "MMH3H3Control", "MMH3H3Redecode", "MMH3H3CacheSettings", "MMH3H3LatentCheckpoint",
    )),
    ("nodes_workflow", (
        "MMH3KeyframePrepare",
        "MMH3PacketKeyframes", "MMH3ReferenceCards", "MMH3H3Refine", "MMH3RefineMaskRestore",
    )),
    ("nodes_audio_preservation", (
        "MMH3H3AudioPreservationPrepare", "MMH3H3AudioPreservationFinish",
        "MMH3H3AudioContinuationPrepare",
    )),
    ("nodes_long_video_ui", (
        "MMH3LongVideoStudio", "MMH3LongVideoStudioStep", "MMH3LongVideoStudioComplete",
    )),
    ("nodes_h3", (
        "MMH3H3AudioVAE", "MMH3H3AVSeparate", "MMH3H3AVCombine", "MMH3H3ContinuationHandover", "MMH3H3ContinuationGuide",
        "MMH3H3DecodedContinuation",
    )),
    ("nodes_editing", (
        "MMH3AVEditPolicy", "MMH3AVProtectionRestore", "MMH3TwoClipAVBridge",
        "MMH3SceneReferences", "MMH3ReferenceAlias",
        "MMH3AVEditAudio", "MMH3BridgeMiddle",
        "MMH3MaskTimeline", "MMH3MaskForSegment", "MMH3RepairSegmentPlan", "MMH3RepairCompare",
    )),
    ("nodes_packet", (
        "MMH3Create", "MMH3Load", "MMH3Save", "MMH3AddReference", "MMH3Put", "MMH3Remove", "MMH3Metadata", "MMH3H3RefineLoRAs",
    )),
    ("nodes_inspection", (
        "MMH3Preflight",
    )),
    ("nodes_references", (
        "MMH3ReferenceConfigure", "MMH3VideoReferenceSettings", "MMH3ReferenceReport",
        )),
    ("nodes_conditioning", (
        "MMH3H3VideoReference", "MMH3H3ReferenceImageResize", "MMH3H3AutoCondition",
        "MMH3H3ContinuationCondition", "MMH3PackH3Result",
    )),
    ("nodes_settings", (
        "MMH3H3GenerationSettings", "MMH3H3ReferenceImageSettings",
    )),
    ("nodes_batch", (
        "MMH3BatchInputPlan", "MMH3BatchPreQueueEstimate", "MMH3BatchNormalizeImport",
    )),
    ("nodes_automation", (
        "MMH3InteractiveAudioTimelinePlan", "MMH3LongVideoChunkPlan", "MMH3LongVideoAudioSyncSettings",
        "MMH3H3AudioSyncProof", "MMH3AutomationAudioChunk", "MMH3AutomationVideoChunk",
        "MMH3TrimAudioSamples", "MMH3TrimAudioSamplesPadded",
    )),
    ("nodes_automation_ledger", (
        "MMH3AutomationLedger", "MMH3AutomationCheckpoint", "MMH3AutomationAssemblyGate",
        "MMH3AutomationAssembleChunks",
    )),
    ("nodes_conditioning_reuse", (
        "MMH3H3ReuseConditioning", "MMH3H3RememberConditioning",
    )),
    ("nodes_control", (
        "MMH3InpaintPrepare", "MMH3ControlVideo", "MMH3H3FunControl",
    )),
    ("nodes_reframe", ("MMH3H3Reframe",)),
    ("nodes_chain", (
        "MMH3VideoStitch", "MMH3H3LatentStitch", "MMH3Unpack",
    )),
    ("nodes_segments", (
        "MMH3H3SegmentPrepare", "MMH3SegmentReview",
    )),
    ("nodes_delivery", (
        "MMH3H3DecoderInfo", "MMH3VideoUpscale", "MMH3SaveVideo", "MMH3H3VideoDecode", "MMH3H3DecodeVideo",
        "MMH3CreateVideo",
    )),
    ("nodes_stitch_upscale", (
        "MMH3H3StitchUpscale", "MMH3H3StitchUpscaleAudio", "MMH3H3UpscaleAVRestore",
    )),
    ("nodes_utility", (
        "MMH3Export", "MMH3Compare", "MMH3Preview", "MMH3Get",
    )),
    ("nodes_upscale", (
        "MMH3H3LearnedUpscale", "MMH3H3LatentUpscalePrepare", "MMH3H3LatentUpscaleTarget", "MMH3H3LatentStitchUpscaleTarget",
        "MMH3H3UpscaleRefineSampling", "MMH3H3LatentUpscaleReport", "MMH3H3NativeTileRefine",
        )),
    ("nodes_upscale_pipeline", (
        "MMH3H3UpscaleSettings", "MMH3H3UpscalePreflight", "MMH3H3RefineScheduler",
        "MMH3H3UpscaleAudio",
    )),
    ("nodes_optimization", (
        "MMH3H3SLAApply", "MMH3H3VDNApply", "MMH3FastH3V2Model", "MMH3FastH3OmniRefModel", "MMH3H3TurboLoRAs",
        "MMH3H3SamplingPreset", "MMH3H3Scheduler", "MMH3H3SageAttentionPatch",
        "MMH3H3OptimizationRecord", "MMH3H3ModelOptimizations", "MMH3H3FP16AccumulationPatch",
    )),
)


def registered_node_names() -> tuple[str, ...]:
    return tuple(name for _, names in NODE_MODULES for name in names)


def load_registered_nodes() -> list[type[io.ComfyNode]]:
    """Import each owning module independently.

    A broken optional module costs only its own nodes; the error is logged with the
    module name instead of disabling the whole package.
    """
    nodes: list[type[io.ComfyNode]] = []
    for module_name, class_names in NODE_MODULES:
        try:
            module = importlib.import_module(f".{module_name}", __package__)
        except Exception:
            LOGGER.exception(
                "MMH3: node module %s failed to import; %d nodes unavailable: %s",
                module_name, len(class_names), ", ".join(class_names),
            )
            continue
        for class_name in class_names:
            node = getattr(module, class_name, None)
            if node is None:
                LOGGER.error("MMH3: %s.%s is registered but not defined", module_name, class_name)
                continue
            nodes.append(node)
    return nodes


_routes_registered = False


def register_routes() -> None:
    """Attach MMH3 HTTP routes to the ComfyUI server once per process."""
    global _routes_registered
    if _routes_registered:
        return
    import folder_paths  # type: ignore
    from execution import PromptExecutor  # type: ignore
    from server import PromptServer  # type: ignore

    from .routes_files import register_file_routes
    from .routes_presets import register_preset_routes
    from .routes_project import register_project_routes
    from .routes_runner import register_runner_routes
    from .routes_validation import register_validation_execution, register_validation_routes

    server = PromptServer.instance
    routes = server.routes
    register_project_routes(routes, folder_paths.get_input_directory(), folder_paths.get_output_directory())
    register_file_routes(routes)
    register_preset_routes(routes)
    register_validation_routes(routes)
    register_runner_routes(routes, folder_paths.get_output_directory())
    register_validation_execution(server, PromptExecutor)
    _routes_registered = True


class MMH3Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        try:
            register_routes()
        except Exception:
            # The browser file/project panels lose their API; nodes stay usable.
            LOGGER.exception("MMH3: HTTP routes failed to register")
        return load_registered_nodes()
