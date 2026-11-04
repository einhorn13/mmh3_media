"""MMH3_MEDIA public package surface.

Exports resolve lazily on first attribute access, so ``import mmh3_media.core`` (or
any single submodule) no longer imports control, upscale, automation and
optimization code. ``from mmh3_media import X`` keeps working for every name below.
"""
from __future__ import annotations

import importlib
from typing import Any

# owning submodule -> names it exports under the same name
_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "core": (
        "MMH3Media",
    ),
    "resource_ref": (
        "MMH3ResourceRef",
    ),
    "h3_contract": (
        "H3_LATENT_CONTRACT_VERSION", "build_h3_latent_contract",
        "h3_latent_contract_from_resource", "stale_h3_geometry_contract",
        "validate_h3_continuation_compatibility", "validate_h3_geometry_state",
        "validate_h3_latent_contract", "validate_h3_refine_compatibility",
    ),
    "resource_model": (
        "CORE_RESOURCE_KINDS", "CORE_RESOURCE_ROLES", "make_resource_descriptor", "normalize_tags",
        "validate_resource_descriptor",
    ),
    "representations": (
        "PACKET_TARGET", "REPRESENTATION_KINDS", "MAX_REPRESENTATION_BYTES",
        "make_representation_record", "representation_is_fresh",
    ),
    "archive": (
        "load_archive", "save_archive", "get_resource_payload",
    ),
    "resolution": (
        "ResolvedMMH3Inputs", "ResolvedReferenceSet", "resolve_packet", "resolve_reference_set",
    ),
    "reference_management": (
        "ReferenceConfigurationResult", "configure_reference",
    ),
    "reference_cost": (
        "ReferenceCostReport", "estimate_reference_cost",
    ),
    "reference_cache": (
        "ReferenceCacheLookup", "ReferenceCacheSpec", "build_reference_cache_spec",
        "compare_reference_cache_latents", "lookup_reference_cache",
    ),
    "preflight": (
        "PREFLIGHT_OPERATIONS", "PreflightDiagnostic", "PreflightReport", "preflight_packet",
    ),
    "generation_contract": (
        "H3_CONTINUATION_FAMILIES", "GenerationModelContract", "infer_h3_model_family",
        "resolve_h3_continuation_family", "validate_generation_model_family",
    ),
    "continuation": (
        "H3ContinuationPlan", "H3ContinuationResult", "build_h3_continuation_handover",
        "build_h3_target_from_prefix", "exact_h3_av_handover_boundaries",
    ),
    "decoded_continuation": (
        "DecodedContinuationPlan", "DecodedContinuationResult", "PreparedDecodedPrefix",
        "encode_decoded_prefix", "prepare_decoded_prefix",
    ),
    "chain": (
        "ChainCommitResult", "ChainValidation", "RerollSourceValidation", "commit_chain_segment",
        "start_chain", "validate_chain", "validate_reroll_source",
    ),
    "stitch": (
        "DecodedSegment", "StitchCompatibility", "StitchPlan", "StitchResult",
        "inspect_stitch_packet", "inspect_stitch_packets", "materialize_decoded_segment",
        "pcm_boundary", "stitch_decoded_segments",
    ),
    "latent_stitch": (
        "H3LatentStitchCompatibility", "H3LatentStitchPlan", "H3LatentStitchResult",
        "inspect_h3_latent_stitch_packets", "stitch_h3_continuation_latents",
    ),
    "streaming_stitch": (
        "StreamingSegment", "StreamingStitchResult", "StreamingStitchedVideo",
        "build_streaming_stitch", "iter_stitched_rgb_frames", "materialize_streaming_segment",
    ),
    "lora_reapply": (
        "LoRAReapplyDiagnostic", "LoRAReapplyExpansion", "LoRAReapplyPlan",
        "build_high_sigma_lora_plan", "build_lora_reapply_expansion",
    ),
    "latent_upscale": (
        "UPSCALE_GEOMETRY_MODES", "LatentUpscalePlan", "LatentUpscaleProcessReport",
        "PreparedLatentUpscale", "build_latent_upscale_process_report",
        "plan_latent_upscale_geometry", "prepare_decoded_packet_latent_upscale",
        "prepare_packet_latent_upscale",
    ),
    "latent_upscale_refine": (
        "LatentStitchUpscaleTarget", "LatentUpscaleRefineSampling",
        "build_latent_stitch_upscale_target", "build_latent_upscale_refine_sampling",
        "build_latent_upscale_refine_target",
    ),
    "spatial_tiles": (
        "TILE_BLEND_MODES", "TILE_CONTEXT_SOURCES", "TILE_MASK_RESIZE_MODES", "TILE_OVERLAP_MODES",
        "TILE_TRAVERSALS", "SpatialTile", "SpatialTilePlan", "SpatialTileRunResult", "TileRect",
        "plan_spatial_tiles", "prepare_spatial_region_mask", "run_masked_spatial_video_tiles",
        "run_spatial_video_tiles", "validate_masked_spatial_tile_run_report",
        "validate_spatial_tile_plan_report", "validate_spatial_tile_run_report",
    ),
    "h3_tile_refine": (
        "NATIVE_H3_TILE_CONTRACT", "NativeH3TileRefineResult", "run_native_h3_tile_refine",
        "validate_native_h3_tile_refine_report",
    ),
    "tile_backend": (
        "TILE_BACKEND_OVERLAP_MODES", "TileBackendFinalizeResult",
        "finalize_external_tile_latents", "finalize_external_tile_video",
        "tile_backend_fingerprint_from_preflight", "validate_external_tile_finalize_report",
    ),
    "control_contract": (
        "H3_CONTROL_ALGORITHMS", "H3_CONTROL_ALGORITHM_CONTEXTS", "H3_CONTROL_AUTO_PREFERENCES",
        "H3_CONTROL_CONTEXT_ALGORITHMS", "H3_CONTROLNET_ALGORITHMS", "H3_CONTROL_KINDS",
        "H3_CONTROL_KIND_OPTIONS", "H3_CONTROL_RESOURCE_ROLES", "H3_CONTROL_TEMPORAL_POLICIES",
        "ControlAlgorithmResolution", "ControlDiagnostic", "ControlPreprocessor",
        "ControlProviderProvenance", "H3ControlConfiguration", "build_control_configuration",
        "control_configuration_from_dict", "get_control_configuration",
        "resolve_control_algorithm", "set_control_configuration",
    ),
    "control_preflight": (
        "CONTROLNET_LOADER_NODE_ID", "H3_CONTROL_APPLY_NODE_ID", "H3ControlCapabilityReport",
        "RuntimeNodeContract", "parse_controlnet_loader_contract",
        "parse_h3_control_apply_contract", "preflight_h3_control",
    ),
    "control_provider": (
        "H3ControlApplyPlan", "H3ControlExpansion", "H3ControlProviderAdapter",
        "MaterializedControlVideo", "align_control_timeline", "bind_control_capability",
        "build_control_apply_plan", "build_control_pass_through_info",
        "build_h3_control_expansion", "control_provider_for_algorithm",
        "materialize_control_video", "normalize_control_apply_process_info",
        "prepare_control_inputs", "validate_masked_edit_inputs",
    ),
    "control_tiles": (
        "H3_CONTROL_TILE_CONTRACT", "H3TileControlInputs", "apply_control_to_conditioning",
        "build_tiled_control_process_info", "clone_guider_with_conditioning",
        "crop_control_inputs_for_tile",
    ),
    "sampling_presets": (
        "CUSTOM_PROFILE", "PROFILE_PRESETS", "SAMPLING_PRESET_CONTRACT", "SAMPLING_PROFILES",
        "STANDARD_PROFILE", "TURBO_4_PROFILE", "TURBO_8_PROFILE", "TURBO_RECIPES",
        "SamplingPreset", "build_sampling_preset",
    ),
    "model_optimizations": (
        "ATTENTION_MODES", "FP16_ACCUMULATION_MODES", "MODEL_OPTIMIZATION_CONTRACT",
        "ModelOptimizationExpansion", "ModelOptimizationPlan",
        "build_model_optimization_expansion", "build_model_optimization_plan",
    ),
    "generation_settings": (
        "GenerationSettings", "adapt_h3_canvas", "build_generation_settings",
    ),
    "automation": (
        "ChunkExecutionSelection", "ChunkPlan", "VIDEO_SUFFIXES",
        "append_h3_audio_interactive_try", "finalize_h3_audio_interactive_plan",
        "plan_batch_inputs", "plan_h3_audio_interactive_sequence", "plan_h3_audio_timeline_chunks",
        "plan_long_video_chunks", "resolve_chunk_execution",
    ),
    "automation_batch_stitch": (
        "BATCH_STITCH_CONTRACT", "BatchStitchPreparation", "inspect_batch_stitch_plan",
        "prepare_batch_stitch",
    ),
    "raw_video_import": (
        "ConformSettings", "RawImportResult", "RawVideoProbe", "import_raw_video",
        "normalize_batch_plan", "probe_raw_video",
    ),
    "automation_adapters": (
        "AudioTimelineChunkExpansion", "VideoChunkExpansion",
        "build_audio_timeline_chunk_expansion", "build_video_chunk_expansion",
        "trim_audio_samples", "trim_audio_samples_padded",
    ),
    "automation_estimate": (
        "PREQUEUE_ESTIMATE_CONTRACT", "build_prequeue_estimate", "prequeue_summary",
    ),
    "automation_assembly": (
        "ChunkAssemblyResult", "assemble_chunk_packets", "load_immutable_lipsync_audio",
    ),
    "automation_upscale": (
        "build_long_video_upscale_settings", "validate_upscale_chunk_artifact",
    ),
    "automation_lipsync": (
        "build_h3_audio_sync_chunk_proof", "build_long_video_audio_sync_settings",
        "extend_long_video_audio_sync_settings", "update_audio_delivery_policy",
        "validate_lipsync_chunk_proof",
    ),
    "automation_execution": (
        "EXECUTION_CONTRACT", "JOB_STATES", "accept_execution_candidate",
        "acquire_next_execution_job", "append_interactive_audio_try", "build_chunk_assembly_map",
        "commit_execution_artifact", "commit_execution_candidate", "create_execution_ledger",
        "deterministic_artifact_prefix", "finalize_interactive_audio_sequence",
        "load_execution_ledger", "save_execution_ledger", "set_execution_audio_delivery_policy",
        "select_resume_jobs", "transition_execution_job",
    ),
}

# public name -> (owning submodule, attribute) for exports renamed on re-export
_RENAMED_EXPORTS: dict[str, tuple[str, str]] = {
    "LIPSYNC_PROOF_CONTRACT": ("automation_lipsync", "PROOF_CONTRACT"),
    "LIPSYNC_SETTINGS_CONTRACT": ("automation_lipsync", "SETTINGS_CONTRACT"),
}

_EXPORTS: dict[str, tuple[str, str]] = {
    name: (module, name) for module, names in _MODULE_EXPORTS.items() for name in names
}
_EXPORTS.update(_RENAMED_EXPORTS)

__all__ = [
    "MMH3Media", "MMH3ResourceRef", "H3_LATENT_CONTRACT_VERSION", "build_h3_latent_contract",
    "h3_latent_contract_from_resource", "stale_h3_geometry_contract",
    "validate_h3_continuation_compatibility", "validate_h3_geometry_state",
    "validate_h3_latent_contract", "validate_h3_refine_compatibility", "CORE_RESOURCE_KINDS",
    "CORE_RESOURCE_ROLES", "make_resource_descriptor", "normalize_tags",
    "validate_resource_descriptor", "PACKET_TARGET", "REPRESENTATION_KINDS",
    "MAX_REPRESENTATION_BYTES", "make_representation_record", "representation_is_fresh",
    "H3_CONTROL_ALGORITHMS", "H3_CONTROL_ALGORITHM_CONTEXTS", "H3_CONTROL_AUTO_PREFERENCES",
    "H3_CONTROL_CONTEXT_ALGORITHMS", "H3_CONTROLNET_ALGORITHMS", "H3_CONTROL_KINDS",
    "H3_CONTROL_KIND_OPTIONS", "H3_CONTROL_RESOURCE_ROLES", "H3_CONTROL_TEMPORAL_POLICIES",
    "CONTROLNET_LOADER_NODE_ID", "H3_CONTROL_APPLY_NODE_ID", "ControlDiagnostic",
    "ControlAlgorithmResolution", "ControlPreprocessor", "ControlProviderProvenance",
    "H3ControlConfiguration", "H3ControlCapabilityReport", "RuntimeNodeContract",
    "H3ControlApplyPlan", "H3ControlExpansion", "H3ControlProviderAdapter",
    "MaterializedControlVideo", "H3TileControlInputs", "H3_CONTROL_TILE_CONTRACT",
    "GenerationModelContract", "H3_CONTINUATION_FAMILIES", "H3ContinuationPlan",
    "H3ContinuationResult", "DecodedContinuationPlan", "DecodedContinuationResult",
    "PreparedDecodedPrefix", "ChainCommitResult", "ChainValidation", "RerollSourceValidation",
    "DecodedSegment", "StitchCompatibility", "StitchPlan", "StitchResult",
    "H3LatentStitchCompatibility", "H3LatentStitchPlan", "H3LatentStitchResult",
    "StreamingSegment", "StreamingStitchResult", "StreamingStitchedVideo", "LoRAReapplyDiagnostic",
    "LoRAReapplyExpansion", "LoRAReapplyPlan", "LatentStitchUpscaleTarget", "LatentUpscalePlan",
    "LatentUpscaleProcessReport", "LatentUpscaleRefineSampling", "PreparedLatentUpscale",
    "UPSCALE_GEOMETRY_MODES", "TILE_BLEND_MODES", "TILE_CONTEXT_SOURCES", "TILE_MASK_RESIZE_MODES",
    "TILE_OVERLAP_MODES", "TILE_TRAVERSALS", "TILE_BACKEND_OVERLAP_MODES", "TileRect",
    "SpatialTile", "SpatialTilePlan", "SpatialTileRunResult", "TileBackendFinalizeResult",
    "NativeH3TileRefineResult", "NATIVE_H3_TILE_CONTRACT", "ReferenceConfigurationResult",
    "ReferenceCostReport", "ReferenceCacheLookup", "ReferenceCacheSpec", "PREFLIGHT_OPERATIONS",
    "PreflightDiagnostic", "PreflightReport", "ResolvedMMH3Inputs", "ResolvedReferenceSet",
    "configure_reference", "build_reference_cache_spec", "build_h3_continuation_handover",
    "build_h3_target_from_prefix", "build_streaming_stitch", "build_high_sigma_lora_plan",
    "build_lora_reapply_expansion", "plan_latent_upscale_geometry", "plan_spatial_tiles",
    "prepare_spatial_region_mask", "run_masked_spatial_video_tiles",
    "validate_masked_spatial_tile_run_report", "run_spatial_video_tiles",
    "run_native_h3_tile_refine", "validate_native_h3_tile_refine_report",
    "finalize_external_tile_video", "finalize_external_tile_latents",
    "tile_backend_fingerprint_from_preflight", "validate_external_tile_finalize_report",
    "validate_spatial_tile_plan_report", "validate_spatial_tile_run_report",
    "prepare_packet_latent_upscale", "prepare_decoded_packet_latent_upscale",
    "build_latent_stitch_upscale_target", "build_latent_upscale_process_report",
    "build_latent_upscale_refine_sampling", "build_latent_upscale_refine_target",
    "encode_decoded_prefix", "commit_chain_segment", "compare_reference_cache_latents",
    "estimate_reference_cost", "exact_h3_av_handover_boundaries", "lookup_reference_cache",
    "inspect_stitch_packets", "inspect_h3_latent_stitch_packets", "stitch_h3_continuation_latents",
    "inspect_stitch_packet", "materialize_decoded_segment", "materialize_streaming_segment",
    "pcm_boundary", "infer_h3_model_family", "resolve_h3_continuation_family", "preflight_packet",
    "prepare_decoded_prefix", "get_resource_payload", "load_archive", "resolve_packet",
    "resolve_reference_set", "save_archive", "start_chain", "stitch_decoded_segments",
    "iter_stitched_rgb_frames", "validate_chain", "validate_reroll_source",
    "validate_generation_model_family", "build_control_configuration",
    "control_configuration_from_dict", "get_control_configuration", "set_control_configuration",
    "resolve_control_algorithm", "parse_controlnet_loader_contract",
    "parse_h3_control_apply_contract", "preflight_h3_control", "align_control_timeline",
    "bind_control_capability", "build_control_apply_plan", "build_control_pass_through_info",
    "build_h3_control_expansion", "control_provider_for_algorithm", "prepare_control_inputs",
    "normalize_control_apply_process_info", "materialize_control_video",
    "validate_masked_edit_inputs", "crop_control_inputs_for_tile", "apply_control_to_conditioning",
    "clone_guider_with_conditioning", "build_tiled_control_process_info", "ATTENTION_MODES",
    "CUSTOM_PROFILE", "FP16_ACCUMULATION_MODES", "MODEL_OPTIMIZATION_CONTRACT", "PROFILE_PRESETS",
    "SAMPLING_PRESET_CONTRACT", "SAMPLING_PROFILES", "STANDARD_PROFILE", "TURBO_4_PROFILE",
    "TURBO_8_PROFILE", "TURBO_RECIPES", "ModelOptimizationExpansion", "ModelOptimizationPlan",
    "SamplingPreset", "build_model_optimization_expansion", "build_model_optimization_plan",
    "build_sampling_preset", "GenerationSettings", "adapt_h3_canvas", "build_generation_settings",
    "ChunkPlan", "ChunkExecutionSelection", "AudioTimelineChunkExpansion", "VideoChunkExpansion",
    "ChunkAssemblyResult", "VIDEO_SUFFIXES", "RawVideoProbe", "ConformSettings", "RawImportResult",
    "probe_raw_video", "import_raw_video", "normalize_batch_plan", "BATCH_STITCH_CONTRACT",
    "BatchStitchPreparation", "prepare_batch_stitch", "plan_batch_inputs",
    "plan_h3_audio_timeline_chunks", "plan_h3_audio_interactive_sequence",
    "append_h3_audio_interactive_try", "finalize_h3_audio_interactive_plan",
    "plan_long_video_chunks", "PREQUEUE_ESTIMATE_CONTRACT", "build_prequeue_estimate",
    "prequeue_summary", "inspect_batch_stitch_plan", "resolve_chunk_execution",
    "build_audio_timeline_chunk_expansion", "build_video_chunk_expansion", "trim_audio_samples",
    "trim_audio_samples_padded", "assemble_chunk_packets", "load_immutable_lipsync_audio",
    "build_long_video_upscale_settings", "validate_upscale_chunk_artifact",
    "LIPSYNC_PROOF_CONTRACT", "LIPSYNC_SETTINGS_CONTRACT", "validate_lipsync_chunk_proof",
    "extend_long_video_audio_sync_settings", "update_audio_delivery_policy", "EXECUTION_CONTRACT",
    "JOB_STATES", "build_chunk_assembly_map", "acquire_next_execution_job",
    "accept_execution_candidate", "append_interactive_audio_try", "commit_execution_artifact",
    "commit_execution_candidate", "create_execution_ledger", "deterministic_artifact_prefix",
    "finalize_interactive_audio_sequence", "load_execution_ledger", "save_execution_ledger",
    "set_execution_audio_delivery_policy", "select_resume_jobs", "transition_execution_job",
]


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(importlib.import_module(f".{module_name}", __name__), attribute)
    globals()[name] = value  # cache: later lookups bypass __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
