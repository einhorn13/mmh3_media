"""Packet inspection and preflight diagnostics nodes."""
from __future__ import annotations

import logging

import hashlib
import json
from .node_support import CATEGORY, MMH3, _packet, folder_paths, io, ui
from .errors import MMH3ResourceError
from .generation_contract import H3_MODEL_FAMILIES
from .lora_provenance import get_generation_loras
from .preflight import PREFLIGHT_OPERATIONS, preflight_packet
from .resolution import MODES
from .runtime_contract import ADD_GUIDE_NODE_ID, TILE_GUIDER_NODE_ID

LOGGER = logging.getLogger(__name__)


class MMH3Preflight(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3Preflight", is_deprecated=True,
            display_name="MMH3 Preflight",
            category=CATEGORY + "/Advanced",
            description="F15 fail-closed preflight for packet geometry, H3 provenance, LoRAs and required runtime nodes. Does not load models.",
            inputs=[
                MMH3.Input("packet"),
                io.Combo.Input("operation", options=list(PREFLIGHT_OPERATIONS), default="generate"),
                io.Combo.Input("unknown_loras", options=["error", "allow"], default="error", advanced=True),
                io.Boolean.Input("verify_runtime_nodes", default=True, advanced=True),
                io.Boolean.Input("verify_lora_files", default=True, advanced=True),
                io.String.Input("required_nodes_json", default="[]", multiline=True, advanced=True),
                io.Combo.Input("generation_mode", options=list(MODES), default="auto", optional=True, advanced=True),
                io.Combo.Input("model_family", options=list(H3_MODEL_FAMILIES), default="auto", optional=True, advanced=True),
                io.String.Input("checkpoint_name", default="", optional=True, advanced=True),
                io.Boolean.Input("allow_experimental_model_family", default=False, optional=True, advanced=True),
            ],
            outputs=[io.Boolean.Output("ready"), io.String.Output("summary"), io.String.Output("info_json")],
            is_output_node=True,
        )

    @classmethod
    def execute(
        cls,
        packet,
        operation: str,
        unknown_loras: str,
        verify_runtime_nodes: bool,
        verify_lora_files: bool,
        required_nodes_json: str,
        generation_mode: str = "auto",
        model_family: str = "auto",
        checkpoint_name: str = "",
        allow_experimental_model_family: bool = False,
    ) -> io.NodeOutput:
        try:
            required_nodes = json.loads(required_nodes_json or "[]")
        except json.JSONDecodeError as exc:
            raise MMH3ResourceError(f"required_nodes_json is not valid JSON: {exc}") from exc
        if not isinstance(required_nodes, list) or not all(isinstance(item, str) for item in required_nodes):
            raise MMH3ResourceError("required_nodes_json must be a JSON array of node IDs")

        runtime_nodes = None
        runtime_contracts = None
        if verify_runtime_nodes:
            import nodes as comfy_nodes  # type: ignore
            mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {})
            runtime_nodes = tuple(mappings.keys())
            runtime_contracts = {}
            add_guide_class = mappings.get(ADD_GUIDE_NODE_ID)
            if add_guide_class is not None:
                try:
                    runtime_contracts[ADD_GUIDE_NODE_ID] = add_guide_class.GET_NODE_INFO_V1()
                except Exception:  # Foreign node schema; preflight reports it fail-closed.
                    LOGGER.debug("Could not inspect %s schema", ADD_GUIDE_NODE_ID, exc_info=True)
            tile_guider_class = mappings.get(TILE_GUIDER_NODE_ID)
            if tile_guider_class is not None:
                try:
                    runtime_contracts[TILE_GUIDER_NODE_ID] = {
                        "input": tile_guider_class.INPUT_TYPES(),
                        "output": list(tile_guider_class.RETURN_TYPES),
                    }
                except Exception:  # Foreign node schema; preflight reports it fail-closed.
                    LOGGER.debug("Could not inspect %s schema", TILE_GUIDER_NODE_ID, exc_info=True)

        packet = _packet(packet)
        inventory = None
        if verify_lora_files and operation == "high_sigma_refine":
            inventory = {}
            recorded = get_generation_loras(packet) or ()
            for name in folder_paths.get_filename_list("loras"):
                normalized = str(name).replace("\\", "/")
                full = folder_paths.get_full_path("loras", name)
                digest = None
                wanted = next((entry.get("sha256") for entry in recorded if entry["name"] == normalized), None)
                if full and wanted:
                    hasher = hashlib.sha256()
                    with open(full, "rb") as handle:
                        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                            hasher.update(chunk)
                    digest = hasher.hexdigest()
                inventory[normalized] = digest

        report = preflight_packet(
            packet,
            operation=operation,
            runtime_nodes=runtime_nodes,
            runtime_contracts=runtime_contracts,
            required_nodes=required_nodes,
            lora_inventory=inventory,
            allow_unknown_loras=unknown_loras == "allow",
            generation_mode=generation_mode,
            model_family=model_family,
            checkpoint_name=checkpoint_name,
            allow_experimental_model_family=allow_experimental_model_family,
        )
        return io.NodeOutput(report.ready, report.summary(), json.dumps(report.to_dict(), ensure_ascii=False, indent=2), ui=ui.PreviewText(report.summary()))
