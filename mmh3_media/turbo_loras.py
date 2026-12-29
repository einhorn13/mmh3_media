"""Explicit Turbo adapter selection shared by sampling and source refinement."""
import json
import math

from .errors import MMH3ResourceError


def build_lora_selection(mode, entries_json="[]"):
    """Serialize the ordered editor list into the sampling wire contract."""
    try:
        entries = json.loads(entries_json)
    except (TypeError, ValueError) as exc:
        raise MMH3ResourceError("Invalid Load LoRAs list") from exc
    if not isinstance(entries, list) or any(not isinstance(e, dict) for e in entries):
        raise MMH3ResourceError("Load LoRAs requires an ordered list of entries")
    selected = []
    for entry in entries:
        name = entry.get('name')
        if not isinstance(name, str) or not name.strip():
            raise MMH3ResourceError('Select a LoRA filename')
        if name == 'None':
            continue  # Empty editor rows are not adapters.
        selected.append(dict(name=name, strength=entry.get('strength', 1.0)))
    config = json.dumps(dict(version=1, mode=mode, loras=selected))
    parse_turbo_loras(config)
    return config


def _turbo_config(text, *, mode_only=False):
    if text is None or (isinstance(text, str) and not text.strip()):
        return {"mode": "auto"}
    try:
        config = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise MMH3ResourceError("Invalid Turbo LoRA configuration JSON") from exc
    # Auto can inspect a mode-only hint. An actual adapter stack requires the versioned wire format.
    if not isinstance(config, dict):
        raise MMH3ResourceError("Unsupported Turbo LoRA configuration")
    if ("version" in config or not mode_only) and (type(config.get("version")) is not int or config["version"] != 1):
        raise MMH3ResourceError("Unsupported Turbo LoRA configuration")
    if config.get("mode") not in ("auto", "custom", "extension", "disabled"):
        raise MMH3ResourceError("Turbo LoRA mode must be auto, custom, extension or disabled")
    return config


def turbo_lora_mode(text):
    return _turbo_config(text, mode_only=True)["mode"]


def parse_turbo_loras(text):
    config = _turbo_config(text)
    mode = config["mode"]
    if mode == "auto":
        return None
    if mode == "disabled":
        return []
    if not isinstance(config.get("loras"), list):
        raise MMH3ResourceError("Turbo LoRAs must be an ordered list")
    result, names = [], set()
    for item in config["loras"]:
        if not isinstance(item, dict):
            raise MMH3ResourceError("Turbo LoRA entries must be objects")
        if not isinstance(item.get("name"), str):
            raise MMH3ResourceError("Select a LoRA filename")
        name = item["name"].strip().replace("\\", "/")
        if name.rsplit("/", 1)[-1].lower().startswith("anyflow2-h3-"):
            raise MMH3ResourceError("Select the AnyFlow 2.0 sampling preset to load its basis-head LoRA")
        raw_strength = item.get("strength", 1)
        if isinstance(raw_strength, bool):
            raise MMH3ResourceError("Turbo LoRA strength must be a finite number")
        try:
            strength = float(raw_strength)
        except (ValueError, TypeError, OverflowError) as exc:
            raise MMH3ResourceError("Turbo LoRA strength must be a finite number") from exc
        if not name or name == "None" or name in names:
            raise MMH3ResourceError("Select distinct Turbo LoRA files")
        if not math.isfinite(strength) or not -10 <= strength <= 10:
            raise MMH3ResourceError("Turbo LoRA strength must be finite and within -10..10")
        names.add(name)
        if strength:
            result.append({"name": name, "strength": strength})
    if not config["loras"]:
        import logging
        logging.getLogger(__name__).warning("Custom LoRA list is empty; continuing without custom adapters")
    return result


def replace_source_turbo_loras(packet, selection, *, extension=False):
    from .lora_provenance import get_generation_loras, set_generation_loras
    from .upscale_overrides import _looks_like_acceleration, _source_sampling_adapter_name
    recorded = get_generation_loras(packet)
    if recorded is None:
        raise MMH3ResourceError("Record source LoRAs before overriding Turbo; creative LoRAs must be known")
    replacements = [dict(name=e["name"], strength_model=e["strength"], strength_clip=None,
                         purpose="acceleration", loader="LoraLoaderModelOnly") for e in selection]
    if extension:
        return set_generation_loras(packet, list(recorded) + replacements)
    result, inserted = [], False
    adapter_name = _source_sampling_adapter_name(packet)
    for entry in recorded:
        if _looks_like_acceleration(entry, adapter_name=adapter_name):
            if not inserted:
                result.extend(replacements)
                inserted = True
        else:
            result.append(entry)
    if not inserted:
        result = replacements + result
    return set_generation_loras(packet, result)
