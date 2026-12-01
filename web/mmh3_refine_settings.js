import { app } from "/scripts/app.js";
import { chainMethod, el, findWidget, onWidgetChange, upstream } from "./mmh3_ui_common.js";

const MODELS = [
    ["checkpoint", "Checkpoint"], ["clip_name", "Text encoder"],
    ["video_vae_name", "Video VAE"], ["audio_vae_name", "Audio VAE"],
];
const GEOMETRY = [
    ["method", "Method"], ["scale", "Scale"], ["tile_width", "Tile width"],
    ["tile_height", "Tile height"], ["overlap", "Overlap"], ["tone_match", "Tone match"],
];
const METHODS = {full_frame: "Full frame", tiles: "Tiles", masked_tiles: "Masked tiles"};
const refinePanels = new Set();

function isLinked(node, name) {
    return node?.inputs?.some(input => input.name === name && input.link != null) ?? false;
}

function settings(node, fields) {
    return Object.fromEntries(fields.map(([name]) => [
        name, isLinked(node, name) ? undefined : findWidget(node, name)?.value,
    ]));
}

function ownership(node, input, type, fields, label) {
    if (!isLinked(node, input)) return {label: "H3 Refine", values: settings(node, fields), linked: false};
    const source = upstream(node, input);
    // Other producers, bypassed nodes, and subgraph inputs resolve during execution.
    const known = source?.comfyClass === type && !source.mode;
    return {label: known ? label : "Connected input", values: settings(known ? source : null, fields), linked: true};
}

function valueText(value) {
    return value == null ? "Resolved on queue" : String(value);
}

function describeModels(values) {
    return MODELS.map(([name, label]) => label + " · " + valueText(values[name])).join("\n");
}

function describeGeometry(values) {
    const {method, scale, tile_width, tile_height, overlap, tone_match} = values;
    const summary = [METHODS[method] ?? valueText(method), scale == null ? "Scale resolves on queue" : scale + "×"];
    if (method && method !== "full_frame") {
        summary.push(tile_width == null || tile_height == null ? "Tile size resolves on queue" : tile_width + "×" + tile_height + " px");
        summary.push(overlap == null ? "Overlap resolves on queue" : overlap + " px overlap");
        summary.push(tone_match == null ? "Tone match resolves on queue" : "Tone match " + (tone_match ? "on" : "off"));
    }
    return summary.join(" · ");
}

function attach(node) {
    if (findWidget(node, "mmh3_refine_settings") || !node.addDOMWidget) return;
    const root = el("div");
    root.style.cssText = "box-sizing:border-box;width:100%;height:100%;overflow:auto;padding:6px 8px;"
        + "border-radius:4px;background:var(--comfy-menu-bg,#24272b);color:var(--input-text,#eee);"
        + "font:12px/1.4 sans-serif;white-space:pre-wrap;overflow-wrap:anywhere";
    const geometry = el("div");
    const models = el("details");
    const modelSummary = el("summary");
    const modelValues = el("div");
    models.append(modelSummary, modelValues);
    const lastRun = el("details");
    const lastRunValues = el("div");
    lastRun.append(el("summary", "Last resolved settings"), lastRunValues);
    lastRun.hidden = true;
    root.append(geometry, models, lastRun);
    node.addDOMWidget("mmh3_refine_settings", "Refine settings", root, {
        serialize: false, hideOnZoom: false, getMinHeight: () => 85,
    });

    // Preserve the local fallback values and any preexisting disabled flags.
    const overridden = new Map();
    function disable(fields, linked) {
        for (const [name] of fields) {
            const widget = findWidget(node, name);
            if (!widget) continue;
            if (linked && !overridden.has(widget)) {
                overridden.set(widget, widget.disabled);
                widget.disabled = true;
            } else if (!linked && overridden.has(widget)) {
                widget.disabled = overridden.get(widget);
                overridden.delete(widget);
            }
        }
    }
    let prior = "";
    function render() {
        const modelsOwner = ownership(node, "engine", "MMH3H3Engine", MODELS, "H3 Engine");
        const geometryOwner = ownership(node, "processing_plan", "MMH3ProcessingPlan", GEOMETRY, "H3 Processing Plan");
        disable(MODELS, modelsOwner.linked);
        disable(GEOMETRY, geometryOwner.linked);
        const signature = JSON.stringify([modelsOwner, geometryOwner]);
        if (signature !== prior) {
            lastRun.hidden = true;
            prior = signature;
        }
        geometry.textContent = "Geometry · " + geometryOwner.label + "\n" + describeGeometry(geometryOwner.values);
        modelSummary.textContent = "Models · " + modelsOwner.label;
        modelValues.textContent = describeModels(modelsOwner.values);
        node.setDirtyCanvas?.(true, false);
    }
    const schedule = () => queueMicrotask(render);
    for (const [name] of [...MODELS, ...GEOMETRY]) onWidgetChange(findWidget(node, name), schedule);
    for (const hook of ["onConfigure", "onConnectionsChange", "onAdded"]) {
        chainMethod(node, hook, () => { lastRun.hidden = true; schedule(); });
    }
    chainMethod(node, "onExecuted", message => {
        render();
        const result = message?.mmh3_refine_settings?.[0];
        if (!result || (result.model_source === "engine") !== isLinked(node, "engine")
            || (result.geometry_source === "processing_plan") !== isLinked(node, "processing_plan")) return;
        lastRunValues.textContent = describeGeometry(result.geometry) + "\n" + describeModels(result.models);
        lastRun.hidden = false;
    });
    chainMethod(node, "onRemoved", () => refinePanels.delete(schedule));
    refinePanels.add(schedule);
    schedule();
}

function watchSource(node, fields) {
    const refresh = () => { for (const refreshPanel of refinePanels) refreshPanel(); };
    for (const [name] of fields) onWidgetChange(findWidget(node, name), refresh);
    for (const hook of ["onConfigure", "onConnectionsChange", "onAdded", "onRemoved"]) {
        chainMethod(node, hook, refresh);
    }
}

app.registerExtension({
    name: "mmh3.refine.settings",
    nodeCreated(node) {
        if (node.comfyClass === "MMH3H3Refine") attach(node);
        if (node.comfyClass === "MMH3H3Engine") watchSource(node, MODELS);
        if (node.comfyClass === "MMH3ProcessingPlan") watchSource(node, GEOMETRY);
    },
});
