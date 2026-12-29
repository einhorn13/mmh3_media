import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { chainMethod, findWidget, onWidgetChange } from "./mmh3_ui_common.js";

// Shows, under the Preset selector, whether the preset's LoRA files are
// installed, so a missing file is visible before the workflow is queued.
const NODES = new Set(["MMH3H3SamplingPreset", "MMH3H3Engine"]);
const FAMILIES = ["fl2va", "ref2va"];
const lines = new Map();
let table = null, pending = null, generation = 0;

function load(force = false) {
    if (force) { table = null; pending = null; generation++; }
    if (table) return Promise.resolve(table);
    if (pending) return pending;
    // A request started before Refresh (R) must not overwrite the rescanned table.
    const requested = generation;
    const current = api.fetchApi("/mmh3_media/preset_status")
        .then(response => response.ok ? response.json() : Promise.reject(new Error(response.statusText)))
        .then(data => {
            if (requested === generation) table = data;
            return requested === generation ? data : load();
        })
        .finally(() => { if (pending === current) pending = null; });
    pending = current;
    return current;
}

function widgetValue(node, name) {
    return findWidget(node, name)?.value;
}

function render(node, line) {
    const preset = String(widgetValue(node, "profile") ?? "");
    const family = widgetValue(node, "task_family");
    const entry = table?.[preset];
    line.replaceChildren();
    // The Engine's LoRA panel explains replacement/disabled mode. In these modes
    // the packaged file check and Auto's Turbo prediction do not apply.
    const overrides = node.comfyClass === "MMH3H3Engine" &&
        ["disabled", "custom"].includes(widgetValue(node, "mode"));
    if (!entry || overrides) {
        line.removeAttribute("aria-label");
        line.hidden = true;
        return;
    }
    line.hidden = false;
    // H3 Sampling has a task family; H3 Engine follows the task, so show both when they differ.
    const shown = FAMILIES.includes(family) ? [family]
        : JSON.stringify(entry.fl2va) === JSON.stringify(entry.ref2va) ? ["fl2va"] : FAMILIES;
    let missing = false, manual = false;
    for (const name of shown) {
        const status = entry[name];
        const row = document.createElement("div");
        const mark = status.state === "ok" ? "✓" : status.state === "manual" ? "•" : "✗";
        row.textContent = `${mark} ${shown.length > 1 ? name.toUpperCase() + ": " : ""}${status.message}`;
        row.title = status.message;
        row.style.color = status.state === "missing" ? "#ff8a80" : status.designed === false ? "#ffd180" : "#a5d6a7";
        missing ||= status.state === "missing";
        manual ||= status.state === "manual";
        line.append(row);
    }
    line.setAttribute("aria-label", missing ? "Preset files missing" : manual ? "Check preset requirements" : "Preset files installed");
}

app.registerExtension({
    name: "mmh3.media.preset.status",
    refreshComboInNodes() {
        // Refresh (R) rescans model folders; re-check installed LoRAs too.
        // A failed rescan leaves the table empty. Clear stale file claims in that case too.
        load(true).finally(() => { for (const [node, line] of lines) render(node, line); })
            .catch(error => console.warn("[MMH3] Preset status unavailable", error));
    },
    nodeCreated(node) {
        if (!NODES.has(node.comfyClass)) return;
        const line = document.createElement("div");
        line.style.cssText = "font:12px/1.35 sans-serif;padding:2px 4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap";
        line.setAttribute("role", "status");
        line.hidden = true;
        node.addDOMWidget("mmh3_preset_status", "Preset files", line, {
            serialize: false, hideOnZoom: false, getMinHeight: () => 36, getMaxHeight: () => 36,
        });
        lines.set(node, line);
        const update = () => load().then(() => render(node, line))
            .catch(error => console.warn("[MMH3] Preset status unavailable", error));
        for (const name of ["profile", "task_family", "mode"]) onWidgetChange(findWidget(node, name), () => void update());
        chainMethod(node, "onConfigure", () => void update());
        chainMethod(node, "onRemoved", () => lines.delete(node));
        queueMicrotask(update);
    },
});
