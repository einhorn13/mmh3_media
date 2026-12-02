import { app } from "/scripts/app.js";
import { findUpstream, setWidgetValue, upstream } from "./mmh3_ui_common.js";

// H3 Continue is the compact form of Prepare Segment; Save Result of MMH3 Save.
const PREPARE = new Set(["MMH3H3SegmentPrepare", "MMH3F02Continue"]);
const SAVE = new Set(["MMH3Save", "MMH3F01Save"]);
const summaries = new Set([...PREPARE, "MMH3SegmentReview", "MMH3H3ContinuationHandover", "MMH3VideoUpscale", "MMH3H3StitchUpscale"]);

const findSource = findUpstream;
const setValue = (node, name, value) => setWidgetValue(app, node, name, value);

function syncSegmentHelpers(node) {
    const action = node.widgets?.find(item => item.name === "action")?.value;
    // Only manage helper loaders explicitly marked by the bundled F04 workflow.
    // User-created/shared input branches are never muted automatically.
    for (const [input, role, enabled] of [
        ["chain_packet", "reroll_chain", action === "Reroll accepted"],
        // H3 Continue reanchors through New scene when an image is connected.
        ["reanchor_image", "reanchor_image", action === (node.comfyClass === "MMH3F02Continue" ? "New scene" : "Reanchor")],
    ]) {
        const helper = upstream(node, input);
        if (helper?.properties?.mmh3_segment_helper !== role) continue;
        if (role === "reanchor_image" && action === "Reroll accepted") continue;
        helper.mode = enabled ? 0 : 2;
    }
    node.graph?.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "mmh3.media.segments",
    nodeCreated(node) {
        if (PREPARE.has(node.comfyClass)) {
            const action = node.widgets?.find(item => item.name === "action");
            if (action) {
                const changed = action.callback;
                action.callback = function(...args) {
                    const result = changed?.apply(this, args);
                    syncSegmentHelpers(node);
                    return result;
                };
            }
        }
        if (summaries.has(node.comfyClass)) {
            const text = document.createElement("div");
            text.setAttribute("role", "status");
            Object.assign(text.style, { padding: "6px 8px", fontSize: "12px", lineHeight: "1.4", whiteSpace: "pre-wrap", overflow: "auto" });
            text.textContent = PREPARE.has(node.comfyClass)
                ? "Prompts: one per segment, separated by ---. Blank inherits the saved plan."
                : "";
            node.addDOMWidget("mmh3_segment_status", "status", text, {
                serialize: false, getMinHeight: () => 48, getMaxHeight: () => 64,
            });
            const executed = node.onExecuted;
            node.onExecuted = function(message, ...args) {
                const result = executed?.call(this, message, ...args);
                text.textContent = (message?.text ?? []).join("\n");
                return result;
            };
        }
        if (!SAVE.has(node.comfyClass)) return;
        let accepted = null;
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = "Continue from this result";
        button.disabled = true;
        button.title = "Available after an accepted segment is saved. Updates Source and selects Draft; does not queue.";
        Object.assign(button.style, { width: "100%", padding: "6px", fontSize: "12px" });
        node.addDOMWidget("mmh3_continue", "button", button, {
            serialize: false, getMinHeight: () => accepted ? 32 : 0, getMaxHeight: () => accepted ? 32 : 0,
        });
        button.hidden = true;
        const executed = node.onExecuted;
        node.onExecuted = function(message, ...args) {
            const result = executed?.call(this, message, ...args);
            const saved = message?.mmh3_saved?.[0];
            accepted = saved?.segment_state === "accepted" ? saved : null;
            button.hidden = !accepted;
            button.disabled = !accepted;
            node.graph?.setDirtyCanvas(true, true);
            return result;
        };
        button.addEventListener("click", () => {
            if (!accepted) return;
            const review = findSource(upstream(node), "MMH3SegmentReview");
            const prepare = findSource(review, PREPARE);
            const source = findSource(upstream(prepare ?? {}), "MMH3Load");
            const loads = new Set([source]);
            for (const item of [prepare, review]) {
                const chain = item && upstream(item, "chain_packet");
                if (chain) loads.add(findSource(chain, "MMH3Load"));
            }
            // Only update a fully understood local path; never pick an unrelated Load node.
            if (!review || !prepare || [...loads].some(load => !load?.widgets?.some(w => w.name === "path_override"))) {
                button.title = "Connect Save through Review and Prepare to an MMH3 Load source.";
                return;
            }
            node.graph?.beforeChange?.();
            for (const load of loads) setValue(load, "path_override", accepted.path);
            setValue(prepare, "action", "Continue");
            setValue(review, "decision", "Draft");
            accepted = null;
            button.disabled = true;
            button.hidden = true;
            node.graph?.afterChange?.();
            node.graph?.setDirtyCanvas(true, true);
        });
    },
});
