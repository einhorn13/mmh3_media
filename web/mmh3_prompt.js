import { app } from "/scripts/app.js";

const NODE_CLASS = "MMH3Create";
const PROMPT_HEIGHT = 180;
const MIN_NODE_WIDTH = 360;
const RESOURCE_NODES = new Set(["MMH3Put", "MMH3Remove", "MMH3Move", "MMH3ReferenceConfigure",
    "MMH3GetLatent", "MMH3GetImage", "MMH3GetVideo", "MMH3GetAudio", "MMH3GetMask", "MMH3GetJSON"]);

function labelNodeInputs(node) {
    if (node.comfyClass === NODE_CLASS) return labelReferenceInputs(node);
    const labels = {order: node.comfyClass === "MMH3ReferenceConfigure" ? "Reference order (0-based)" : "Resource order (0-based)",
        from_order: "From position (0-based)", to_order: "To position (0-based)"};
    let changed = false;
    for (const input of node.inputs ?? []) {
        if (labels[input.name] && input.label !== labels[input.name]) {
            input.label = labels[input.name]; changed = true;
        }
    }
    if (changed) node.graph?.setDirtyCanvas(true, true);
}

// Keep serialized/API socket names stable. Native prompt labels enumerate only
// connected resources, separately by kind, in numeric autogrow order.
function labelReferenceInputs(node) {
    let changed = false;
    for (const [group, prefix, tag] of [
        ["reference_images", "image", "Picture"],
        ["reference_videos", "video", "Video"],
        ["reference_audios", "audio", "Audio"],
    ]) {
        const pattern = new RegExp(`(?:^|\\.)${group}\\.${prefix}_(\\d+)$`);
        const inputs = (node.inputs ?? []).map(input => ({input, match: input.name?.match(pattern)}))
            .filter(item => item.match).sort((a, b) => Number(a.match[1]) - Number(b.match[1]));
        let ordinal = 0;
        for (const {input} of inputs) {
            const connected = input.link != null;
            const label = connected ? `<${tag} ${++ordinal}>` : `Add ${tag.toLowerCase()}`;
            if (input.label !== label) { input.label = label; changed = true; }
        }
    }
    if (changed) node.graph?.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "mmh3.media.create.prompt",
    async nodeCreated(node) {
        if (node.comfyClass !== NODE_CLASS && !RESOURCE_NODES.has(node.comfyClass)) return;

        for (const hook of ["onConnectionsChange", "onConfigure", "onAdded"]) {
            const original = node[hook];
            node[hook] = function(...args) {
                const result = original?.apply(this, args);
                labelNodeInputs(this);
                // Autogrow may rebuild the sockets after the connection callback.
                queueMicrotask(() => labelNodeInputs(this));
                return result;
            };
        }
        const draw = node.onDrawBackground;
        node.onDrawBackground = function(...args) {
            labelNodeInputs(this);
            return draw?.apply(this, args);
        };
        labelNodeInputs(node);
        if (node.comfyClass !== NODE_CLASS) return;

        const promptWidget = node.widgets?.find((widget) => widget.name === "prompt");
        if (!promptWidget) return;

        const originalComputeSize = promptWidget.computeSize?.bind(promptWidget);
        promptWidget.computeSize = (width) => {
            const measured = originalComputeSize?.(width) ?? [width, 0];
            return [measured[0] ?? width, Math.max(Number(measured[1]) || 0, PROMPT_HEIGHT)];
        };

        const required = node.computeSize?.() ?? node.size;
        node.setSize?.([
            Math.max(Number(node.size?.[0]) || 0, MIN_NODE_WIDTH),
            Math.max(Number(node.size?.[1]) || 0, Number(required?.[1]) || 0),
        ]);
        node.graph?.setDirtyCanvas(true, true);
    },
});
