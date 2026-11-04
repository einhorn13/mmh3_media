import { app } from "/scripts/app.js";

const ratios = {"16:9":[16,9], "9:16":[9,16], "1:1":[1,1], "4:3":[4,3], "3:4":[3,4],
    "2:3":[2,3], "3:2":[3,2], "21:9":[21,9]};

// Python's round uses ties-to-even; Math.round would display a different grid.
function roundEven(value) {
    const base = Math.floor(value), fraction = value - base;
    if (fraction < 0.5) return base;
    if (fraction > 0.5) return base + 1;
    return base % 2 === 0 ? base : base + 1;
}

function summary(node) {
    const value = (name, fallback) => node.widgets?.find(w => w.name === name)?.value ?? fallback;
    const mode = value("resolution", "Auto");
    const seconds = Number(value("duration_seconds", 3));
    const frames = Math.max(5, 17 * Math.max(0, roundEven((Math.max(5, seconds * 24) - 5) / 17)) + 5);
    let canvas = "Auto from media · 1344×768 if empty";
    if (mode === "Source") canvas = "Source dimensions";
    else if (mode === "Custom") canvas = `${value("resolution.width", 1344)}×${value("resolution.height", 768)}`;
    else if (ratios[mode]) {
        const [w,h] = ratios[mode], mp = Number(value("resolution.megapixels", 0.98));
        const scale = Math.sqrt(mp * 1024 * 1024 / (w * h));
        canvas = `${Math.max(32, roundEven(w * scale / 32) * 32)}×${Math.max(32, roundEven(h * scale / 32) * 32)}`;
    }
    return `${canvas} · ${frames} frames · ${(frames / 24).toFixed(2)} s`;
}

app.registerExtension({
    name: "mmh3.video.settings.summary",
    nodeCreated(node) {
        if (node.comfyClass !== "MMH3H3GenerationSettings") return;
        const label = document.createElement("div");
        label.style.cssText = "box-sizing:border-box;padding:6px 8px;border-radius:5px;background:#25343c;color:#d9eaf0;font:12px sans-serif";
        label.setAttribute("role", "status");
        node.addDOMWidget("mmh3_video_summary", "Format", label, {serialize:false, hideOnZoom:false, getMinHeight:()=>30, getMaxHeight:()=>30});
        const update = () => { const text = summary(node); if (label.textContent !== text) label.textContent = text; };
        const draw = node.onDrawBackground;
        node.onDrawBackground = function(...args) { update(); return draw?.apply(this, args); };
        const configure = node.onConfigure;
        node.onConfigure = function(...args) { const result = configure?.apply(this, args); queueMicrotask(update); return result; };
        update();
    },
});
