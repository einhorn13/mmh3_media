import { app } from "/scripts/app.js";
import { chainMethod, el, onWidgetChange } from "./mmh3_ui_common.js";

const HEIGHT = 180;
const TIME_HEIGHT = 48;
const frameRange = ([start, end]) => "[" + start + ", " + end + ")";
const rectLabel = r => "X " + frameRange([r.x, r.x + r.width]) + " · Y " + frameRange([r.y, r.y + r.height]);
const clamp = (n, max) => Math.max(0, Math.min(max, n));

function makeCanvas(label, height) {
    const canvas = el("canvas");
    canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", label + ". Use the arrow keys to select.");
    canvas.style.cssText = "display:block;width:100%;height:" + height + "px;background:#172127;border-radius:3px";
    return canvas;
}

function prepareCanvas(canvas, height) {
    const width = canvas.clientWidth;
    if (!width) return null;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(width * dpr), h = Math.round(height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(w / width, 0, 0, h / height, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.setLineDash([]);
    ctx.lineWidth = 1;
    return {ctx, width};
}

function hatch() {
    const cell = el("canvas");
    cell.width = cell.height = 6;
    const ctx = cell.getContext("2d");
    ctx.strokeStyle = "#adb9af";
    ctx.beginPath();
    ctx.moveTo(0, 6);
    ctx.lineTo(6, 0);
    ctx.stroke();
    return ctx.createPattern(cell, "repeat");
}

function intersecting(plan, index) {
    return plan.spatial_overlaps.filter(pair => pair.tiles.includes(index));
}

function fit(target, width) {
    const scale = Math.min((width - 8) / target.width, (HEIGHT - 8) / target.height);
    return {scale, x: (width - target.width * scale) / 2, y: (HEIGHT - target.height * scale) / 2};
}

function drawTiles(canvas, plan, index, pattern) {
    const surface = prepareCanvas(canvas, HEIGHT);
    if (!surface) return;
    const {ctx, width} = surface;
    const {scale, x, y} = fit(plan.target, width);
    const box = r => [x + r.x * scale, y + r.y * scale, r.width * scale, r.height * scale];
    ctx.fillStyle = "#34484d";
    ctx.fillRect(x, y, plan.target.width * scale, plan.target.height * scale);
    ctx.fillStyle = pattern;
    for (const pair of plan.spatial_overlaps) {
        const [a, b] = pair.x_range, [c, d] = pair.y_range;
        ctx.fillRect(x + a * scale, y + c * scale, (b-a) * scale, (d-c) * scale);
    }
    ctx.strokeStyle = "#b9c9c9";
    for (const tile of plan.tiles) ctx.strokeRect(...box(tile.write_rect));
    const tile = plan.tiles[index];
    if (!tile) {
        ctx.strokeRect(x, y, plan.target.width * scale, plan.target.height * scale);
        return;
    }
    ctx.strokeStyle = "#ffdc82";
    ctx.lineWidth = 2;
    ctx.strokeRect(...box(tile.write_rect));
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "#f4f9fc";
    ctx.strokeRect(...box(tile.sample_rect));
}

function drawWindows(canvas, plan, selected, pattern) {
    const surface = prepareCanvas(canvas, TIME_HEIGHT);
    if (!surface) return;
    const {ctx, width} = surface;
    const scale = (width - 8) / plan.target.frames;
    const bar = (i, [start, end]) => [4 + start * scale, 4 + (i % 2) * 20, (end - start) * scale, 16];
    ctx.fillStyle = "#47656a";
    ctx.strokeStyle = "#c3d1d4";
    plan.windows.forEach((range, i) => {
        ctx.fillRect(...bar(i, range));
        ctx.strokeRect(...bar(i, range));
    });
    ctx.fillStyle = pattern;
    plan.temporal_overlaps.forEach(({frame_range}, i) => {
        ctx.fillRect(...bar(i, frame_range));
        ctx.fillRect(...bar(i + 1, frame_range));
    });
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffdc82";
    ctx.strokeRect(...bar(selected, plan.windows[selected]));
}

function attach(node) {
    if (node.widgets?.some(w => w.name === "mmh3_plan_view")) return;
    const root = el("div"), state = el("div", "Run this node to preview the processing plan.");
    root.style.cssText = "box-sizing:border-box;width:100%;height:100%;overflow:auto;padding:6px 8px;background:#202c32;color:#ecf3f5;font:12px/1.4 sans-serif";
    const diagrams = el("div"), tileText = el("div"), windowText = el("div");
    const grid = makeCanvas("Tile grid", HEIGHT), timeline = makeCanvas("Frame windows", TIME_HEIGHT);
    const fallback = el("details"), summary = el("pre");
    fallback.append(el("summary", "Plan summary"), summary);
    summary.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere";
    diagrams.append(grid, tileText, timeline, windowText);
    root.append(state, diagrams, fallback);
    diagrams.hidden = fallback.hidden = true;
    node.addDOMWidget("mmh3_plan_view", "Processing plan", root, {
        serialize: false, hideOnZoom: false, getMinHeight: () => 350,
    });
    let plan = null, tile = 0, win = 0;
    const pattern = hatch();
    function draw() {
        if (!plan) return;
        drawTiles(grid, plan, tile, pattern);
        drawWindows(timeline, plan, win, pattern);
        const current = plan.tiles[tile], t = plan.target;
        tileText.replaceChildren();
        if (current) {
            const pairs = intersecting(plan, tile);
            tileText.append(el("div", "Tile " + (tile+1) + "/" + plan.tiles.length + " · write (solid) " + rectLabel(current.write_rect)),
                el("div", "Sample (dashed) " + rectLabel(current.sample_rect)));
            const neighbours = pairs.map(p => {
                const other = p.tiles.find(i => i !== tile);
                return "#" + (other+1) + " (" + (p.x_range[1]-p.x_range[0]) + "×" + (p.y_range[1]-p.y_range[0]) + " px)";
            });
            tileText.append(el("div", "Overlap (hatched) · " + (neighbours.join(", ") || "none")));
        } else {
            tileText.textContent = "Full frame · " + t.width + "×" + t.height + " px";
        }
        const [a, b] = plan.windows[win];
        const adjacent = [];
        if (win > 0) adjacent.push("previous " + plan.temporal_overlaps[win-1].frames);
        if (win < plan.windows.length-1) adjacent.push("next " + plan.temporal_overlaps[win].frames);
        windowText.textContent = "Window " + (win+1) + "/" + plan.windows.length + " · frames " + frameRange([a,b]) +
            " · " + (a/t.fps).toFixed(2) + "–" + (b/t.fps).toFixed(2) + " s · overlap " +
            (adjacent.length ? adjacent.join(", ") + " frames" : "0 frames");
    }
    function choose(canvas, temporal) {
        canvas.addEventListener("keydown", e => {
            if (!plan || !["ArrowLeft","ArrowUp","ArrowRight","ArrowDown","Home","End"].includes(e.key)) return;
            e.preventDefault();
            e.stopPropagation();
            const last = (temporal ? plan.windows.length : plan.tiles.length) - 1;
            if (last < 0) return;
            let next = temporal ? win : tile;
            if (e.key === "Home") next = 0;
            else if (e.key === "End") next = last;
            else next = clamp(next + (["ArrowLeft","ArrowUp"].includes(e.key) ? -1 : 1), last);
            if (temporal) win = next;
            else tile = next;
            draw();
        });
        canvas.addEventListener("click", e => {
            if (!plan) return;
            canvas.focus();
            const bounds = canvas.getBoundingClientRect(), w = canvas.clientWidth;
            const px = (e.clientX-bounds.left) * w / bounds.width;
            const py = (e.clientY-bounds.top) * (temporal ? TIME_HEIGHT : HEIGHT) / bounds.height;
            if (temporal) {
                const frame = (px-4) * plan.target.frames / (w-8);
                const lane = Math.floor((py-4)/20);
                const hits = plan.windows.map(([a,b], i) => a <= frame && frame < b && i%2 === lane ? i : -1).filter(i => i >= 0);
                if (hits.length) win = hits[(hits.indexOf(win)+1) % hits.length];
            } else {
                const {scale,x,y} = fit(plan.target,w), tx = (px-x)/scale, ty = (py-y)/scale;
                const hits = plan.tiles.filter(({write_rect:r}) => tx >= r.x && tx < r.x+r.width && ty >= r.y && ty < r.y+r.height);
                if (hits.length) tile = hits[(hits.findIndex(v => v.index === tile)+1) % hits.length].index;
            }
            draw();
        });
    }
    choose(grid, false);
    choose(timeline, true);
    const observer = new ResizeObserver(draw);
    observer.observe(grid);
    chainMethod(node, "onRemoved", () => observer.disconnect());
    function stale() {
        if (plan) state.textContent = "Settings changed · showing the last executed plan.";
    }
    for (const w of node.widgets ?? []) if (w.name !== "mmh3_plan_view") onWidgetChange(w, stale);
    chainMethod(node, "onConnectionsChange", stale);
    chainMethod(node, "onExecuted", message => {
        plan = message?.mmh3_plan?.[0] ?? null;
        const text = message?.text?.[0] ?? "";
        tile = win = 0;
        diagrams.hidden = !plan;
        fallback.hidden = !text;
        fallback.open = !plan;
        summary.textContent = text;
        state.textContent = plan ? "Last executed plan · " + plan.target.width + "×" + plan.target.height +
            " · " + plan.target.frames + " frames" : (text ? "" : "Run this node to preview the processing plan.");
        draw();
    });
}

app.registerExtension({
    name: "mmh3.processing.plan",
    nodeCreated(node) {
        if (node.comfyClass === "MMH3ProcessingPlan") attach(node);
    },
});
