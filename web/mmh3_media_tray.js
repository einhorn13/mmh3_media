import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { button as plainButton, chainMethod, createReferenceSocket, findWidget, onWidgetChange } from "./mmh3_ui_common.js";

const purposes = ["unknown", "identity", "motion", "style", "detail", "voice", "environment", "other"];
const CARD_TYPE = "application/x-mmh3-tray-card";
const WAVE_BARS = 22;
const MAX_WAVEFORM_BYTES = 64 * 1024 * 1024;
const waveforms = new Map();

// Saved list, or null when it is damaged: callers must then refuse to edit, never overwrite.
export function parseMedia(value) {
    try {
        const entries = JSON.parse(value || "[]");
        return Array.isArray(entries) && entries.every(e => e && typeof e.file === "string") ? entries : null;
    } catch { return null; }
}

// Status line after a multi-file upload; empty when every file succeeded.
export function uploadSummary(uploaded, failures) {
    if (!failures.length) return "";
    return `${uploaded} uploaded, ${failures.length} failed: ${failures.map(f => `${f.name} (${f.reason})`).join(", ")}`;
}

function kindOf(file) {
    if (file.type.startsWith("image/")) return "image";
    if (file.type.startsWith("video/")) return "video";
    if (file.type.startsWith("audio/")) return "audio";
    const suffix = file.name.split(".").pop()?.toLowerCase();
    if (["png", "jpg", "jpeg", "webp", "bmp"].includes(suffix)) return "image";
    if (["mp4", "mov", "mkv", "webm", "avi"].includes(suffix)) return "video";
    if (["wav", "mp3", "flac", "ogg", "m4a"].includes(suffix)) return "audio";
    return null;
}

function button(label, title) {
    const el = plainButton(label, null, title);
    el.style.cssText = "cursor:pointer;border:1px solid #666;background:#292d33;color:inherit;border-radius:5px;padding:4px 7px";
    return el;
}

function viewUrl(file) {
    const path = file.split("/"), filename = path.pop();
    return api.apiURL(`/view?${new URLSearchParams({filename, subfolder: path.join("/"), type: "input"})}`);
}

const THUMB = "width:45px;height:45px;flex:0 0 45px;border-radius:4px;background:#15191d";

// A muted video element shows a real frame; hovering previews the motion.
function videoThumb(entry) {
    const video = document.createElement("video");
    video.muted = true; video.playsInline = true; video.loop = true; video.preload = "metadata";
    video.src = viewUrl(entry.file);
    video.title = `${entry.name || entry.file} — hover to preview`;
    video.style.cssText = `${THUMB};object-fit:cover`;
    video.addEventListener("loadedmetadata", () => {
        video.currentTime = Math.min(0.1, (video.duration || 0) / 2);
    }, {once: true});
    video.addEventListener("mouseenter", () => { void video.play().catch(() => {}); });
    video.addEventListener("mouseleave", () => { video.pause(); });
    return video;
}

async function peaksFor(file) {
    if (!waveforms.has(file)) {
        waveforms.set(file, (async () => {
            const response = await api.fetchApi(`/view?${new URLSearchParams({
                filename: file.split("/").pop(), subfolder: file.split("/").slice(0, -1).join("/"), type: "input"})}`);
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            if (Number(response.headers.get("content-length")) > MAX_WAVEFORM_BYTES) throw new Error("too large");
            // OfflineAudioContext decodes without a user gesture and never plays.
            const audio = await new OfflineAudioContext(1, 1, 44100).decodeAudioData(await response.arrayBuffer());
            const data = audio.getChannelData(0), size = Math.max(1, Math.floor(data.length / WAVE_BARS));
            return Array.from({length: WAVE_BARS}, (_, bar) => {
                let peak = 0;
                for (let i = bar * size, end = Math.min(data.length, i + size); i < end; i += 16) peak = Math.max(peak, Math.abs(data[i]));
                return peak;
            });
        })()); // A failure stays cached (icon fallback) so re-renders do not refetch large files.
    }
    return waveforms.get(file);
}

// Mini waveform; click plays or pauses the clip.
function audioThumb(entry, players) {
    const canvas = document.createElement("canvas");
    canvas.width = 90; canvas.height = 90;
    canvas.style.cssText = `${THUMB};cursor:pointer`;
    canvas.title = `${entry.name || entry.file} — click to play`;
    canvas.setAttribute("role", "button");
    canvas.setAttribute("aria-label", `Play ${entry.name || entry.file}`);
    const ctx = canvas.getContext("2d");
    const draw = (peaks, progress = 0) => {
        if (!ctx) return;
        ctx.clearRect(0, 0, 90, 90);
        const width = 90 / peaks.length;
        peaks.forEach((peak, index) => {
            const height = Math.max(3, peak * 74);
            ctx.fillStyle = index / peaks.length < progress ? "#7fd3ff" : "#8fa3b3";
            ctx.fillRect(index * width + 1, 45 - height / 2, width - 2, height);
        });
    };
    let peaks = Array(WAVE_BARS).fill(0.08);
    draw(peaks);
    peaksFor(entry.file).then(values => { peaks = values; draw(peaks); }).catch(() => {
        if (!ctx) return;
        ctx.fillStyle = "#8fa3b3"; ctx.font = "44px sans-serif"; ctx.textAlign = "center"; ctx.fillText("♫", 45, 60);
    });
    let player = null;
    canvas.addEventListener("click", () => {
        player ??= Object.assign(new Audio(viewUrl(entry.file)), {preload: "auto"});
        players.add(player);
        player.ontimeupdate = () => draw(peaks, player.duration ? player.currentTime / player.duration : 0);
        player.onended = () => draw(peaks);
        if (player.paused) void player.play().catch(() => {}); else player.pause();
    });
    return canvas;
}

function imageThumb(entry) {
    const img = document.createElement("img");
    img.src = viewUrl(entry.file);
    img.alt = entry.name || entry.file.split("/").pop();
    img.style.cssText = `${THUMB};object-fit:cover`;
    img.draggable = false;
    return img;
}

app.registerExtension({
    name: "mmh3.media.create.tray",
    nodeCreated(node) {
        if (node.comfyClass !== "MMH3Create") return;
        const state = findWidget(node, "media_json"), task = findWidget(node, "task"), prompt = findWidget(node, "prompt");
        if (!state || !task) return;
        state.type = "converted-widget";
        state.computeSize = () => [0, 0];
        state.draw = () => {};
        state.hidden = true;
        if (state.inputEl) state.inputEl.style.display = "none";
        if (state.element) state.element.hidden = true;

        const root = document.createElement("div");
        root.style.cssText = "box-sizing:border-box;width:100%;padding:8px;border:1px solid #4d5963;border-radius:8px;background:#20252b;color:#e5eaed;font:12px sans-serif;overflow:hidden";
        const toolbar = document.createElement("div");
        toolbar.style.cssText = "display:flex;align-items:center;gap:7px;margin-bottom:7px";
        const add = button("+ Media", "Upload images, video or audio");
        const summary = document.createElement("span");
        summary.setAttribute("role", "status");
        summary.style.cssText = "min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#bfcbd4";
        toolbar.append(add, summary);
        const cards = document.createElement("div");
        cards.style.cssText = "display:flex;gap:6px;overflow-x:auto;overflow-y:hidden;min-height:72px;align-items:start";
        const input = document.createElement("input");
        input.type = "file";
        input.accept = "image/*,video/*,audio/*";
        input.multiple = true;
        input.style.display = "none";
        root.append(toolbar, cards, input);

        const read = () => parseMedia(state.value);
        const players = new Set();
        const stopPlayback = () => {
            for (const player of players) player.pause();
            players.clear();
            for (const video of cards.querySelectorAll("video")) video.pause();
        };
        const commit = entries => {
            node.graph?.beforeChange?.();
            try { state.value = JSON.stringify(entries); state.callback?.(state.value); }
            finally { node.graph?.afterChange?.(); }
            render();
            node.graph?.setDirtyCanvas(true, true);
        };
        const connected = kind => (node.inputs ?? []).filter(input =>
            input.link != null && createReferenceSocket(input.name)?.kind === kind).length;
        const frameConnected = role => (node.inputs ?? []).some(i => i.name === role && i.link != null);
        // Which cards are active and which prompt tag each one gets (shared by render and prompt completion).
        const layout = entries => {
            const refs = task.value === "References to video";
            const counts = {image: connected("image"), video: connected("video"), audio: connected("audio")};
            let frames = (node.inputs ?? []).filter(i => ["first_frame", "last_frame"].includes(i.name) && i.link != null).length;
            const items = entries.map((entry, index) => {
                const reference = (entry.role || "reference") === "reference";
                const shadowed = !reference && (frameConnected(entry.role) ||
                    entries.slice(0, index).some(e => e.role === entry.role));
                const active = refs ? reference : !reference && !shadowed;
                let tag = "";
                if (active && reference) tag = `<${{image: "Picture", video: "Video", audio: "Audio"}[entry.kind]} ${++counts[entry.kind]}>`;
                if (active && !reference) frames++;
                return {entry, index, reference, shadowed, active, tag};
            });
            return {refs, counts, frames, items};
        };
        node.mmh3PromptTags = () => layout(read() ?? []).items.map(item => item.tag).filter(Boolean);
        const insert = tag => {
            const el = prompt?.inputEl ?? prompt?.element?.querySelector?.("textarea") ?? prompt?.element;
            if (el && typeof el.value === "string") {
                const start = el.selectionStart ?? el.value.length, end = el.selectionEnd ?? start;
                const before = start > 0 && !/\s/.test(el.value[start - 1]) ? " " : "";
                const after = end < el.value.length && !/\s/.test(el.value[end]) ? " " : "";
                el.setRangeText(`${before}${tag}${after}`, start, end, "end");
                el.dispatchEvent(new Event("input", {bubbles: true}));
                el.focus();
            } else if (prompt) {
                prompt.value = `${prompt.value || ""} ${tag}`.trim();
                prompt.callback?.(prompt.value);
            }
        };
        const move = (from, to) => {
            const next = read();
            if (!next || from < 0 || from >= next.length) return;
            const [item] = next.splice(from, 1);
            next.splice(Math.max(0, Math.min(next.length, to > from ? to - 1 : to)), 0, item);
            commit(next);
        };
        const dragIndex = event => {
            const value = event.dataTransfer?.getData(CARD_TYPE);
            return value === "" || value == null ? -1 : Number(value);
        };
        const isCardDrag = event => [...(event.dataTransfer?.types ?? [])].includes(CARD_TYPE);
        const select = (label, options, value, onChange) => {
            const element = document.createElement("select");
            element.setAttribute("aria-label", label);
            for (const [optionValue, optionLabel, disabled] of options) {
                const option = document.createElement("option");
                option.value = optionValue; option.textContent = optionLabel; option.disabled = Boolean(disabled);
                element.append(option);
            }
            element.value = value;
            element.style.cssText = "width:100%;margin-top:3px;background:#303840;color:inherit";
            element.addEventListener("change", () => onChange(element.value));
            return element;
        };
        const render = () => {
            const entries = read();
            stopPlayback();
            if (!entries) {
                const reset = button("Clear list", "Discard the damaged media list and start empty");
                // The raw value cannot be recovered after this; ask before discarding it.
                reset.addEventListener("click", () => { if (confirm("Discard the damaged media list? This cannot be undone.")) commit([]); });
                cards.replaceChildren(reset);
                summary.textContent = summary.title = "Saved media list is damaged; editing is blocked. Restore the workflow or use Clear list.";
                summary.style.color = "#ffc09a";
                return;
            }
            summary.title = ""; summary.style.color = "#bfcbd4";
            const {refs, counts, frames, items} = layout(entries);
            cards.replaceChildren();
            for (const {entry, index, reference, shadowed, active, tag} of items) {
                const card = document.createElement("div");
                card.style.cssText = `flex:0 0 132px;min-width:0;border:1px solid #505962;border-radius:6px;padding:4px;opacity:${active ? 1 : 0.55};cursor:grab`;
                card.draggable = true;
                card.title = "Drag to reorder";
                card.addEventListener("dragstart", event => {
                    if (event.target !== card) return;
                    event.dataTransfer.setData(CARD_TYPE, String(index));
                    event.dataTransfer.effectAllowed = "move";
                    card.style.opacity = "0.35";
                });
                card.addEventListener("dragend", () => { card.style.opacity = String(active ? 1 : 0.55); card.style.boxShadow = ""; });
                const after = event => event.clientX > card.getBoundingClientRect().left + card.offsetWidth / 2;
                card.addEventListener("dragover", event => {
                    if (!isCardDrag(event)) return;
                    event.preventDefault(); event.stopPropagation();
                    event.dataTransfer.dropEffect = "move";
                    card.style.boxShadow = after(event) ? "inset -3px 0 0 #7fd3ff" : "inset 3px 0 0 #7fd3ff";
                });
                card.addEventListener("dragleave", () => { card.style.boxShadow = ""; });
                card.addEventListener("drop", event => {
                    if (!isCardDrag(event)) return;
                    event.preventDefault(); event.stopPropagation();
                    card.style.boxShadow = "";
                    move(dragIndex(event), index + (after(event) ? 1 : 0));
                });
                const top = document.createElement("div");
                top.style.cssText = "display:flex;gap:4px;align-items:center";
                top.append(entry.kind === "image" ? imageThumb(entry) : entry.kind === "video" ? videoThumb(entry) : audioThumb(entry, players));
                const info = document.createElement("div");
                info.style.cssText = "min-width:0;flex:1";
                const tagButton = button(tag || (reference ? "Reference" : entry.role === "first_frame" ? "First" : "Last"), tag ? `Insert ${tag} into prompt` : "Media role");
                tagButton.disabled = !tag;
                if (tag) tagButton.addEventListener("click", () => insert(tag));
                const name = document.createElement("div");
                name.textContent = entry.name || entry.file.split("/").pop();
                name.title = shadowed ? "This frame is already supplied by a connected input or an earlier card" : entry.file;
                name.style.cssText = "overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin-top:3px";
                info.append(tagButton, name);
                top.append(info);
                card.append(top);
                const update = (key, value) => { const next = read(); if (!next?.[index]) return render(); next[index][key] = value; commit(next); };
                if (entry.kind === "image") {
                    const taken = value => value !== "reference" && (frameConnected(value) || entries.some((e, i) => i !== index && e.role === value));
                    card.append(select(`Role for ${name.textContent}`,
                        [["first_frame", "First frame", taken("first_frame")], ["last_frame", "Last frame", taken("last_frame")], ["reference", "Reference"]],
                        entry.role || "reference", value => update("role", value)));
                }
                if (reference) {
                    card.append(select(`Purpose for ${name.textContent}`, purposes.map(value => [value, value]),
                        entry.purpose || "unknown", value => update("purpose", value)));
                }
                if (reference && entry.kind === "video") {
                    card.append(select(`Timing for ${name.textContent}`, [["full", "Full video"], ["follow_timeline", "Follow timeline"]],
                        entry.timing || "full", value => update("timing", value)));
                }
                const actions = document.createElement("div");
                actions.style.cssText = "display:flex;justify-content:flex-end;gap:3px;margin-top:4px";
                for (const [label, delta] of [["←", -1], ["→", 1]]) {
                    const step = button(label, `Move ${name.textContent}`);
                    step.disabled = index + delta < 0 || index + delta >= entries.length;
                    step.addEventListener("click", () => move(index, index + delta + (delta > 0 ? 1 : 0)));
                    actions.append(step);
                }
                const remove = button("×", `Remove ${name.textContent}`);
                remove.addEventListener("click", () => { const next = read(); if (!next) return render(); next.splice(index, 1); commit(next); });
                actions.append(remove); card.append(actions); cards.append(card);
            }
            summary.textContent = refs ? `Ref2VA · ${counts.image} pictures · ${counts.video} videos · ${counts.audio} audio`
                : `Video · ${frames} frame${frames === 1 ? "" : "s"} · drop files here`;
        };
        const upload = async files => {
            let uploadedCount = 0;
            const failures = [];
            for (const [position, file] of files.entries()) {
                if (!read()) break; // Damaged list: render() already explains it.
                const kind = kindOf(file);
                if (!kind) { failures.push({name: file.name, reason: "unsupported type"}); continue; }
                summary.textContent = `Uploading ${position + 1}/${files.length}: ${file.name}…`;
                try {
                    const data = new FormData();
                    data.append("image", file); data.append("type", "input"); data.append("subfolder", "mmh3");
                    const response = await api.fetchApi("/upload/image", {method:"POST", body:data});
                    if (!response.ok) throw new Error(String(response.status));
                    const uploaded = await response.json(), entries = read(), refs = task.value === "References to video";
                    if (!entries) break;
                    let role = "reference";
                    if (!refs && kind === "image") {
                        role = !frameConnected("first_frame") && !entries.some(e => e.role === "first_frame") ? "first_frame"
                            : !frameConnected("last_frame") && !entries.some(e => e.role === "last_frame") ? "last_frame" : "reference";
                    }
                    entries.push({kind, file:[uploaded.subfolder, uploaded.name].filter(Boolean).join("/"), role,
                        purpose: refs && kind === "image" && !entries.some(e => e.kind === "image" && e.role === "reference") ? "identity" : "unknown"});
                    commit(entries);
                    uploadedCount++;
                } catch (error) { failures.push({name: file.name, reason: error.message || "upload failed"}); }
            }
            render(); // Drops the "Uploading…" line; a damaged list keeps its own warning.
            if (read() && failures.length) summary.textContent = summary.title = uploadSummary(uploadedCount, failures);
        };
        add.addEventListener("click", () => input.click());
        // Snapshot the live FileList: clearing the input (or the end of the drop event)
        // empties it while the async upload loop is still waiting on the first file.
        input.addEventListener("change", () => { const files = [...(input.files ?? [])]; input.value = ""; void upload(files); });
        // Outline the drop zone for files only; card drags show their own insertion mark.
        const highlight = on => { root.style.borderColor = on ? "#7fd3ff" : "#4d5963"; };
        for (const event of ["dragenter", "dragover"]) root.addEventListener(event, e => {
            e.preventDefault(); e.stopPropagation();
            highlight([...(e.dataTransfer?.types ?? [])].includes("Files"));
        });
        root.addEventListener("dragleave", e => { if (!root.contains(e.relatedTarget)) highlight(false); });
        root.addEventListener("drop", e => {
            e.preventDefault(); e.stopPropagation(); highlight(false);
            // A card dropped past the last card moves to the end; files upload.
            if (isCardDrag(e)) return move(dragIndex(e), read()?.length ?? 0);
            void upload([...(e.dataTransfer?.files ?? [])]);
        });
        node.addDOMWidget("mmh3_media_tray", "Media", root, {serialize:false, hideOnZoom:false, getMinHeight:() => 215, getMaxHeight:() => 215});
        for (const hook of ["onConfigure", "onConnectionsChange"]) chainMethod(node, hook, () => queueMicrotask(render));
        chainMethod(node, "onRemoved", stopPlayback);
        onWidgetChange(task, () => queueMicrotask(render));
        render();
    },
});
