import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

const purposes = ["unknown", "identity", "motion", "style", "detail", "voice", "environment", "other"];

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
    const el = document.createElement("button");
    el.type = "button";
    el.textContent = label;
    el.title = title;
    el.setAttribute("aria-label", title);
    el.style.cssText = "cursor:pointer;border:1px solid #666;background:#292d33;color:inherit;border-radius:5px;padding:4px 7px";
    return el;
}

app.registerExtension({
    name: "mmh3.media.create.tray",
    nodeCreated(node) {
        if (node.comfyClass !== "MMH3Create") return;
        const widget = name => node.widgets?.find(w => w.name === name);
        const state = widget("media_json"), task = widget("task"), prompt = widget("prompt");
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

        const read = () => {
            try { const value = JSON.parse(state.value || "[]"); return Array.isArray(value) ? value : []; }
            catch { return []; }
        };
        const commit = entries => {
            node.graph?.beforeChange?.();
            try { state.value = JSON.stringify(entries); state.callback?.(state.value); }
            finally { node.graph?.afterChange?.(); }
            render();
            node.graph?.setDirtyCanvas(true, true);
        };
        const connected = kind => (node.inputs ?? []).filter(i => i.link != null &&
            new RegExp(`(?:^|\\.)reference_${kind}s?\\.${kind}_\\d+$`).test(i.name ?? "")).length;
        const frameConnected = role => (node.inputs ?? []).some(i => i.name === role && i.link != null);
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
        const render = () => {
            const entries = read(), refs = task.value === "References to video";
            const counts = {image: connected("image"), video: connected("video"), audio: connected("audio")};
            let frames = (node.inputs ?? []).filter(i => ["first_frame", "last_frame"].includes(i.name) && i.link != null).length;
            cards.replaceChildren();
            entries.forEach((entry, index) => {
                const reference = (entry.role || "reference") === "reference";
                const shadowed = !reference && (frameConnected(entry.role) ||
                    entries.slice(0, index).some(e => e.role === entry.role));
                const active = refs ? reference : !reference && !shadowed;
                let tag = "";
                if (active && reference) tag = `<${{image:"Picture", video:"Video", audio:"Audio"}[entry.kind]} ${++counts[entry.kind]}>`;
                if (active && !reference) frames++;
                const card = document.createElement("div");
                card.style.cssText = `flex:0 0 132px;min-width:0;border:1px solid #505962;border-radius:6px;padding:4px;opacity:${active ? 1 : 0.55}`;
                const top = document.createElement("div");
                top.style.cssText = "display:flex;gap:4px;align-items:center";
                if (entry.kind === "image") {
                    const img = document.createElement("img");
                    const path = entry.file.split("/"), filename = path.pop();
                    const qs = new URLSearchParams({filename, subfolder:path.join("/"), type:"input"});
                    img.src = api.apiURL(`/view?${qs}`);
                    img.alt = entry.name || filename;
                    img.style.cssText = "width:45px;height:45px;object-fit:cover;border-radius:4px;background:#15191d";
                    top.append(img);
                } else {
                    const icon = document.createElement("span");
                    icon.textContent = entry.kind === "video" ? "▶" : "♫";
                    icon.style.cssText = "width:45px;height:45px;display:grid;place-items:center;font-size:22px;background:#15191d;border-radius:4px";
                    top.append(icon);
                }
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
                if (entry.kind === "image") {
                    const role = document.createElement("select");
                    role.setAttribute("aria-label", `Role for ${name.textContent}`);
                    for (const [value, label] of [["first_frame","First frame"],["last_frame","Last frame"],["reference","Reference"]]) {
                        const option = document.createElement("option"); option.value = value; option.textContent = label;
                        option.disabled = value !== "reference" && (frameConnected(value) || entries.some((e, i) => i !== index && e.role === value));
                        role.append(option);
                    }
                    role.value = entry.role || "reference";
                    role.style.cssText = "width:100%;margin-top:4px;background:#303840;color:inherit";
                    role.addEventListener("change", () => { const next = read(); next[index].role = role.value; commit(next); });
                    card.append(role);
                }
                if (reference) {
                    const select = document.createElement("select");
                    select.setAttribute("aria-label", `Purpose for ${name.textContent}`);
                    for (const value of purposes) { const option = document.createElement("option"); option.value = value; option.textContent = value; select.append(option); }
                    select.value = entry.purpose || "unknown";
                    select.style.cssText = "width:100%;margin-top:3px;background:#303840;color:inherit";
                    select.addEventListener("change", () => { const next = read(); next[index].purpose = select.value; commit(next); });
                    card.append(select);
                }
                if (reference && entry.kind === "video") {
                    const timing = document.createElement("select");
                    timing.setAttribute("aria-label", `Timing for ${name.textContent}`);
                    for (const [value, label] of [["full","Full video"],["follow_timeline","Follow timeline"]]) {
                        const option = document.createElement("option"); option.value = value; option.textContent = label; timing.append(option);
                    }
                    timing.value = entry.timing || "full";
                    timing.style.cssText = "width:100%;margin-top:3px;background:#303840;color:inherit";
                    timing.addEventListener("change", () => { const next = read(); next[index].timing = timing.value; commit(next); });
                    card.append(timing);
                }
                const actions = document.createElement("div");
                actions.style.cssText = "display:flex;justify-content:flex-end;gap:3px;margin-top:4px";
                for (const [label, delta] of [["←", -1], ["→", 1]]) {
                    const move = button(label, `Move ${name.textContent}`);
                    move.disabled = index + delta < 0 || index + delta >= entries.length;
                    move.addEventListener("click", () => { const next = read(); [next[index], next[index + delta]] = [next[index + delta], next[index]]; commit(next); });
                    actions.append(move);
                }
                const remove = button("×", `Remove ${name.textContent}`);
                remove.addEventListener("click", () => { const next = read(); next.splice(index, 1); commit(next); });
                actions.append(remove); card.append(actions); cards.append(card);
            });
            summary.textContent = refs ? `Ref2VA · ${counts.image} pictures · ${counts.video} videos · ${counts.audio} audio`
                : `Video · ${frames} frame${frames === 1 ? "" : "s"} · drop files here`;
        };
        const upload = async files => {
            for (const file of files) {
                const kind = kindOf(file);
                if (!kind) { summary.textContent = `Unsupported file: ${file.name}`; continue; }
                summary.textContent = `Uploading ${file.name}…`;
                try {
                    const data = new FormData();
                    data.append("image", file); data.append("type", "input"); data.append("subfolder", "mmh3");
                    const response = await api.fetchApi("/upload/image", {method:"POST", body:data});
                    if (!response.ok) throw new Error(`Upload failed (${response.status})`);
                    const uploaded = await response.json(), entries = read(), refs = task.value === "References to video";
                    let role = "reference";
                    if (!refs && kind === "image") {
                        role = !frameConnected("first_frame") && !entries.some(e => e.role === "first_frame") ? "first_frame"
                            : !frameConnected("last_frame") && !entries.some(e => e.role === "last_frame") ? "last_frame" : "reference";
                    }
                    entries.push({kind, file:[uploaded.subfolder, uploaded.name].filter(Boolean).join("/"), role,
                        purpose: refs && kind === "image" && !entries.some(e => e.kind === "image" && e.role === "reference") ? "identity" : "unknown"});
                    commit(entries);
                } catch (error) { summary.textContent = error.message || "Upload failed"; }
            }
        };
        add.addEventListener("click", () => input.click());
        input.addEventListener("change", () => { void upload(input.files); input.value = ""; });
        for (const event of ["dragenter", "dragover"]) root.addEventListener(event, e => { e.preventDefault(); e.stopPropagation(); });
        root.addEventListener("drop", e => { e.preventDefault(); e.stopPropagation(); void upload(e.dataTransfer.files); });
        node.addDOMWidget("mmh3_media_tray", "Media", root, {serialize:false, hideOnZoom:false, getMinHeight:() => 215, getMaxHeight:() => 215});
        for (const hook of ["onConfigure", "onConnectionsChange"]) {
            const previous = node[hook];
            node[hook] = function(...args) { const result = previous?.apply(this, args); queueMicrotask(render); return result; };
        }
        const callback = task.callback;
        task.callback = function(...args) { const result = callback?.apply(this, args); queueMicrotask(render); return result; };
        render();
    },
});
