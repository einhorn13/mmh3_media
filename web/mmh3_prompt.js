import { app } from "/scripts/app.js";
import { chainMethod, createReferenceSocket, promptTags } from "./mmh3_ui_common.js";

const NODE_CLASS = "MMH3Create";
const PROMPT_HEIGHT = 180;
const MIN_NODE_WIDTH = 360;
const EDITOR_HINT = "F2 or right-click › Open prompt editor for a large editor. Type < to insert a reference tag.";

// Keep serialized/API socket names stable. Native prompt labels enumerate only
// connected resources, separately by kind, in numeric autogrow order.
function labelReferenceInputs(node) {
    const sockets = (node.inputs ?? []).map(input => ({input, reference: createReferenceSocket(input.name)}));
    let changed = false;
    for (const [kind, tag] of [["image", "Picture"], ["video", "Video"], ["audio", "Audio"]]) {
        const inputs = sockets.filter(item => item.reference?.kind === kind)
            .sort((a, b) => a.reference.index - b.reference.index);
        let ordinal = 0;
        for (const {input} of inputs) {
            const connected = input.link != null;
            const label = connected ? `<${tag} ${++ordinal}>` : `Add ${tag.toLowerCase()}`;
            if (input.label !== label) { input.label = label; changed = true; }
        }
    }
    node.mmh3InputSignature = inputSignature(node);
    if (changed) node.graph?.setDirtyCanvas(true, true);
}

// Cheap change detector: labels depend only on socket names and links.
function inputSignature(node) {
    return (node.inputs ?? []).map(input => `${input.name}:${input.link ?? ""}`).join("|");
}

function promptWidgets(node) {
    if (!String(node?.comfyClass ?? "").startsWith("MMH3")) return [];
    return (node.widgets ?? []).filter(widget => /prompt/i.test(widget.name ?? "") &&
        (widget.type === "customtext" || promptTextarea(widget)));
}

function acceptsReferences(node) {
    return Boolean(node?.mmh3PromptTags) || (node?.inputs ?? []).some(input => createReferenceSocket(input.name));
}

// Tags written without a connected reference, and connected references never named.
function tagStatus(text, available) {
    const used = new Set(String(text ?? "").match(/<(?:Picture|Video|Audio) \d+>/g));
    const missing = [...used].filter(tag => !available.includes(tag));
    const unused = available.filter(tag => !used.has(tag));
    return [missing.length && `No reference for: ${missing.join(" ")}`,
        unused.length && `Not mentioned: ${unused.join(" ")}`].filter(Boolean).join(" · ");
}

// Nodes without reference sockets may name tags inherited from their source, so they are not checked.
function nodeTagStatus(node, prompts) {
    if (!acceptsReferences(node)) return "";
    return tagStatus(prompts.map(widget => widget.value ?? "").join("\n"), promptTags(node));
}

function promptTextarea(widget) {
    const element = widget?.inputEl ?? widget?.element;
    if (element?.tagName === "TEXTAREA") return element;
    return element?.querySelector?.("textarea") ?? null;
}

// Pixel position of the caret inside a textarea, via an off-screen mirror.
function caretPoint(textarea) {
    const style = getComputedStyle(textarea);
    const mirror = document.createElement("div");
    for (const key of ["fontFamily", "fontSize", "fontWeight", "lineHeight", "letterSpacing", "padding",
        "border", "boxSizing", "width", "tabSize"]) mirror.style[key] = style[key];
    Object.assign(mirror.style, {position: "fixed", visibility: "hidden", whiteSpace: "pre-wrap",
        wordWrap: "break-word", overflow: "hidden", top: "0", left: "-9999px"});
    mirror.textContent = textarea.value.slice(0, textarea.selectionStart);
    const marker = document.createElement("span");
    marker.textContent = "​";
    mirror.append(marker);
    document.body.append(mirror);
    const rect = textarea.getBoundingClientRect();
    const point = {x: rect.left + marker.offsetLeft - textarea.scrollLeft,
        y: rect.top + marker.offsetTop - textarea.scrollTop + marker.offsetHeight};
    mirror.remove();
    return {x: Math.min(point.x, rect.right - 20), y: Math.min(point.y, rect.bottom)};
}

function insertText(textarea, start, end, text) {
    const after = end < textarea.value.length && !/\s/.test(textarea.value[end]) ? " " : "";
    textarea.setRangeText(text + after, start, end, "end");
    textarea.dispatchEvent(new Event("input", {bubbles: true}));
}

// `<` opens a list of the node's reference tags; arrows, Enter/Tab and Esc drive it.
function attachTagCompletion(textarea, node) {
    if (!textarea || textarea.mmh3TagCompletion) return;
    textarea.mmh3TagCompletion = true;
    let popup = null, matches = [], active = 0, query = null, hint = false;
    const close = () => { popup?.remove(); popup = null; matches = []; };
    const choose = index => {
        const tag = matches[index];
        if (!tag || !query) return;
        insertText(textarea, query.start, query.end, tag);
        close();
    };
    const findQuery = () => {
        const position = textarea.selectionStart;
        if (position !== textarea.selectionEnd) return null;
        const match = textarea.value.slice(0, position).match(/<([A-Za-z]{0,8})(?: (\d{0,3}))?$/);
        return match ? {start: position - match[0].length, end: position, text: match[0].slice(1).toLowerCase()} : null;
    };
    const render = () => {
        if (!popup) {
            popup = document.createElement("div");
            popup.setAttribute("role", "listbox");
            popup.style.cssText = "position:fixed;z-index:10000;min-width:120px;max-height:220px;overflow:auto;" +
                "background:#20252b;color:#e5eaed;border:1px solid #5b6873;border-radius:6px;font:12px sans-serif;" +
                "box-shadow:0 4px 14px rgba(0,0,0,.45);padding:3px";
            document.body.append(popup);
        }
        if (hint) popup.textContent = "Connect a reference to use tags";
        else popup.replaceChildren(...matches.map((tag, index) => {
            const row = document.createElement("div");
            row.setAttribute("role", "option");
            row.setAttribute("aria-selected", String(index === active));
            row.textContent = tag;
            row.style.cssText = `padding:4px 8px;border-radius:4px;cursor:pointer;${index === active ? "background:#3b5266" : ""}`;
            row.addEventListener("mousedown", event => { event.preventDefault(); choose(index); });
            return row;
        }));
        const point = caretPoint(textarea);
        popup.style.left = `${Math.max(4, Math.min(point.x, innerWidth - 160))}px`;
        popup.style.top = `${Math.min(point.y + 2, innerHeight - 40)}px`;
    };
    const update = () => {
        query = findQuery();
        const tags = query ? promptTags(node) : [];
        matches = tags.filter(tag => tag.slice(1, -1).toLowerCase().startsWith(query.text));
        hint = Boolean(query) && !tags.length && acceptsReferences(node);
        if (!matches.length && !hint) return close();
        active = Math.max(0, Math.min(active, matches.length - 1));
        render();
    };
    textarea.addEventListener("input", update);
    textarea.addEventListener("click", update);
    textarea.addEventListener("blur", () => setTimeout(close, 120));
    textarea.addEventListener("keydown", event => {
        if (!popup) return;
        const keys = {ArrowDown: 1, ArrowUp: -1};
        // The hint popup has no options: only Esc acts, Enter/Tab/arrows keep their normal meaning.
        if (event.key === "Escape") close();
        else if (!matches.length) return;
        else if (event.key in keys) active = (active + keys[event.key] + matches.length) % matches.length;
        else if (event.key === "Enter" || event.key === "Tab") choose(active);
        else return;
        event.preventDefault();
        event.stopPropagation();
        if (popup) render();
    });
}

let openEditor = null;

// A large, resizable editor for long prompts; edits sync live into the widget.
function openPromptEditor(node, widget, prompts = [widget]) {
    openEditor?.close();
    const overlay = document.createElement("div");
    overlay.style.cssText = "position:fixed;inset:0;z-index:9999;background:rgba(0,0,0,.55);display:grid;place-items:center";
    const panel = document.createElement("div");
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-label", "Prompt editor");
    panel.style.cssText = "box-sizing:border-box;width:min(1100px,94vw);max-height:92vh;display:flex;flex-direction:column;gap:8px;" +
        "padding:12px;background:#1d2227;color:#e5eaed;border:1px solid #4d5963;border-radius:10px;font:13px sans-serif";
    const header = document.createElement("div");
    header.style.cssText = "display:flex;justify-content:space-between;align-items:center;gap:8px";
    const title = document.createElement("strong");
    title.textContent = `${node.title || node.comfyClass} · ${widget.label || widget.name}`;
    const close = document.createElement("button");
    close.type = "button"; close.textContent = "Close (Esc)";
    header.append(title, close);
    const editor = document.createElement("textarea");
    editor.value = String(widget.value ?? "");
    editor.spellcheck = true;
    editor.style.cssText = "box-sizing:border-box;width:100%;height:62vh;min-height:160px;resize:vertical;padding:10px;" +
        "font:14px/1.5 ui-monospace,Consolas,monospace;background:#12161a;color:inherit;border:1px solid #4d5963;border-radius:6px";
    const footer = document.createElement("div");
    footer.style.cssText = "display:flex;justify-content:space-between;gap:8px;color:#9fb0bd;font-size:12px";
    const count = document.createElement("span");
    const tags = document.createElement("span");
    footer.append(count, tags);
    panel.append(header, editor, footer);
    overlay.append(panel);

    const inline = promptTextarea(widget);
    const refresh = () => {
        count.textContent = `${editor.value.length} characters · ${editor.value.trim() ? editor.value.trim().split(/\s+/).length : 0} words`;
        const available = promptTags(node);
        const status = nodeTagStatus(node, prompts);
        tags.textContent = [available.length ? `Tags: ${available.join(" ")}` : "No reference tags connected", status]
            .filter(Boolean).join(" · ");
        tags.style.color = status ? "#e0b050" : "";
    };
    const sync = () => {
        widget.value = editor.value;
        if (inline && inline.value !== editor.value) inline.value = editor.value;
        widget.callback?.(editor.value);
        node.graph?.setDirtyCanvas(true, true);
        refresh();
    };
    const dismiss = () => {
        overlay.remove();
        node.graph?.afterChange?.();
        openEditor = null;
        inline?.focus();
    };
    editor.addEventListener("input", sync);
    editor.addEventListener("keydown", event => {
        if (event.key === "Escape" && !event.defaultPrevented) { event.preventDefault(); event.stopPropagation(); dismiss(); }
    });
    close.addEventListener("click", dismiss);
    overlay.addEventListener("mousedown", event => { if (event.target === overlay) dismiss(); });
    attachTagCompletion(editor, node);
    node.graph?.beforeChange?.();
    document.body.append(overlay);
    refresh();
    editor.focus();
    editor.setSelectionRange(editor.value.length, editor.value.length);
    openEditor = {close: dismiss};
}

function enhancePrompt(node, widget, prompts, attempt = 0) {
    const textarea = promptTextarea(widget);
    if (!textarea) {
        // Some frontends create the DOM element after nodeCreated; the editor menu works regardless.
        if (attempt < 3) setTimeout(() => enhancePrompt(node, widget, prompts, attempt + 1), 50);
        return;
    }
    if (!textarea.title) textarea.title = EDITOR_HINT;
    attachTagCompletion(textarea, node);
    // The tag warning is drawn on the canvas, which does not repaint while typing.
    textarea.addEventListener("input", () => node.graph?.setDirtyCanvas(true, false));
    textarea.addEventListener("keydown", event => {
        if (event.key !== "F2") return;
        event.preventDefault();
        event.stopPropagation();
        openPromptEditor(node, widget, prompts);
    });
}

app.registerExtension({
    name: "mmh3.media.create.prompt",
    getNodeMenuItems(node) {
        const prompts = promptWidgets(node);
        return prompts.map(widget => ({
            content: prompts.length > 1 ? `Open prompt editor (${widget.label || widget.name})` : "Open prompt editor",
            callback: () => openPromptEditor(node, widget, prompts),
        }));
    },
    async nodeCreated(node) {
        if (node.comfyClass === NODE_CLASS) {
            for (const hook of ["onConnectionsChange", "onConfigure", "onAdded", "onInputAdded", "onInputRemoved"]) {
                chainMethod(node, hook, function() {
                    labelReferenceInputs(this);
                    // Autogrow may rebuild the sockets after the connection callback.
                    queueMicrotask(() => labelReferenceInputs(this));
                });
            }
            // Fallback for socket rebuilds that fire no callback: relabel only when sockets changed.
            const draw = node.onDrawBackground;
            node.onDrawBackground = function(...args) {
                if (this.mmh3InputSignature !== inputSignature(this)) labelReferenceInputs(this);
                return draw?.apply(this, args);
            };
            labelReferenceInputs(node);
        }
        const prompts = promptWidgets(node);
        if (!prompts.length) return;
        for (const widget of prompts) enhancePrompt(node, widget, prompts);
        // Drawn below the node: no extra widget, so node height and serialization stay as they are.
        chainMethod(node, "onDrawForeground", function(ctx) {
            const status = this.flags?.collapsed ? "" : nodeTagStatus(this, prompts);
            if (!status) return;
            ctx.save();
            ctx.font = "12px sans-serif";
            ctx.fillStyle = "#e0b050";
            ctx.textAlign = "left";
            ctx.fillText(`⚠ ${status}`, 4, this.size[1] + 16);
            ctx.restore();
        });
        if (node.comfyClass !== NODE_CLASS) return;

        const promptWidget = prompts.find(widget => widget.name === "prompt");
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
