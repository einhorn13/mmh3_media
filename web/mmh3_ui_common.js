// Shared browser helpers for MMH3 extensions. No ComfyUI imports: callers pass
// `app`/`api` where needed, so node:vm tests can load this file directly.

export function el(tag, text, className = "") {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
}

export function button(text, onClick, title = "") {
    const node = el("button", text);
    node.type = "button";
    if (title) { node.title = title; node.setAttribute("aria-label", title); }
    if (onClick) node.addEventListener("click", onClick);
    return node;
}

export function findWidget(node, name) {
    return node?.widgets?.find(widget => widget.name === name);
}

export function setWidgetValue(app, node, name, value) {
    const widget = findWidget(node, name);
    if (!widget) return false;
    widget.value = value;
    widget.callback?.(value, app?.canvas, node, app?.canvas?.graph_mouse, {});
    return true;
}

export function upstream(node, inputName = "packet") {
    const id = node?.inputs?.find(input => input.name === inputName)?.link;
    const links = node?.graph?.links;
    const link = links?.get?.(id) ?? links?.[id];
    return link ? node.graph.getNodeById(link.origin_id) : null;
}

// Walk the packet chain upstream to the first node of `kind` (class name or Set).
export function findUpstream(node, kind, inputName = "packet") {
    const kinds = kind instanceof Set ? kind : new Set([kind]);
    const seen = new Set();
    while (node && !seen.has(node.id)) {
        if (kinds.has(node.comfyClass)) return node;
        seen.add(node.id);
        node = upstream(node, inputName);
    }
    return null;
}

// Run `after` following the original method; the original's return value is kept.
export function chainMethod(target, name, after) {
    const original = target[name];
    target[name] = function(...args) {
        const result = original?.apply(this, args);
        after.apply(this, args);
        return result;
    };
}

// Run `after` when a widget changes (user edit or programmatic callback).
export function onWidgetChange(widget, after) {
    if (!widget) return;
    chainMethod(widget, "callback", after);
}

export function createReferenceSocket(name) {
    const match = /^task\.reference_(image|video|audio)s\.\1_(\d+)$/.exec(name ?? "");
    return match ? {kind: match[1], index: Number(match[2])} : null;
}

// Prompt tags of an MMH3 node: connected reference sockets plus any provider
// (for example the MMH3 Create media tray) registered on the node.
export function promptTags(node) {
    const tags = new Set();
    for (const input of node?.inputs ?? []) {
        if (input.link != null && createReferenceSocket(input.name) &&
                /^<(?:Picture|Video|Audio) \d+>$/.test(input.label ?? "")) tags.add(input.label);
    }
    for (const tag of node?.mmh3PromptTags?.() ?? []) tags.add(tag);
    const order = {Picture: 0, Video: 1, Audio: 2};
    return [...tags].sort((a, b) => {
        const [, ka, na] = a.match(/^<(\w+) (\d+)>$/);
        const [, kb, nb] = b.match(/^<(\w+) (\d+)>$/);
        return order[ka] - order[kb] || Number(na) - Number(nb);
    });
}
