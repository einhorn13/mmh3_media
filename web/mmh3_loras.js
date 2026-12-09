import { app } from "/scripts/app.js";

const NODES = new Set(["MMH3H3TurboLoRAs", "MMH3H3Engine"]);
const CONTROL = "box-sizing:border-box;min-height:32px;background:#252525;color:#f2f2f2;border:1px solid #777;border-radius:4px";
let comboId = 0;

// Moves one entry in place; false when the target is outside the list.
function moveEntry(entries, index, delta) {
    const target = index + delta;
    if (!entries[index] || target < 0 || target >= entries.length) return false;
    entries.splice(target, 0, entries.splice(index, 1)[0]);
    return true;
}

function controlButton(text, title, onClick) {
    const node = document.createElement("button");
    node.type = "button";
    node.textContent = text;
    node.title = title;
    node.setAttribute("aria-label", title);
    node.style.cssText = `${CONTROL};padding:0;cursor:pointer`;
    node.addEventListener("click", onClick);
    return node;
}

function searchableLoRA(getNames, selected, label, commit, move) {
    const host = document.createElement("div");
    host.style.cssText = "min-width:0;display:flex;flex-direction:column;gap:4px";
    const input = document.createElement("input");
    input.type = "search";
    input.value = selected;
    input.placeholder = "Filter LoRAs…";
    input.setAttribute("aria-label", label);
    input.setAttribute("role", "combobox");
    input.setAttribute("aria-autocomplete", "list");
    input.setAttribute("aria-expanded", "false");
    input.title = `${selected}\nAlt+↑/↓ moves this LoRA`;
    input.style.cssText = `${CONTROL};width:100%;min-width:0;padding:6px 8px`;
    const list = document.createElement("div");
    list.id = `mmh3-lora-options-${++comboId}`;
    list.setAttribute("role", "listbox");
    list.setAttribute("aria-label", `${label} matches`);
    // The top-layer picker does not resize the DOM widget or get clipped by
    // the canvas/node. Its width is independent of the narrow filename field.
    list.popover = "auto";
    list.style.cssText = "position:fixed;inset:auto;margin:0;box-sizing:border-box;overflow:auto;padding:6px;border:1px solid #777;border-radius:5px;background:#252525;color:#f2f2f2;font:13px/1.4 sans-serif;box-shadow:0 6px 20px #0008";
    input.setAttribute("aria-controls", list.id);
    let matches = [], active = -1, quiet = false;
    // Focus without opening the picker, after a keyboard reorder.
    host.focusInput = () => { quiet = true; input.focus(); quiet = false; };
    const close = () => {
        list.hidePopover();
        input.setAttribute("aria-expanded", "false");
        input.removeAttribute("aria-activedescendant");
        input.value = selected;
    };
    const highlight = () => {
        [...list.querySelectorAll('[role="option"]')].forEach((option, index) => {
            option.setAttribute("aria-selected", String(index === active));
            option.style.background = index === active ? "#40566f" : "transparent";
            if (index === active) {
                input.setAttribute("aria-activedescendant", option.id);
                option.scrollIntoView({block: "nearest"});
            }
        });
    };
    const filter = (query) => {
        const found = getNames().filter(name => name.toLocaleLowerCase().includes(query.toLocaleLowerCase()));
        matches = found.slice(0, 100);
        active = -1;
        input.removeAttribute("aria-activedescendant");
        list.replaceChildren();
        for (const [index, name] of matches.entries()) {
            const option = document.createElement("button");
            option.type = "button";
            option.id = `${list.id}-${index}`;
            option.setAttribute("role", "option");
            option.setAttribute("aria-selected", "false");
            option.textContent = name;
            option.title = name;
            option.style.cssText = "display:block;width:100%;text-align:left;overflow-wrap:anywhere;min-width:0;padding:8px;cursor:pointer;background:transparent;color:#f2f2f2;border:0;border-radius:3px;font:inherit";
            option.addEventListener("pointerenter", () => { active = index; highlight(); });
            option.addEventListener("mousedown", event => event.preventDefault());
            option.addEventListener("click", () => commit(name));
            list.append(option);
        }
        if (!found.length || found.length > matches.length) {
            const hint = document.createElement("div");
            hint.textContent = found.length ? `${found.length} matches. Type more to narrow the list.` : "No matching LoRAs";
            hint.setAttribute("role", "status");
            list.append(hint);
        }
        const rect = input.getBoundingClientRect();
        const width = Math.min(Math.max(480, rect.width), window.innerWidth - 24);
        const below = window.innerHeight - rect.bottom - 12;
        const above = rect.top - 12;
        const upward = below < 200 && above > below;
        Object.assign(list.style, {
            width: `${width}px`,
            left: `${Math.max(12, Math.min(rect.left, window.innerWidth - width - 12))}px`,
            top: upward ? "auto" : `${rect.bottom + 4}px`,
            bottom: upward ? `${window.innerHeight - rect.top + 4}px` : "auto",
            maxHeight: `${Math.max(60, Math.min(340, upward ? above : below) - 4)}px`,
        });
        if (!list.matches(":popover-open")) list.showPopover();
        input.setAttribute("aria-expanded", "true");
    };
    input.addEventListener("focus", () => { if (!quiet) { input.select(); filter(""); } });
    input.addEventListener("input", () => filter(input.value));
    input.addEventListener("keydown", event => {
        if (event.altKey && ["ArrowDown", "ArrowUp"].includes(event.key)) {
            event.preventDefault();
            event.stopPropagation();
            move(event.key === "ArrowDown" ? 1 : -1);
        } else if (["ArrowDown", "ArrowUp"].includes(event.key)) {
            event.preventDefault();
            if (!list.matches(":popover-open")) filter(input.value === selected ? "" : input.value);
            if (matches.length) active = active < 0 ? (event.key === "ArrowDown" ? 0 : matches.length - 1)
                : (active + (event.key === "ArrowDown" ? 1 : -1) + matches.length) % matches.length;
            highlight();
        } else if (event.key === "Enter") {
            event.preventDefault();
            const choice = matches[active] ?? matches.find(name => name === input.value) ?? (matches.length === 1 ? matches[0] : null);
            if (choice) commit(choice);
        } else if (event.key === "Escape") {
            event.preventDefault();
            event.stopPropagation();
            close();
        }
    });
    host.addEventListener("focusout", event => { if (!host.contains(event.relatedTarget)) close(); });
    list.addEventListener("toggle", event => {
        if (event.newState === "closed") {
            input.setAttribute("aria-expanded", "false");
            input.removeAttribute("aria-activedescendant");
            input.value = selected;
        }
    });
    host.append(input, list);
    return host;
}

app.registerExtension({
    name: "mmh3.media.load_loras",
    nodeCreated(node) {
        const labels = () => {
            for (const port of [...(node.inputs ?? []), ...(node.outputs ?? [])]) {
                if (port.name === "turbo_loras_json") port.label = "LoRAs";
            }
        };
        labels();
        if (!NODES.has(node.comfyClass)) return;
        const widget = name => node.widgets?.find(w => w.name === name);
        const state = widget("lora_entries_json");
        if (!state) return;
        const mode = widget("mode");
        const catalog = widget("lora_catalog");
        const root = document.createElement("div");
        Object.assign(root.style, { display: "flex", flexDirection: "column", gap: "8px", padding: "8px", boxSizing: "border-box",
            color: "var(--input-text, #ddd)", font: "12px sans-serif" });
        const rows = document.createElement("div");
        Object.assign(rows.style, { display: "grid", gap: "6px", maxHeight: "300px", overflowY: "auto", flexShrink: "0" });
        const status = document.createElement("div");
        status.setAttribute("role", "status");
        Object.assign(status.style, { lineHeight: "1.4", opacity: "0.8", flexShrink: "0" });
        const add = controlButton("+ Add LoRA", "Add LoRA", () => edit(items => { items.push({ name: "None", strength: 1 }); }));
        add.style.flexShrink = "0";
        root.append(rows, add, status);
        let controls = [];
        // Reorder, then keep focus on the LoRA that moved.
        const move = (index, delta, key) => {
            let moved = false;
            edit(items => { moved = moveEntry(items, index, delta); });
            const row = moved && controls[index + delta];
            if (!row) return;
            if (key === "file") row.file.focusInput();
            else (row[key].disabled ? row[key === "up" ? "down" : "up"] : row[key]).focus();
        };
        const read = () => {
            if (state.value) {
                const entries = JSON.parse(state.value);
                if (!Array.isArray(entries) || entries.some(e => !e || typeof e.name !== "string" ||
                    typeof e.strength !== "number" || !Number.isFinite(e.strength) || e.strength < -10 || e.strength > 10)) {
                    throw new Error("Invalid saved LoRA list. Restore the workflow before editing.");
                }
                return entries;
            }
            return [];
        };
        const edit = action => {
            try {
                const entries = read();
                action(entries);
                node.graph?.beforeChange?.();
                try {
                    state.value = JSON.stringify(entries);
                    state.callback?.(state.value);
                } finally {
                    node.graph?.afterChange?.();
                }
            } catch (error) {
                status.textContent = error.message;
            }
        };
        const render = () => {
            labels();
            if (["H3 Turbo LoRAs", "Turbo LoRAs", "MMH3H3TurboLoRAs"].includes(node.title)) node.title = "Load LoRAs";
            for (const w of [state, catalog]) {
                if (!w) continue;
                // ComfyUI refreshes only combo widgets when Refresh (R) is used.
                if (w === state) w.type = "converted-widget";
                w.computeSize = () => [0, 0];
                w.draw = () => {};
                w.hidden = true;
                if (w.inputEl) w.inputEl.style.display = "none";
                if (w.element) w.element.hidden = true;
            }
            rows.replaceChildren();
            controls = [];
            const compact = node.comfyClass === "MMH3H3Engine" && ["auto", "disabled"].includes(mode.value);
            rows.style.display = compact ? "none" : "grid";
            add.style.display = compact ? "none" : "block";
            let entries;
            try { entries = read(); }
            catch (error) { status.textContent = error.message; return; }
            entries.forEach((entry, index) => {
                const row = document.createElement("div");
                Object.assign(row.style, { display: "grid", gridTemplateColumns: "minmax(0, 1fr) 64px 24px 24px 28px", gap: "4px" });
                const file = searchableLoRA(() => {
                    // Read the current catalog even for rows created before Refresh.
                    let options = catalog?.options?.values ?? ["None"];
                    if (typeof options === "function") options = options();
                    return [...new Set([...options, entry.name])];
                }, entry.name,
                    `LoRA ${index + 1}`, name => edit(items => { items[index].name = name; }),
                    delta => move(index, delta, "file"));
                const strength = document.createElement("input");
                strength.type = "number";
                strength.min = "-10";
                strength.max = "10";
                strength.step = "0.05";
                strength.value = String(entry.strength);
                strength.style.width = "100%";
                strength.style.boxSizing = "border-box";
                strength.style.height = "32px";
                strength.setAttribute("aria-label", `Strength ${index + 1}`);
                strength.addEventListener("change", () => edit(items => {
                    const value = Number(strength.value);
                    if (!strength.value.trim() || !Number.isFinite(value) || value < -10 || value > 10) {
                        throw new Error("Strength must be a number between -10 and 10.");
                    }
                    items[index].strength = value;
                }));
                const up = controlButton("↑", `Move LoRA ${index + 1} up`, () => move(index, -1, "up"));
                const down = controlButton("↓", `Move LoRA ${index + 1} down`, () => move(index, 1, "down"));
                up.disabled = index === 0;
                down.disabled = index === entries.length - 1;
                for (const button of [up, down]) if (button.disabled) button.style.opacity = "0.4";
                const remove = controlButton("×", `Remove LoRA ${index + 1}`, () => edit(items => { items.splice(index, 1); }));
                row.append(file, strength, up, down, remove);
                rows.append(row);
                controls.push({ file, up, down });
            });
            if (!entries.length) {
                const empty = document.createElement("div");
                empty.textContent = "No LoRAs — use + Add LoRA";
                empty.style.opacity = "0.7";
                rows.append(empty);
            }
            const hint = mode.value === "auto" ? "Auto uses preset/source LoRAs. Select Custom or Extension to use this list."
                : mode.value === "disabled" ? "Preset LoRAs disabled. This list is retained."
                : mode.value === "extension" ? "Adds this ordered list to preset/source LoRAs."
                : "Replaces preset LoRAs with this ordered list.";
            let message = hint;
            if (node.comfyClass === "MMH3H3Engine") {
                const warnings = [];
                for (const [key, label] of [["checkpoint", "diffusion model"], ["clip_name", "text encoder"],
                    ["video_vae_name", "video VAE"], ["audio_vae_name", "audio VAE"]]) {
                    const field = widget(key);
                    let values = field?.options?.values ?? [];
                    if (typeof values === "function") values = values();
                    if (Array.isArray(values) && values.filter(v => v !== "Auto").length === 0) warnings.push(`No ${label} found`);
                    else if (field?.value !== "Auto" && Array.isArray(values) && !values.includes(field.value)) warnings.push(`${label} not found`);
                }
                const creates = (node.graph?._nodes ?? []).filter(n => n.comfyClass === "MMH3Create");
                const task = creates.length === 1 ? creates[0].widgets?.find(w => w.name === "task")?.value : null;
                const model = String(widget("checkpoint")?.value ?? "").toLowerCase();
                const anyflow = widget("profile")?.value === "AnyFlow 2.0 - 4 steps";
                if (anyflow && ["disabled", "custom"].includes(mode.value))
                    warnings.push("AnyFlow 2.0 needs its basis-head LoRA. Choose Auto or Extension.");
                if (task === "References to video" && model.includes("fl2va") && !model.includes("ref2va"))
                    warnings.push(anyflow ? "AnyFlow 2.0 references require a Ref2VA checkpoint."
                        : "FL2VA model selected for references — generation is allowed");
                message = `${widget("profile")?.value ?? "Auto"} · ${widget("speed")?.value ?? "Off"} optimizations · ${hint}`;
                if (warnings.length) message += `  ⚠ ${warnings.join("; ")}`;
            }
            status.textContent = message;
            resize();
            node.graph?.setDirtyCanvas(true, true);
        };
        let height = node.comfyClass === "MMH3H3Engine" && ["auto", "disabled"].includes(mode.value) ? 60 : 180;
        node.addDOMWidget("mmh3_lora_editor", "LoRA list", root,
            { serialize: false, hideOnZoom: false, getMinHeight: () => height, getMaxHeight: () => height });
        const resize = () => {
            // Measure the actual rows and wrapped hint, including the empty list.
            // A fixed estimate squeezed the initial row beneath the Add button.
            // 16px padding + two 8px gaps + the host's 20px DOM inset.
            const measured = Math.ceil(rows.offsetHeight + add.offsetHeight + status.offsetHeight + 52);
            if (!root.isConnected || measured === height) return;
            height = measured;
            // Grow only to fit actual rows. Keep the user's width and spare
            // height when filtering, changing a hint, or removing a row.
            node.setSize?.([node.size?.[0] ?? 400,
                Math.max(node.size?.[1] ?? 0, node.computeSize?.()[1] ?? height + 70)]);
            node.graph?.setDirtyCanvas(true, true);
        };
        const observer = new ResizeObserver(resize);
        for (const element of [rows, add, status]) observer.observe(element);
        const removed = node.onRemoved;
        node.onRemoved = function(...args) { observer.disconnect(); return removed?.apply(this, args); };
        for (const w of [state, mode, ...(node.comfyClass === "MMH3H3Engine" ?
            ["checkpoint", "clip_name", "video_vae_name", "audio_vae_name", "profile", "speed"].map(widget).filter(Boolean) : [])]) {
            if (w._mmh3LoraCallback) continue;
            w._mmh3LoraCallback = true;
            const previous = w.callback;
            w.callback = function(...args) { const result = previous?.apply(this, args); render(); return result; };
        }
        const configure = node.onConfigure;
        node.onConfigure = function(...args) { const result = configure?.apply(this, args); render(); return result; };
        const connections = node.onConnectionsChange;
        node.onConnectionsChange = function(...args) { const result = connections?.apply(this, args); render(); return result; };
        render();
    },
});
