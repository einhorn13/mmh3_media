import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { openProjectManager } from "./mmh3_project_manager.js";

const HELP = "Load an identity image and the full soundtrack, then Generate drafts (models are found automatically; an optional shot_list sets one prompt per scene). Every scene is drafted in one run. Watch the takes, Retake weak scenes and Generate again, then Assemble (it keeps the selected or latest take of each scene).";

export function takeLabel(take) {
    const state = take.accepted ? "accepted" : take.scene_state;
    return `${take.job_id} · take ${take.attempt}${take.label ? ` · ${take.label}` : ""}${state ? ` · ${state}` : ""}`;
}

/** Project Manager state (POST /mmh3_media/project, action "state") as the panel's view. */
export function studioView(state) {
    const scenes = state.scenes ?? [];
    const lines = scenes.map(s => `${s.id}: ${s.status} · takes=${s.candidates?.length ?? 0}`);
    return {
        project: state.name,
        status: [state.status, ...lines].join("\n"),
        path: state.final_path ?? "",
        preview: null,
        candidates: scenes.flatMap(s => (s.candidates ?? []).map(c => ({ ...c, job_id: c.job_id ?? s.id, scene_state: s.status }))),
    };
}

app.registerExtension({
    name: "mmh3.media.longVideoStudio",
    nodeCreated(node) {
        if (node.comfyClass !== "MMH3LongVideoStudio") return;
        const widget = name => node.widgets.find(w => w.name === name);
        const project = () => String(widget("project")?.value ?? "").trim().replaceAll("\\", "/");
        const panel = document.createElement("div");
        panel.style.cssText = "padding:8px;display:grid;gap:8px;color:var(--input-text);background:var(--comfy-input-bg);font:13px sans-serif;";
        const buttons = document.createElement("div");
        buttons.style.cssText = "display:flex;gap:5px;flex-wrap:wrap";
        const status = document.createElement("pre");
        status.style.cssText = "white-space:pre-wrap;max-height:180px;overflow:auto;margin:0";
        status.textContent = HELP;
        const selector = document.createElement("select");
        selector.setAttribute("aria-label", "Choose a take");
        selector.style.cssText = "width:100%;min-height:30px;display:none";
        const video = document.createElement("video");
        video.controls = true;
        video.preload = "metadata";
        video.style.cssText = "width:100%;max-height:260px;display:none";
        let candidates = [];
        function preview(value) {
            if (!value) { video.removeAttribute("src"); video.style.display = "none"; return; }
            video.src = api.apiURL(`/view?${new URLSearchParams(value)}`);
            video.style.display = "block";
        }
        selector.onchange = () => {
            const current = widget("candidate_id");
            if (current) current.value = selector.value;
            preview(candidates.find(c => c.candidate_id === selector.value)?.preview);
        };
        function render(data) {
            status.textContent = data.status + (data.path ? `\n${data.path}` : "");
            candidates = data.candidates ?? [];
            selector.style.display = candidates.length ? "block" : "none";
            selector.replaceChildren();
            for (const take of candidates) {
                const option = document.createElement("option");
                option.value = take.candidate_id;
                option.textContent = takeLabel(take);
                selector.append(option);
            }
            const current = widget("candidate_id");
            const chosen = candidates.find(c => c.packet_path === data.path) ?? candidates.find(c => c.candidate_id === current?.value) ?? candidates.at(-1);
            if (chosen) { selector.value = chosen.candidate_id; if (current) current.value = chosen.candidate_id; }
            preview(data.preview ?? chosen?.preview);
            node.setSize([Math.max(node.size[0], 470), Math.max(node.size[1], 1000)]);
            node.graph?.setDirtyCanvas(true, true);
        }
        async function refresh() {
            const response = await api.fetchApi("/mmh3_media/project", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ action: "state", project_id: "studio::" + project() }),
            });
            const body = await response.json();
            if (!response.ok) throw new Error(body.error ?? response.statusText);
            render(studioView(body));
        }
        function add(label, run) {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = label;
            button.onclick = async () => {
                button.disabled = true;
                try { await run(); }
                catch (error) { status.textContent = String(error?.message ?? error); }
                finally { button.disabled = false; }
            };
            buttons.append(button);
        }
        for (const [action, label] of [["generate", "Generate drafts"], ["accept", "Accept take"], ["retake", "Retake scene"], ["assemble", "Assemble"]]) {
            add(label, async () => {
                const current = widget("action");
                if (!current) return;
                current.value = action;
                await app.queuePrompt(0, 1);
            });
        }
        add("Refresh", refresh);
        add("Open Project Manager", () => {
            node.properties ??= {};
            node.properties.mmh3_project_id = "studio::" + project();
            return openProjectManager(node);
        });
        panel.append(buttons, selector, video, status);
        node.addDOMWidget("studio_review", "studio_review", panel, { serialize: false, hideOnZoom: false });
        // Queued draft steps run as separate prompts; follow every result of this project.
        const listener = ({ detail }) => {
            const data = detail?.output?.mmh3_studio?.at(-1);
            if (data && data.project === project()) render(data);
        };
        api.addEventListener("executed", listener);
        const removed = node.onRemoved;
        node.onRemoved = function () {
            api.removeEventListener("executed", listener);
            return removed?.apply(this, arguments);
        };
    },
});
