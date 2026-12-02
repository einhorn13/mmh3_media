import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { button, el } from "./mmh3_ui_common.js";

// Sidebar progress for F18 runner checkpoints in the output folder. Pause and
// Cancel write the runner's control file, exactly like `--request` from a terminal.
const POLL_VISIBLE_MS = 3000;
const POLL_HIDDEN_MS = 15000;
const STATUS_COLORS = {running: "#7fd3ff", completed: "#a5d6a7", needs_review: "#ffd180",
    needs_retry: "#ff8a80", cancelled: "#b0bec5", planned: "#b0bec5"};

function ago(seconds) {
    if (seconds < 60) return `${Math.round(seconds)} s ago`;
    if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
    return `${(seconds / 3600).toFixed(1)} h ago`;
}

function styles() {
    if (document.getElementById("mmh3-runner-style")) return;
    const style = document.createElement("style");
    style.id = "mmh3-runner-style";
    style.textContent = `
.mmh3-runs{display:flex;flex-direction:column;gap:8px;padding:10px;font:12px sans-serif;color:var(--fg-color,#e5eaed)}
.mmh3-runs header{display:flex;justify-content:space-between;align-items:center;gap:6px}
.mmh3-runs .hint{color:#9fb0bd;line-height:1.4}
.mmh3-run{border:1px solid #4d5963;border-radius:8px;padding:8px;display:flex;flex-direction:column;gap:5px;background:rgba(0,0,0,.15)}
.mmh3-run .title{font-weight:600;word-break:break-all}
.mmh3-run .meta{color:#9fb0bd}
.mmh3-run .bar{height:6px;border-radius:3px;background:#2c343b;overflow:hidden}
.mmh3-run .bar>div{height:100%;background:#7fd3ff;transition:width .4s}
.mmh3-run .pill{display:inline-block;padding:1px 7px;border-radius:9px;color:#111;font-weight:600;margin-right:6px}
.mmh3-run .error{color:#ff8a80;white-space:pre-wrap;max-height:60px;overflow:auto}
.mmh3-run .actions{display:flex;gap:5px;flex-wrap:wrap}
.mmh3-runs button{cursor:pointer;border:1px solid #666;background:#292d33;color:inherit;border-radius:5px;padding:3px 9px}
.mmh3-runs button:disabled{opacity:.45;cursor:default}`;
    document.head.append(style);
}

function duration(seconds) {
    if (seconds < 90) return `${Math.round(seconds)} s`;
    if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
    return `${(seconds / 3600).toFixed(1)} h`;
}

// Last seen status per checkpoint; a change into a terminal status raises one notice.
const lastStatus = new Map();
const NOTIFY = {completed: ["success", "finished"], needs_retry: ["error", "stopped with failed jobs"]};

function notifyTransitions(runs) {
    for (const run of runs) {
        const before = lastStatus.get(run.path);
        lastStatus.set(run.path, run.status);
        const notice = NOTIFY[run.status];
        if (!notice || before === undefined || before === run.status) continue;
        const detail = `${run.path} ${notice[1]} (${run.finished}/${run.total})`;
        app.extensionManager?.toast?.add?.({severity: notice[0], summary: "MMH3 runner", detail, life: 8000});
        if (typeof Notification !== "undefined" && Notification.permission === "granted") {
            try { new Notification("MMH3 runner", {body: detail, tag: `mmh3-run-${run.path}`}); } catch { /* unsupported context */ }
        }
    }
}

async function control(path, action, extra = {}) {
    const response = await api.fetchApi("/mmh3_media/runners/control", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({path, action, ...extra}),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    return data;
}

function card(run, refresh, setStatus) {
    const root = el("div", null, "mmh3-run");
    root.append(el("div", run.path, "title"));
    const line = el("div");
    const pill = el("span", (run.status || "unknown").replace("_", " "), "pill");
    pill.style.background = STATUS_COLORS[run.status] ?? "#b0bec5";
    const counts = run.counts ?? {};
    line.append(pill, `${run.finished}/${run.total} done`,
        ...["running", "review", "failed", "pending"].filter(key => counts[key]).map(key => ` · ${counts[key]} ${key}`));
    root.append(line);
    const bar = el("div", null, "bar"), fill = el("div");
    fill.style.width = `${Math.round((run.progress ?? 0) * 100)}%`;
    bar.append(fill);
    bar.setAttribute("role", "progressbar");
    bar.setAttribute("aria-valuenow", String(Math.round((run.progress ?? 0) * 100)));
    root.append(bar);
    if (run.running) root.append(el("div", `Now: ${run.running.label} · attempt ${run.running.attempts ?? "?"}`, "meta"));
    if (run.status !== "completed" && (counts.pending || counts.failed || counts.running)) {
        root.append(el("div", run.eta_seconds == null ? "ETA: after the first finished segment"
            : `ETA ≈ ${duration(run.eta_seconds)} (median of measured segments)`, "meta"));
    }
    const controlText = {pause: "pause requested — finishes the current segment", cancel: "cancel requested",
        run: "running allowed", unknown: "control file unreadable"}[run.control] ?? run.control;
    root.append(el("div", `Updated ${ago(run.updated_seconds_ago)} · ${controlText}`, "meta"));
    if (run.last_error) root.append(el("div", `${run.last_error.label}: ${run.last_error.message}`, "error"));
    const actions = el("div", null, "actions");
    const act = (label, action, confirmText) => {
        const item = button(label, async () => {
            if (confirmText && !confirm(confirmText)) return;
            item.disabled = true;
            try {
                await control(run.path, action);
                setStatus(`${label} sent to ${run.path}`);
            } catch (error) {
                setStatus(`${label} failed: ${error.message}`);
            }
            await refresh();
        }, `${label} ${run.path}`);
        return item;
    };
    const active = !["completed", "cancelled"].includes(run.status);
    const pause = act("Pause", "pause");
    pause.disabled = !active || run.control !== "run";
    const resume = act("Resume", "resume");
    resume.disabled = run.control === "run";
    const cancel = act("Cancel", "cancel", "Cancel this runner's current prompt and stop? Completed segments are kept.");
    cancel.disabled = !active || run.control === "cancel";
    actions.append(pause, resume, cancel);
    root.append(actions);
    const takes = run.retakeable ?? [];
    if (takes.length && run.status !== "running") {
        const retake = el("div", null, "actions");
        const select = document.createElement("select");
        select.setAttribute("aria-label", `Accepted segment to retake in ${run.path}`);
        for (const take of takes) {
            const option = document.createElement("option");
            option.value = take.job_id;
            option.textContent = take.label;
            select.append(option);
        }
        const go = button("Retake", async () => {
            const label = select.selectedOptions[0]?.textContent ?? select.value;
            if (!confirm(`Reopen ${label}? Its accepted take is kept as a candidate; restart the runner to generate a new one. ` +
                "Neighbouring segments are not regenerated.")) return;
            go.disabled = true;
            try {
                const result = await control(run.path, "reopen", {job_id: select.value});
                setStatus(result.state === "review"
                    ? `${label} is back in review: accept an earlier take or reroll it, then start the runner again`
                    : `${label} reopened; start the runner again to retake it`);
            } catch (error) {
                setStatus(`Retake failed: ${error.message}`);
            }
            await refresh();
        }, `Retake one accepted segment of ${run.path}`);
        retake.append(select, go);
        root.append(retake);
    }
    return root;
}

function mount(container) {
    styles();
    const root = el("div", null, "mmh3-runs");
    const header = el("header");
    const title = el("strong", "MMH3 runner progress");
    const status = el("span", "", "hint");
    status.setAttribute("role", "status");
    const refreshButton = button("Refresh", () => void refresh(true), "Search output for runner checkpoints");
    header.append(title, refreshButton);
    if (typeof Notification !== "undefined" && Notification.permission === "default") {
        const ask = button("Notify me", async () => {
            await Notification.requestPermission().catch(() => "denied");
            ask.remove();
        }, "Show a desktop notification when a runner finishes or fails");
        header.append(ask);
    }
    const hint = el("div", "Runner checkpoints found in the output folder. Pause finishes the current segment; " +
        "Resume clears a pause request (a runner that already exited must be started again from the terminal).", "hint");
    const list = el("div");
    list.style.cssText = "display:flex;flex-direction:column;gap:8px";
    root.append(header, hint, status, list);
    container.replaceChildren(root);
    let timer = null, busy = false;
    const setStatus = text => { status.textContent = text; };
    async function refresh(rescan = false) {
        if (busy) return;
        busy = true;
        try {
            const response = rescan
                ? await api.fetchApi("/mmh3_media/runners/rescan", {method: "POST"})
                : await api.fetchApi("/mmh3_media/runners");
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
            const runs = data.runners ?? [];
            notifyTransitions(runs);
            list.replaceChildren(...(runs.length ? runs.map(run => card(run, refresh, setStatus))
                : [el("div", "No runner checkpoints yet. Start one with automation_runner.py.", "hint")]));
        } catch (error) {
            setStatus(`Runner list unavailable: ${error.message}`);
        } finally {
            busy = false;
        }
    }
    const schedule = () => {
        clearTimeout(timer);
        if (!root.isConnected) return; // The tab was closed: stop polling.
        timer = setTimeout(async () => { await refresh(); schedule(); },
            document.hidden ? POLL_HIDDEN_MS : POLL_VISIBLE_MS);
    };
    void refresh().then(schedule);
}

app.registerExtension({
    name: "mmh3.media.runner.panel",
    setup() {
        const manager = app.extensionManager;
        if (typeof manager?.registerSidebarTab !== "function") {
            console.info("[MMH3] This ComfyUI frontend has no sidebar tabs; runner panel disabled.");
            return;
        }
        manager.registerSidebarTab({
            id: "mmh3-runners", icon: "pi pi-play-circle", title: "MMH3 Runs",
            tooltip: "MMH3 runner progress (pause / cancel)", type: "custom", render: mount,
        });
    },
});
