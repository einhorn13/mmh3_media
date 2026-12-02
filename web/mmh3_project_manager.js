import { mountComparison } from "./mmh3_project_compare.js";
import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { formatTime, timelineLayout } from "./mmh3_project_view.js";
import { renderStudioProject } from "./mmh3_studio_view.js";
import { button, chainMethod, el, findUpstream, findWidget, setWidgetValue, upstream } from "./mmh3_ui_common.js";

// Retain saved results while the dialog is closed; backend still validates every import.
const savedResults = new Map();

// Compact workflows use H3 Continue and Save Result in place of the detailed nodes.
const PREPARE = new Set(["MMH3H3SegmentPrepare", "MMH3F02Continue"]);
const SAVE = new Set(["MMH3Save", "MMH3F01Save"]);
const find = findUpstream;

// True while the caret sits in a text field of `root`; a re-render would drop the user's keystrokes.
export function isTyping(root, active) {
    return Boolean(active && root?.contains(active) && (active.tagName === "TEXTAREA" ||
        (active.tagName === "INPUT" && !["range", "checkbox", "radio", "button"].includes(active.type))));
}

// One background refresh. It never disables controls; the result is dropped when the
// user typed, acted or changed the project while the request was in flight.
export async function pollOnce({idle, current, fetch, apply}) {
    if (!idle()) return false;
    const before = current();
    const fresh = await fetch();
    if (!idle() || current() !== before) return false;
    apply(fresh);
    return true;
}

// The server places each take under the segment it can fill now: a sibling of the accepted take sits under that segment.
export function takesOf(candidates, target) {
    return candidates.filter(c => (c.segment_id ?? (c.status === "accepted" ? c.accepted_segment_id : c.target_segment_id) ?? "") === target);
}

// Project-wide take search: words in name, prompt or note, or the seed; and a minimum rating.
export function takeMatches(c, query = "", minRating = 0) {
    const text = `${c.name ?? ""} ${c.prompt ?? ""} ${c.note ?? ""} ${c.seed ?? ""}`.toLowerCase();
    return (c.rating ?? 0) >= minRating && query.toLowerCase().split(/\s+/).every(word => text.includes(word));
}

// Acceptance text; later segments rendered from the replaced take are named, not silently invalidated.
export function acceptanceNotice(impact, segments) {
    const diverged = impact.diverged ?? impact.invalidated_segment_ids.map(segment_id => ({segment_id}));
    const index = id => segments.find(s => s.segment_id === id)?.index;
    const name = id => `segment ${(index(id) ?? 0) + 1}`;
    const restored = ((impact.restored_segment_ids ?? []).length
        ? ` ${impact.restored_segment_ids.map(name).join(", ")} continued exactly this take and become accepted again.` : "")
        + (impact.restore_problem ? ` ${impact.restore_problem}` : "");
    if (!diverged.length) return (impact.action === "reroll"
        ? "This replaces the accepted take of this segment. The previous take stays available and can be used again."
        : "This publishes the selected candidate as the accepted head. The previous archive is preserved.") + restored;
    const names = diverged.map(d => `segment ${(d.index ?? index(d.segment_id) ?? 0) + 1}`).join(", ");
    return `Warning: ${names} continued the take being replaced and will no longer match it. ` +
        "They are marked invalidated, not re-rendered; using the current take again later makes them accepted again. " +
        "Their archives are preserved." + restored;
}

// Optional export outputs, both off by default; the request always names both flags.
export const EXPORT_OPTIONS = [["editor_package","Editor package (clips, WAV, EDL/OTIO)"],["subtitles","Subtitles (.srt/.vtt)"]];
export function exportOptions(make = el) {
    const boxes = EXPORT_OPTIONS.map(([key,text]) => {
        const input = make("input"); input.type = "checkbox"; input.checked = false; input.dataset.exportOption = key;
        const label = make("label"); label.append(input, " " + text);
        return [key,input,label];
    });
    return {labels: boxes.map(([, , label]) => label), values: () => Object.fromEntries(boxes.map(([key,input]) => [key,Boolean(input.checked)]))};
}

// Storage cleanup from a report: trash is reversible; emptying it deletes exactly the listed takes after confirm().
export function cleanupPlan(report) {
    const mib = bytes => `${((bytes ?? 0)/1048576).toFixed(2)} MiB`;
    const rejected = report.rejected_ids ?? [], trash = report.trash_ids ?? [];
    return {
        trash: rejected.length ? {ids:[...rejected], label:`Move ${rejected.length} rejected take(s) to trash`} : null,
        empty: trash.length ? {ids:[...trash], label:`Empty trash: delete ${trash.length} take(s), frees ${mib(report.reclaimable_bytes)}`,
            question:`Permanently delete ${trash.length} take(s) from the project trash and free ${mib(report.reclaimable_bytes)}? ` +
                "This cannot be undone. Takes still saved in output/ keep their files there."} : null,
        freed: mib,
    };
}

export async function projectRequest(fetchApi, body, signal) {
    const response = await fetchApi("/mmh3_media/project", {method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify(body), signal});
    // A proxy or server error page is not JSON; report its HTTP status instead of a parse error.
    const value = await response.json().catch(error => { if (response.ok) throw error; return {}; });
    if (!response.ok) { const error = new Error(value.error || `HTTP ${response.status}`); error.status = response.status; throw error; }
    return value;
}

export function configureWorkflow(origin, handoff) {
    const graph = origin.graph;
    const prepares = (graph?._nodes || []).filter(n => PREPARE.has(n.comfyClass));
    const prepare = find(origin, PREPARE) ??
        prepares.find(n => find(upstream(n), "MMH3Load") === origin) ?? (prepares.length === 1 ? prepares[0] : null);
    const source = find(upstream(prepare), "MMH3Load");
    const review = (graph?._nodes || []).find(n => n.comfyClass === "MMH3SegmentReview" && find(upstream(n), PREPARE) === prepare);
    const chains = [prepare, review].map(n => find(upstream(n, "chain_packet"), "MMH3Load"));
    if (!prepare || !source || !review || (handoff.target_segment_id && chains.some(n => !n || n === source)))
        throw new Error("Open the Continue workflow with Source, H3 Continue, Review and separate chain loaders for reroll.");
    // Verify all widgets before changing any graph state.
    const changes = [[source,"file",handoff.source_file],[source,"path_override",""],
        [prepare,"action",handoff.action],[prepare,"target_segment_id",handoff.target_segment_id],
        [prepare,"prompts",handoff.prompts],[prepare,"seed",handoff.seed],[review,"decision","Draft"]];
    if (handoff.target_segment_id) for (const chain of new Set(chains))
        changes.push([chain,"file",handoff.chain_file],[chain,"path_override",""]);
    if (changes.some(([node,name]) => !findWidget(node,name))) throw new Error("Workflow widgets are incomplete.");
    for (const node of graph._nodes || []) if (SAVE.has(node.comfyClass) && find(upstream(node), "MMH3SegmentReview") === review) {
        node.properties ??= {}; node.properties.mmh3_project_id = origin.properties?.mmh3_project_id;
    }
    graph.beforeChange?.();
    try { for (const [node,name,value] of changes) {
        const values = name === "file" && findWidget(node,name).options?.values;
        if (Array.isArray(values) && !values.includes(value)) values.push(value);
        setWidgetValue(app,node,name,value);
    } }
    finally { graph.afterChange?.(); graph.setDirtyCanvas?.(true,true); }
}

export async function openProjectManager(origin, initialFile = "") {
    document.querySelector(".mmh3-project-manager")?.close();
    if (!document.getElementById("mmh3-project-style")) {
        const style = el("style"); style.id = "mmh3-project-style";
        style.textContent = `
        .mmh3-project-manager{width:min(1120px,94vw);max-height:90vh;box-sizing:border-box;overflow:auto;background:#20242b;color:#edf1f5;border:1px solid #596575;border-radius:12px;padding:20px;font:14px/1.5 system-ui}
        .mmh3-project-manager::backdrop{background:#000b}.mmh3-project-manager *{box-sizing:border-box}
        .mmh3-project-manager h2,.mmh3-project-manager h3{margin:0 0 12px}.mmh3-project-manager button,.mmh3-project-manager select,.mmh3-project-manager input,.mmh3-project-manager textarea{background:#303945;color:inherit;border:1px solid #64748b;border-radius:6px;padding:8px;font:inherit;max-width:100%}
        .mmh3-project-manager button{cursor:pointer}.mmh3-project-manager button:disabled{opacity:.45;cursor:default}.mmh3-project-manager button:focus-visible{outline:2px solid #8ac9ff;outline-offset:2px}
        .mmh3-project-toolbar{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px;align-items:center}.mmh3-project-toolbar select{flex:1;min-width:170px}
        .mmh3-project-grid{display:grid;grid-template-columns:minmax(0,1fr);gap:18px}.mmh3-project-list{display:grid;gap:8px;align-content:start}.mmh3-project-list button{text-align:left;overflow-wrap:anywhere}.mmh3-project-list .selected{border-color:#8ac9ff;background:#284665}
        .mmh3-project-grid>*{min-width:0}.mmh3-project-previews>*{min-width:0}
        .mmh3-timeline-scroll{overflow-x:auto;border:1px solid #596575;border-radius:8px;padding:12px;background:#161c24}
        .mmh3-timeline-track{display:flex;width:max-content;gap:4px;align-items:stretch}.mmh3-timeline-clip{position:relative;flex:none;height:116px;overflow:hidden;text-align:left;padding:8px!important;background:#254639!important;border-color:#529b7d!important}
        .mmh3-timeline-clip[aria-pressed=true]{outline:2px solid #8ac9ff;outline-offset:1px}.mmh3-timeline-clip.invalidated{background:#45332f!important;border-color:#c9916c!important}.mmh3-timeline-clip.unknown{border-style:dashed!important}
        .mmh3-timeline-clip strong,.mmh3-timeline-clip small{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.mmh3-timeline-clip img{width:100%;height:42px;object-fit:cover;margin-top:5px;border-radius:3px}.mmh3-timeline-axis{display:flex;width:max-content;margin-bottom:8px;color:#b7c7d9;font-size:12px}.mmh3-timeline-axis span{flex:none}
        .mmh3-take-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px;margin:12px 0}.mmh3-take-card{min-width:0;border:1px solid #596575;border-radius:8px;padding:10px;background:#242d39}.mmh3-take-card.selected{border-color:#8ac9ff;background:#284665}.mmh3-take-card.comparing{box-shadow:inset 0 0 0 2px #bd9fff}.mmh3-take-card img{width:100%;height:108px;object-fit:contain;background:#10151b;border-radius:5px}.mmh3-take-card h4{margin:8px 0 4px;overflow-wrap:anywhere}.mmh3-take-card .mmh3-project-toolbar{margin:8px 0 0}.mmh3-take-card p{margin:5px 0}.mmh3-take-prompt{max-height:4.5em;overflow:auto;white-space:pre-wrap;font-size:12px}.mmh3-take-badge{font-size:12px;color:#b7c7d9}.mmh3-project-manager .mmh3-primary{background:#315577;border-color:#8ac9ff}
        .mmh3-project-previews{display:grid;grid-template-columns:1fr 1fr;gap:10px}.mmh3-project-previews img,.mmh3-project-previews video{width:100%;height:190px;object-fit:contain;background:#10151b;border-radius:6px}
        .mmh3-project-manager label{display:block;margin:10px 0 4px}.mmh3-project-manager textarea{width:100%;height:85px}.mmh3-project-note{color:#b7c7d9;overflow-wrap:anywhere}.mmh3-project-error{color:#ffc09a}.mmh3-project-confirm{padding:14px;margin:12px 0;border:1px solid #d1a266;border-radius:8px;background:#3a3026}
        @media(max-width:700px){.mmh3-project-grid,.mmh3-project-previews{grid-template-columns:minmax(0,1fr)}.mmh3-project-manager{padding:12px}.mmh3-project-previews img,.mmh3-project-previews video{height:150px}}
        `; document.head.append(style);
    }
    const dialog = el("dialog", null, "mmh3-project-manager"); dialog.setAttribute("aria-label", "MMH3 Project Manager");
    const title = el("h2", "Project Manager"), status = el("p", "", "mmh3-project-note"); status.setAttribute("role","status");
    const top = el("div", null, "mmh3-project-toolbar"), content = el("div");
    const projects = el("select"); projects.setAttribute("aria-label","Project");
    const files = el("select"); files.setAttribute("aria-label","Saved archive");
    let data = null, busy = false, closed = false, polling = false, timer, confirmation = null;
    const abort = new AbortController();
    const studioDrafts = new Map();
    const compose = {target:"",prompts:"",seed:Math.floor(Math.random()*4294967295)};
    const view = {zoom:32, filter:"active", compare:[], preview:"", query:"", minRating:0};
    let disposeComparison;
    const queuedRepairs = new Map();
    const pendingSaves = [];
    const operations = new Map();
    const message = (text, error = false) => { status.textContent = text; status.className = error ? "mmh3-project-error" : "mmh3-project-note"; };
    const request = (action, extra = {}) => projectRequest((...args) => api.fetchApi(...args),
        {action,project_id:data?.id,expected_state_digest:data?.state.state_digest,...extra}, abort.signal);
    async function run(action) {
        if (busy || closed) return;
        const disabled = new Map([...dialog.querySelectorAll("button,select,input,textarea")].map(n=>[n,n.disabled]));
        busy = true; disabled.forEach((_,n)=>n.disabled=true);
        try { await action(); }
        catch (error) {
            if (closed) return;
            if (error.status === 409 && data?.kind === "studio" && studioDrafts.size) {
                message("Project changed elsewhere. Your scene edits are preserved; copy them before Refresh.", true);
                return;
            }
            if (error.status === 409 && data) { data = await request("state").catch(() => data); render(); }
            confirmation?.remove(); confirmation = null; message(error.message, true);
        } finally { busy = false; if (!closed) {
            disabled.forEach((wasDisabled,n)=>{if(n.isConnected)n.disabled=wasDisabled;});
            if (pendingSaves.length) queueMicrotask(importSaved);
        } }
    }
    function importSaved() {
        if (busy || closed || !pendingSaves.length) return;
        const saved = pendingSaves.shift();
        if (saved.project_id !== data?.id) return;
        void run(async () => {
            data = await request("state");
            const before = data.candidates.map(c=>c.id);
            data = await request("add",{file:saved.file}); showAddedTake(before); render();
            savedResults.set(saved.project_id,(savedResults.get(saved.project_id)||[]).filter(file=>file!==saved.file));
            message("New take added automatically. Select a candidate, render another take, or accept and continue.");
        });
    }
    const onSaved = event => { if(event.detail.project_id === data?.id){pendingSaves.push(event.detail);importSaved();} };
    window.addEventListener("mmh3-project-saved",onSaved);
    const repairFailed = event => {
        const detail = event.detail || {};
        for (const [id, pending] of queuedRepairs) {
            if (pending.promptId !== detail.prompt_id) continue;
            queuedRepairs.delete(id);
            if (data?.id === pending.projectId) {
                render();
                message(detail.exception_message || "Repair interrupted. The original take is still available.", true);
            }
        }
    };
    api.addEventListener("execution_error", repairFailed);
    api.addEventListener("execution_interrupted", repairFailed);
    async function inventory() {
        const [p,f] = await Promise.all(["projects","batch_files"].map(name => api.fetchApi("/mmh3_media/" + name,{signal:abort.signal})));
        if (!p.ok || !f.ok) throw new Error("Could not load projects and saved archives");
        projects.replaceChildren(new Option("Choose a project…", ""));
        for (const item of await p.json()) projects.add(new Option(item.name + " · " + (item.kind === "studio" ? "Studio" : item.id.slice(0,8)), item.id));
        const previous = files.value || initialFile; files.replaceChildren(new Option("Choose a saved .mmh3…", ""));
        for (const item of (await f.json()).filter(x => x.endsWith(".mmh3") && !x.includes(".mmh3_review/"))) files.add(new Option(item,item));
        if ([...files.options].some(o => o.value === previous)) files.value = previous;
        projects.value = data?.id || origin.properties?.mmh3_project_id || "";
    }
    function mediaUrl(candidateId, segmentId = "") {
        const query = new URLSearchParams({project_id:data.id,v:data.state.state_digest});
        if (candidateId) query.set("candidate_id",candidateId);
        else if (segmentId) query.set("segment_id",segmentId);
        const url = "/mmh3_media/project_media?" + query;
        return api.apiURL?.(url) ?? url;
    }
    function thumbnail(candidateId, segmentId, label) {
        const img = el("img"); img.alt = label; img.loading = "lazy"; img.decoding = "async";
        img.src = mediaUrl(candidateId, segmentId);
        img.onerror = () => img.replaceWith(el("p","Preview unavailable","mmh3-project-note"));
        return img;
    }
    function focusSegment(id) {
        compose.target=id; compose.prompts=""; view.compare=[]; view.preview="";
        render();
        content.querySelector(`[data-segment-id="${CSS.escape(id)}"]`)?.scrollIntoView({block:"nearest",inline:"nearest"});
    }
    function showAddedTake(before) {
        const added = data.candidates.find(c=>!before.includes(c.id));
        if (!added) return;
        compose.target=added.target_segment_id||"";view.preview=added.id;view.compare=[];view.filter="active";
    }
    function previewPane(label, candidateId, segmentId = "") {
        const pane = el("div"), media = el("img"); media.alt = label;
        const url = mediaUrl(candidateId, segmentId);
        media.src = url;
        media.onerror = () => { media.replaceWith(el("p","No cached image preview.")); };
        pane.mediaUrl = url;
        pane.repairSource = {candidate_id:candidateId, segment_id:segmentId};
        pane.loadSavedVideo = (managed = false) => {
            const existing = pane.querySelector("video");
            if (existing) return existing;
            const video = el("video"); video.controls = !managed; video.playsInline = true; video.preload = "metadata";
            video.src = url + "&kind=video";
            if (!managed) video.onerror = () => video.replaceWith(el("p","No decoded video in this archive."));
            pane.replaceChildren(el("h3",label),video);
            return video;
        };
        const play = button("Play saved video", () => pane.loadSavedVideo());
        pane.append(el("h3",label),media,play); return pane;
    }
    // Shared by "Accept selected candidate" and "Use this take"; runs inside run().
    async function confirmAccept(take) {
        const impact = await request("impact",{candidate_id:take.id});
        const expected = data.state.state_digest;
        confirmation?.remove(); confirmation = el("section",null,"mmh3-project-confirm");
        const notice = el("p",acceptanceNotice(impact,data.state.segments));
        if (impact.invalidated_segment_ids.length) notice.className = "mmh3-project-error";
        confirmation.append(el("strong",impact.action === "reroll" ? "Confirm take replacement" : "Confirm acceptance"),notice);
        confirmation.append(button("Confirm acceptance",() => run(async () => {
            const key = data.id + expected + take.id;
            if (!operations.has(key)) operations.set(key,crypto.randomUUID());
            data = await request("accept",{candidate_id:take.id,expected_state_digest:expected,operation_id:operations.get(key)});
            const segment = impact.action === "reroll" ? impact.target_segment_id : "";
            compose.target=segment; compose.prompts=""; compose.seed=Math.floor(Math.random()*4294967295);
            render(); message(impact.invalidated_segment_ids.length
                ? `Take accepted. ${impact.invalidated_segment_ids.length} later segment(s) are invalidated and need rendering again.`
                : segment ? "Take replaced. The previous take stays under this segment and can be used again." : "Candidate accepted. The workflow can now continue from this head.");
        })),button("Cancel",() => { confirmation.remove(); confirmation = null; }));
        (content.querySelector("[data-take-detail]") || content).append(confirmation);
        confirmation.scrollIntoView?.({block:"nearest"});
    }
    function render() {
        disposeComparison?.(); disposeComparison = null;
        content.querySelectorAll("video").forEach(v=>v.pause());
        confirmation = null; content.replaceChildren();
        sourcebar.style.display = data?.kind === "studio" ? "none" : "";
        if (!data) { content.append(el("p","Choose an existing project or create one from a saved accepted segment.")); return; }
        origin.properties ??= {}; origin.properties.mmh3_project_id = data.id;
        projects.value = data.id;
        if (data.kind === "studio") {
            renderStudioProject(content, data, {request, run, drafts:studioDrafts, update(value){data=value;render();}, apiURL:url=>api.apiURL(url),
                async generate(action){
                    const studio=(origin.comfyClass==="MMH3LongVideoStudio" ? origin : app.graph._nodes.find(n=>n.comfyClass==="MMH3LongVideoStudio" && n.widgets?.find(w=>w.name==="project")?.value===data.name));
                    if(!studio)throw new Error("Open the Studio workflow for this project to generate or assemble.");
                    studio.widgets.find(w=>w.name==="project").value=data.name;
                    studio.widgets.find(w=>w.name==="action").value=action;
                    await app.queuePrompt(0,1);message("Studio operation submitted. Refresh after completion.");
                }});
            return;
        }
        if (compose.target && !data.state.segments.some(s=>s.segment_id===compose.target && s.status==="accepted")) compose.target="";
        const grid = el("div",null,"mmh3-project-grid"), timeline = el("section"), detail = el("div"); detail.dataset.takeDetail = "";
        timeline.setAttribute("aria-label","Visual segment timeline");
        const timelineTools=el("div",null,"mmh3-project-toolbar");
        const zoom=el("input"); zoom.type="range"; zoom.min="16"; zoom.max="96"; zoom.value=String(view.zoom); zoom.setAttribute("aria-label","Timeline zoom");
        zoom.onchange=()=>{view.zoom=Number(zoom.value);render();};
        timelineTools.append(el("h3","Timeline"),el("span",`${formatTime(data.timeline?.duration_seconds)} · ${data.state.segments.filter(s=>s.status==="accepted").length} accepted segments`),el("label","Zoom"),zoom);
        const scroll=el("div",null,"mmh3-timeline-scroll"), axis=el("div",null,"mmh3-timeline-axis"),track=el("div",null,"mmh3-timeline-track");
        track.setAttribute("role","group");track.setAttribute("aria-label","Segments in order");
        const slots=timelineLayout(data.timeline?.slots || data.state.segments.map(s=>({...s,revision:s.active_revision})),view.zoom);
        for(const s of slots){
            const active=s.status==="accepted", count=takesOf(data.candidates,s.segment_id).filter(c=>!c.stale && c.status==="review").length;
            const clip=button("",()=>{if(active)focusSegment(s.segment_id);else message("This segment was invalidated by a replacement. Its archives remain available in project storage.");});
            clip.className=`mmh3-timeline-clip ${active?"":"invalidated"} ${s.timingKnown?"":"unknown"}`;clip.style.width=`${s.width}px`;
            clip.dataset.segmentId=s.segment_id;clip.setAttribute("aria-pressed",String(compose.target===s.segment_id));
            clip.title=`Segment ${s.index+1} · ${s.status} · revision ${s.revision} · ${formatTime(s.duration_seconds)} · ${s.scene_id}`;
            clip.setAttribute("aria-label",clip.title);
            clip.append(el("strong",`Segment ${s.index+1} · r${s.revision}`),el("small",`${s.status}${count?` · ${count} takes`:""}`));
            if(s.available && active)clip.append(thumbnail("",s.segment_id,`Segment ${s.index+1}`));
            else clip.append(el("small",active?"Attach archive for preview":"Invalidated"));
            const tick=el("span",s.start_seconds!=null?formatTime(s.start_seconds):"—");tick.style.width=`${s.width+4}px`;axis.append(tick);track.append(clip);
        }
        const next=button("+ Next segment",()=>focusSegment(""));next.className="mmh3-timeline-clip unknown";next.style.width="150px";next.dataset.segmentId="";next.setAttribute("aria-pressed",String(!compose.target));track.append(next);
        track.onkeydown=event=>{if(!["ArrowLeft","ArrowRight","Home","End"].includes(event.key))return;const buttons=[...track.querySelectorAll("button")],i=buttons.indexOf(document.activeElement);if(i<0)return;event.preventDefault();buttons[event.key==="Home"?0:event.key==="End"?buttons.length-1:Math.max(0,Math.min(buttons.length-1,i+(event.key==="ArrowRight"?1:-1)))].focus();};
        scroll.append(axis,track);timeline.append(timelineTools,scroll,el("p","Click a segment to inspect its takes or prepare a replacement. Width shows new video duration; repeated context is removed. Dashed clips have unavailable timing.","mmh3-project-note"));
        const target = el("select"); target.setAttribute("aria-label","Render action"); target.add(new Option("Continue from accepted head", ""));
        for (const s of data.state.segments) {
            if (s.status === "accepted") target.add(new Option(`Reopen segment ${s.index + 1}`,s.segment_id));
        }
        target.value=compose.target; target.onchange=()=>focusSegment(target.value);
        const scoped=takesOf(data.candidates,compose.target);
        view.compare=view.compare.filter(id=>scoped.some(c=>c.id===id && c.status!=="trashed"));
        const selected = scoped.find(c => c.selected && c.status === "review" && !c.stale);
        const inspected = scoped.find(c=>c.id===view.preview && c.status!=="trashed") || selected;
        const focused=data.state.segments.find(s=>s.segment_id===compose.target);
        detail.append(el("h3",data.state.name));
        detail.append(el("h3",focused?`Segment ${focused.index+1} · choose a take`:"Next segment · choose a take"));
        const previews = el("div",null,"mmh3-project-previews");
        if(view.compare.length===2){for(const [i,id] of view.compare.entries()){const c=scoped.find(c=>c.id===id);previews.append(previewPane(`${i?"B":"A"}: ${c.name} · seed ${c.seed}`,id));}}
        else {previews.append(previewPane(focused?`Accepted segment ${focused.index+1}`:"Accepted head","",compose.target));if(inspected)previews.append(previewPane(`Preview: ${inspected.name} · seed ${inspected.seed}`,inspected.id));}
        detail.append(previews);
        const compareTools=el("div",null,"mmh3-project-toolbar");
        compareTools.append(el("span",view.compare.length?`${view.compare.length}/2 takes pinned for A/B comparison`:"Pin two takes for A/B comparison."),
            button("Clear A/B",()=>{view.compare=[];render();}));
        if (previews.children.length === 2) {
            const repair = {
                preview: fields => request("repair_preview", fields),
                async queue(plan, source) {
                    const projectId = data.id;
                    const response = await api.fetchApi("/prompt", {method:"POST", headers:{"Content-Type":"application/json"},
                        body:JSON.stringify({prompt:plan.prompt, client_id:api.clientId})});
                    const result = await response.json();
                    if (!response.ok || !result.prompt_id) throw new Error(result.error?.message || "Could not queue repair");
                    queuedRepairs.set(plan.repair_id, {projectId, source, promptId:result.prompt_id});
                    message("Repair queued. The new draft will appear here after saving.");
                },
            };
            const launch = button("Open frame comparison", () => {
                launch.remove();
                disposeComparison = mountComparison([...previews.children], compareTools, repair);
            });
            if (view.compare.length === 2) disposeComparison = mountComparison([...previews.children], compareTools, repair);
            else compareTools.append(launch);
        }
        detail.append(compareTools);
        const filter=el("select");filter.setAttribute("aria-label","Take filter");for(const [value,label] of [["active","Usable takes"],["all","All takes · including history"],["rejected","Rejected takes"]])filter.add(new Option(label,value));filter.value=view.filter;filter.onchange=()=>{view.filter=filter.value;render();};
        const search=el("input");search.type="search";search.placeholder="Search all takes: prompt, note, seed";search.setAttribute("aria-label","Search takes");search.value=view.query;
        search.onchange=()=>{view.query=search.value.trim();render();};
        const stars=el("select");stars.setAttribute("aria-label","Minimum rating");for(let n=0;n<=5;n++)stars.add(new Option(n?`${"★".repeat(n)} and up`:"Any rating",String(n)));stars.value=String(view.minRating);
        stars.onchange=()=>{view.minRating=Number(stars.value);render();};
        detail.append(filter,search,stars);
        const candidates = el("div",null,"mmh3-take-grid");
        const searching=Boolean(view.query||view.minRating);
        const visible=(searching?data.candidates:scoped).filter(c=>takeMatches(c,view.query,view.minRating)).filter(c=>view.filter==="all" || (view.filter==="rejected"?c.status==="rejected":!c.stale && ["review","accepted"].includes(c.status)));
        if (!visible.length) candidates.append(el("p","No takes in this view. Render another take or add a saved draft."));
        for (const c of visible) {
            const card=el("article",null,`mmh3-take-card${c.selected?" selected":""}${view.compare.includes(c.id)?" comparing":""}`);card.dataset.candidateId=c.id;
            if(c.status!=="trashed")card.append(thumbnail(c.id,"",c.name));
            const history=(c.accepted_history||[]).map(h=>`r${h.revision}`).join(", ");
            card.append(el("h4",c.name),el("span",`${c.selected?"Selected · ":""}${c.stale?"Stale · ":""}${c.status}${history?` · was accepted ${history}`:""} · seed ${c.seed}${searching?` · segment ${(data.state.segments.find(s=>s.segment_id===c.segment_id)?.index??-1)+1||"new"}`:""}`,"mmh3-take-badge"),el("p",c.prompt||"Inherited prompt","mmh3-take-prompt"));
            if(c.status!=="trashed"){
                const save=(changes)=>run(async()=>{data=await request("annotate",{candidate_id:c.id,rating:c.rating??0,note:c.note??"",...changes});render();});
                const rate=el("select");rate.setAttribute("aria-label","Rating");for(let n=0;n<=5;n++)rate.add(new Option(n?"★".repeat(n):"No rating",String(n)));rate.value=String(c.rating??0);rate.onchange=()=>save({rating:Number(rate.value)});
                const note=el("input");note.maxLength=2000;note.placeholder="Note";note.setAttribute("aria-label","Note");note.value=c.note??"";note.onchange=()=>save({note:note.value});
                card.append(el("div",null,"mmh3-project-toolbar"));card.lastChild.append(rate,note);
            }
            const row = el("div",null,"mmh3-project-toolbar");
            if(c.status!=="trashed")row.append(button("Preview",()=>{view.preview=c.id;view.compare=[];render();}),button(view.compare.includes(c.id)?"Unpin A/B":"Pin A/B",()=>{view.compare=view.compare.includes(c.id)?view.compare.filter(id=>id!==c.id):[...view.compare.slice(-1),c.id];render();}));
            if (c.switchable && c.status !== "trashed") {
                const use = button("Use this take",() => run(async () => {
                    if (!c.selected || c.status !== "review") data = await request("select",{candidate_id:c.id});
                    view.preview=c.id; view.compare=[]; render();
                    await confirmAccept(data.candidates.find(take=>take.id===c.id));
                }));
                use.className="mmh3-primary"; use.title="Accept this already rendered take for its segment. No rendering."; row.append(use);
            }
            if (!c.stale && !["accepted","trashed"].includes(c.status)) {
                const choose = button(c.selected ? "Selected" : "Select",() => run(async () => { data = await request("select",{candidate_id:c.id});view.preview=c.id;view.compare=[]; render(); }));
                choose.className="mmh3-primary"; row.append(choose);
                if (c.status !== "rejected") row.append(button("Reject",() => run(async () => { data = await request("reject",{candidate_id:c.id}); render(); })));
            }
            card.append(row);candidates.append(card);
        }
        detail.append(candidates);
        const branchName = el("input"); branchName.placeholder = "Branch name (optional)"; branchName.setAttribute("aria-label","Branch name");
        const branchSource = el("select"); branchSource.setAttribute("aria-label","Branch source");
        branchSource.add(new Option("Accepted head", "head"));
        branchSource.add(new Option("Saved historical segment (archive above)", "saved"));
        for (const candidate of data.candidates.filter(c => c.status !== "trashed")) branchSource.add(new Option(`Candidate: ${candidate.name} · ${candidate.status}`, candidate.id));
        const branchTools=el("details");branchTools.append(el("summary","Independent branch"));detail.append(branchTools);
        branchTools.append(branchName,branchSource,button("Preview branch",() => run(async () => {
            const source = branchSource.value;
            const args = {candidate_id:source === "head" || source === "saved" ? "" : source,
                source_file:source === "saved" ? files.value : "", name:branchName.value};
            if (source === "saved" && !args.source_file) throw new Error("Choose a saved historical archive above.");
            const preview = await request("branch_preview",args);
            const expected = data.state.state_digest;
            const operationId = crypto.randomUUID();
            confirmation?.remove(); confirmation = el("section",null,"mmh3-project-confirm");
            confirmation.append(el("strong","Create independent branch"),el("p",`${preview.description} Source archive: ${(preview.source_archive_bytes / 1048576).toFixed(1)} MiB. The copy requires additional disk space.`),
                button("Confirm branch",() => run(async () => {
                    data = await request("branch",{...args,expected_state_digest:expected,source_sha256:preview.source_sha256,operation_id:operationId});
                    await inventory(); render(); message("Independent branch created and opened. Source project preserved.");
                })),button("Cancel",() => { confirmation.remove(); confirmation = null; }));
            detail.append(confirmation);
        })));
        if (selected) detail.append(button("Accept selected candidate",() => run(() => confirmAccept(selected))));
        const prompt = el("textarea"); prompt.setAttribute("aria-label","Segment prompts"); prompt.placeholder = "Blank inherits the saved prompt plan";
        prompt.value=compose.prompts; prompt.oninput=()=>{compose.prompts=prompt.value;};
        const seed = el("input"); seed.type = "number"; seed.min = "0"; seed.max = "4294967295"; seed.value = String(compose.seed); seed.setAttribute("aria-label","Seed");
        seed.oninput=()=>{compose.seed=Number(seed.value);};
        async function prepare(queue = false, newSeed = false) {
            if (queue && typeof app.queuePrompt !== "function") throw new Error("Queue API is unavailable in this frontend. Use Prepare in workflow and the normal Queue button.");
            if(newSeed){compose.seed=Math.floor(Math.random()*4294967295);seed.value=String(compose.seed);}
            const handoff=await request("handoff",{target_segment_id:target.value,parent_file:files.value,prompts:prompt.value,seed:Number(seed.value)});
            configureWorkflow(origin,handoff);
            if(queue){
                const queued=await app.queuePrompt(0,1);
                if(queued===false)throw new Error("The frontend did not queue this workflow. Check its validation errors.");
                message("Render submitted to the current F04 workflow. A saved draft will appear here automatically; acceptance remains your choice.");
            }
            else message("Workflow prepared in Draft mode. Use Queue to render; its saved draft will be added here automatically.");
        }
        detail.append(el("h3","Render another segment or take"),target,el("label","Prompts"),prompt,el("label","Seed"),seed,
            el("p","Render keeps the accepted chain unchanged. Reopen finds its saved parent automatically; for imported history, attach missing accepted archives below.","mmh3-project-note"),
            button("Prepare in workflow",() => run(()=>prepare())),
            button("Render draft",() => run(()=>prepare(true))),
            button("Render another take · new seed",() => run(()=>prepare(true,true))));
        detail.append(el("h3","Assemble final video"),
            button("Attach saved accepted segment",() => run(async()=>{data=await request("attach_segment",{file:files.value});render();message("Saved segment attached. It is available for automatic parent lookup and assembly.");})),
            button("Preview final assembly",() => run(async()=>{
                const plan=await request("assembly_preview");
                confirmation?.remove(); confirmation=el("section",null,"mmh3-project-confirm");
                confirmation.append(el("strong",`${plan.segments.length} accepted segment(s) · ${plan.duration_seconds.toFixed(2)} seconds`),el("p",plan.policy));
                for(const segment of plan.segments)confirmation.append(el("div",`Segment ${segment.index+1} · r${segment.revision} · ${segment.owned_frames} frames · remove ${segment.video_trim_start_frame} context frames`));
                for(const error of plan.errors)confirmation.append(el("p",error,"mmh3-project-error"));
                const extras=exportOptions();
                if(plan.ready)confirmation.append(...extras.labels,button("Assemble and save MP4",()=>run(async()=>{
                    message("Assembling accepted video and audio. Encoding may take several minutes.");
                    const result=await request("export",{expected_state_digest:plan.state_digest,assembly_digest:plan.assembly_digest,...extras.values()});
                    const link=el("a","Download final video");link.style.color="#8ac9ff";
                    const url="/mmh3_media/project_export?"+new URLSearchParams({project_id:data.id,export_id:result.export_id});
                    link.href=api.apiURL?.(url)??url;link.download="final.mp4";
                    confirmation.replaceChildren(el("p",`Saved: ${result.filename}`),link);
                    message("Final video saved. The accepted chain and source archives are preserved.");
                })));
                detail.append(confirmation);
            })));
        detail.append(el("h3","Project storage"),button("Clear conditioning memory",()=>run(async()=>{const response=await api.fetchApi("/mmh3_media/conditioning_memory",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});if(!response.ok)throw new Error("Could not clear conditioning memory");message("Conditioning memory cleared. The next render will prepare it again.");})),button("Save portable .mmh3 snapshot",() => run(async () => {
            const snapshot = await request("snapshot");
            const link = el("a", "Download project snapshot"); link.style.color = "#8ac9ff";
            const url = "/mmh3_media/project_snapshot?" + new URLSearchParams({project_id:data.id,snapshot_id:snapshot.snapshot_id});
            link.href = api.apiURL?.(url) ?? url; link.download = "project.mmh3";
            detail.append(link); message("Portable snapshot saved with the current review state.");
        })),button("Inspect storage",() => run(async () => {
            const report = await request("storage");
            confirmation?.remove(); confirmation = el("section",null,"mmh3-project-confirm");
            confirmation.append(el("strong","Storage report"),el("p",report.policy));
            for (const [kind,bytes] of Object.entries(report.bytes)) confirmation.append(el("div",`${kind}: ${(bytes/1048576).toFixed(2)} MiB`));
            for (const item of report.candidates) {
                const row = el("div",null,"mmh3-project-toolbar");
                row.append(el("span",`${item.name}: ${(item.bytes/1048576).toFixed(2)} MiB${item.protected ? " · protected by acceptance or snapshot" : ""}${item.linked_outside ? " · same file as its save in output/" : ""}${!item.integrity_ok ? " · missing file" : ""}`));
                if (item.can_trash || item.can_restore) row.append(button(item.can_restore ? "Restore rejected candidate" : "Move rejected candidate to trash",() => run(async () => {
                    data = await request(item.can_restore ? "restore" : "trash",{candidate_id:item.id,
                        expected_state_digest:report.state_digest,storage_digest:report.storage_digest});
                    render(); message(item.can_restore ? "Candidate restored as rejected." : "Candidate moved to trash. Its archive is preserved; disk usage is unchanged.");
                })));
                confirmation.append(row);
            }
            const cleanup = cleanupPlan(report), digests = {expected_state_digest:report.state_digest,storage_digest:report.storage_digest};
            if (cleanup.trash) confirmation.append(button(cleanup.trash.label,() => run(async () => {
                data = await request("trash_rejected",digests);
                render(); message("Rejected takes moved to trash. They can be restored; disk usage is unchanged.");
            })));
            if (cleanup.empty) confirmation.append(button(cleanup.empty.label,() => run(async () => {
                if (!window.confirm(cleanup.empty.question)) return;
                const result = await request("empty_trash",{...digests,candidate_ids:cleanup.empty.ids});
                data = result; render(); message(`Deleted ${result.deleted_ids.length} take(s) from the trash; freed ${cleanup.freed(result.freed_bytes)}.`);
            })));
            detail.append(confirmation);
        })));
        grid.append(timeline,detail); content.append(grid);
    }
    projects.onchange = () => run(async () => { if (!projects.value) return; compose.target="";view.preview="";view.compare=[]; data = await request("state",{project_id:projects.value}); studioDrafts.clear(); render(); message("Project loaded."); });
    top.append(projects,button("Refresh",() => run(async () => { await inventory(); if(data) data=await request("state"); studioDrafts.clear(); render(); message("Refreshed."); })),button("Close",() => dialog.close()));
    const sourcebar = el("div",null,"mmh3-project-toolbar");
    sourcebar.append(files,button("Create from accepted archive",() => run(async () => { data=await request("create",{file:files.value}); await inventory(); render(); message("Project created. Original archive preserved."); })),
        button("Add saved draft",() => run(async () => { if(!data) throw new Error("Choose a project first.");const before=data.candidates.map(c=>c.id); data=await request("add",{file:files.value});showAddedTake(before); render(); message("Candidate added. Select it to compare and accept."); })));
    dialog.append(title,top,sourcebar,status,content); document.body.append(dialog); dialog.showModal(); render();
    dialog.addEventListener("close",() => {
        closed=true;abort.abort();disposeComparison?.();clearInterval(timer);
        window.removeEventListener("mmh3-project-saved",onSaved);
        api.removeEventListener("execution_error", repairFailed);
        api.removeEventListener("execution_interrupted", repairFailed);
        dialog.querySelectorAll("video").forEach(v=>v.pause());dialog.remove();
    },{once:true});
    await run(async () => {
        await inventory(); if(projects.value) data=await request("state",{project_id:projects.value}); render();
        for(const file of savedResults.get(data?.id)||[])pendingSaves.push({project_id:data.id,file});
    });
    const poll = () => pollOnce({
        idle: () => !busy && !closed && !polling && Boolean(data) && !studioDrafts.size && !isTyping(dialog, document.activeElement),
        current: () => data,
        fetch: async () => { polling = true; try { return await request("state"); } finally { polling = false; } },
        apply(fresh) {
            const repaired=fresh.candidates?.find(take=>queuedRepairs.get(take.repair_id)?.projectId===fresh.id);
            if(repaired){
                const {source}=queuedRepairs.get(repaired.repair_id); queuedRepairs.delete(repaired.repair_id);
                data=fresh; compose.target=repaired.target_segment_id||""; view.preview=repaired.id;
                view.compare=source.candidate_id?[source.candidate_id,repaired.id]:[];
                render();message("Repair ready. Compare the new draft, then select or accept it.");
            }else if(fresh.state.state_digest!==data.state.state_digest){data=fresh;render();message("Project changed elsewhere. Review the refreshed state before acting.");}
        },
    }).catch(error => { if (!closed && !busy) message(error.message, true); });
    if (!closed) timer=setInterval(poll,15000);
}

app.registerExtension({name:"mmh3.media.project_manager",nodeCreated(node){
    if(!["MMH3Load","MMH3Save","MMH3F01Save","MMH3SegmentReview"].includes(node.comfyClass))return;
    let saved="";
    chainMethod(node,"onExecuted",message=>{
        const file=message?.mmh3_saved?.[0]?.file; saved=file||saved;
        if(file && SAVE.has(node.comfyClass) && node.properties?.mmh3_project_id) {
            const id=node.properties.mmh3_project_id;
            savedResults.set(id,[...new Set([...(savedResults.get(id)||[]),file])]);
            window.dispatchEvent(new CustomEvent("mmh3-project-saved",{detail:{file,project_id:node.properties.mmh3_project_id}}));
        }
    });
    const open=button("Open Project Manager",()=>void openProjectManager(node,saved||node.widgets?.find(w=>w.name==="file")?.value||""));
    node.addDOMWidget("mmh3_project_manager","button",open,{serialize:false,getMinHeight:()=>34,getMaxHeight:()=>34});
}});
