import { button, el } from "./mmh3_ui_common.js";

// A shared tick marks every presentation change in either take, including VFR.
export function sharedFrames(takes, end) {
    return [...new Set(takes.flatMap(take => take.frames.filter(time => time < end)))].sort((a,b) => a-b);
}

export function frameAt(frames, time) {
    let low = 0, high = frames.length;
    while (low < high) {
        const mid = Math.floor((low + high) / 2);
        if (frames[mid] <= time) low = mid + 1;
        else high = mid;
    }
    return Math.max(0, low - 1);
}

function addRepairControls(toolbar, repair, panes, takes, playhead, stop, status, signal) {
    const openRepair = button("Repair this interval…", () => {
        stop();
        openRepair.remove();
        const form = el("div", null, "mmh3-project-toolbar");
        const side = el("select");
        side.setAttribute("aria-label", "Take to repair");
        side.add(new Option("Repair A", "0")); side.add(new Option("Repair B", "1"));
        side.selectedIndex = 1;
        const interval = el("output"), prompt = el("input"), audioLabel = el("label");
        prompt.placeholder = "Edit prompt (optional)";
        prompt.setAttribute("aria-label", "Edit prompt");
        const keep = el("input"); keep.type = "checkbox"; keep.checked = true;
        audioLabel.append(keep, " Keep source audio");
        let first, last, plan, version = 0, queued = false;
        const submit = button("Preview repair", async () => {
            if (queued) return;
            const request = ++version, which = Number(side.value);
            submit.disabled = true;
            try {
                if (plan) {
                    queued = true;
                    await repair.queue(plan, panes[which].repairSource);
                    submit.textContent = "Repair queued";
                    for (const control of form.querySelectorAll("button,select,input")) control.disabled = true;
                    return;
                }
                const preview = await repair.preview({...panes[which].repairSource, first, last,
                    display_frames:takes[which].frames.length, keep_audio:keep.checked, prompt:prompt.value});
                if (request !== version || signal.aborted) return;
                plan = preview;
                interval.textContent += ` · effective ${(plan.first/plan.fps).toFixed(3)}–${(plan.last/plan.fps).toFixed(3)} s`;
                submit.textContent = "Generate repaired take";
            } catch (error) {
                queued = false;
                if (request === version) status.textContent = error.message;
            } finally { if (request === version && !queued) submit.disabled = !(first < last); }
        });
        function mark() {
            version++; plan = null; submit.textContent = "Preview repair";
            submit.disabled = !(first < last);
            interval.textContent = `Frames ${first == null ? "…" : first+1}–${last ?? "…"}`;
        }
        const current = () => frameAt(takes[Number(side.value)].frames, playhead());
        const start = button("Set start here", () => {first = current(); mark();});
        const finish = button("Set end here", () => {last = current()+1; mark();});
        side.onchange = () => { first = last = undefined; mark(); };
        keep.onchange = prompt.oninput = mark;
        form.append(side, start, finish, interval, prompt, audioLabel, submit); mark();
        toolbar.append(form);
    });
    toolbar.append(openRepair);
}

export function mountComparison(panes, toolbar, repair) {
    const abort = new AbortController();
    const videos = panes.map(pane => pane.loadSavedVideo(true));
    const slider = el("input");
    slider.type = "range"; slider.min = "0"; slider.step = "1"; slider.value = "0";
    slider.setAttribute("aria-label", "Shared frame timeline");
    slider.style.flex = "1 1 220px";
    const status = el("span","Loading both saved videos…");
    status.setAttribute("role","status");
    const position = el("output");
    const previous = button("−1 frame", () => seek(index - 1));
    const next = button("+1 frame", () => seek(index + 1));
    const playback = button("Play together", () => {
        if (playing) seek(frameAt(ticks, videos[0].currentTime - takes[0].origin));
        else void play();
    });
    const audio = el("select");
    audio.setAttribute("aria-label","Comparison audio");
    for (const name of ["Audio A", "Audio B", "Mute both"]) audio.add(new Option(name));
    const controls = [previous, playback, next, slider, audio];
    for (const control of controls) control.disabled = true;
    toolbar.append(...controls, position, status);

    const tracks = [null, null];
    let takes, ticks, end, index = 0, playing = false, raf = 0, generation = 0;
    function mute() {
        videos.forEach((video,i) => {
            video.muted = Boolean(tracks[i]) || i !== audio.selectedIndex;
            if (tracks[i]) tracks[i].muted = i !== audio.selectedIndex;
        });
    }
    mute();
    audio.onchange = mute;

    function display(time) {
        index = frameAt(ticks, time);
        slider.value = String(index);
        const frames = takes.map(take => (1 + frameAt(take.frames, time)) + "/" + take.frames.length);
        position.textContent = `A ${frames[0]} · B ${frames[1]} · ${time.toFixed(3)} s`;
        previous.disabled = index === 0;
        next.disabled = index === ticks.length - 1;
    }
    function stop() {
        playing = false;
        generation++;
        cancelAnimationFrame(raf);
        [...videos, ...tracks.filter(Boolean)].forEach(media => media.pause());
        playback.textContent = "Play together";
        if (ticks) display(Math.max(0, videos[0].currentTime - takes[0].origin));
    }
    function seek(target) {
        stop();
        const i = Math.max(0, Math.min(ticks.length - 1, target));
        // Seek just inside the presentation interval to avoid timestamp rounding.
        const time = ticks[i] + Math.min(0.0001, ((ticks[i+1] ?? end) - ticks[i]) / 2);
        videos.forEach((video,side) => { video.currentTime = takes[side].origin + time; });
        tracks.forEach(track => { if (track) track.currentTime = time; });
        display(time);
    }
    function update() {
        if (!playing) return;
        const time = videos[0].currentTime - takes[0].origin;
        if (time >= end || videos.some(video => video.ended)) {
            seek(ticks.length - 1);
            return;
        }
        const follower = videos[1];
        const drift = follower.currentTime - takes[1].origin - time;
        const tick = frameAt(ticks, time);
        const interval = (ticks[tick+1] ?? end) - ticks[tick];
        if (!follower.seeking && Math.abs(drift) > Math.max(0.012, interval * 0.75))
            follower.currentTime = takes[1].origin + Math.max(0,time);
        tracks.forEach(track => {
            if (track && !track.ended && !track.seeking && Math.abs(track.currentTime - time) > 0.08)
                track.currentTime = Math.max(0,time);
        });
        display(Math.max(0,time));
        raf = requestAnimationFrame(update);
    }
    async function play() {
        if (!ticks || abort.signal.aborted) return;
        if (index === ticks.length - 1) seek(0);
        playing = true;
        const version = ++generation;
        playback.textContent = "Pause both";
        try {
            await Promise.all([...videos, ...tracks.filter(Boolean)].map(media => media.play()));
            if (version === generation) update();
        } catch (error) {
            if (version === generation) { stop(); status.textContent = "Playback interrupted: " + error.message; }
        }
    }
    slider.oninput = () => seek(Number(slider.value));

    function fail(message) {
        if (abort.signal.aborted) return;
        stop();
        status.textContent = message;
        controls.forEach(control => { control.disabled = true; });
        abort.abort();
    }
    const on = (video, event, callback) => video.addEventListener(event, callback, {signal:abort.signal});
    videos.forEach((video,i) => {
        video.controls = false;
        on(video, "error", () => fail(`Take ${i ? "B" : "A"} has no playable saved video.`));
        on(video, "ended", () => { if (playing) seek(ticks.length - 1); });
        on(video, "waiting", () => {
            if (playing && !video.seeking && ticks) {
                seek(index);
                status.textContent = "Buffering. Press Play together to resume.";
            }
        });
    });
    async function load() {
        const results = await Promise.all(panes.map(async (pane,i) => {
            const video = videos[i];
            const metadata = video.readyState >= 1 ? Promise.resolve() :
                new Promise((resolve,reject) => {
                    on(video, "loadedmetadata", resolve);
                    abort.signal.addEventListener("abort", reject, {once:true});
                });
            const timing = fetch(pane.mediaUrl + "&kind=timing", {signal:abort.signal}).then(async response => {
                if (!response.ok) throw new Error(`Frame timing unavailable for take ${i ? "B" : "A"}.`);
                return response.json();
            });
            const [take] = await Promise.all([timing,metadata]);
            return take;
        }));
        if (abort.signal.aborted) return;
        takes = results;
        end = Math.min(...takes.map((take,i) => Math.min(take.duration, videos[i].duration - take.origin)));
        ticks = sharedFrames(takes, end);
        if (!ticks.length || !Number.isFinite(end)) throw new Error("These videos have no shared playback interval.");
        controls.forEach(control => { control.disabled = false; });
        slider.max = String(ticks.length - 1);
        takes.forEach((take,i) => {
            if (take.separate_audio) {
                const track = el("audio");
                tracks[i] = track;
                track.preload = "auto";
                track.src = panes[i].mediaUrl + "&kind=audio";
                panes[i].append(track);
                on(track, "error", () => {
                    tracks[i] = null;
                    track.remove();
                    audio.options[i].disabled = !take.has_audio;
                    if (audio.selectedIndex === i && !take.has_audio) audio.selectedIndex = 2;
                    mute();
                    status.textContent = `Separate audio unavailable for take ${i ? "B" : "A"}.`;
                });
            }
            audio.options[i].disabled = !take.has_audio && !take.separate_audio;
        });
        audio.selectedIndex = !audio.options[0].disabled ? 0 : !audio.options[1].disabled ? 1 : 2;
        mute(); seek(0);
        const rates = takes.map((take,i) => `${i ? "B" : "A"} ${take.fps ? Number(take.fps.toFixed(3)) + " fps" : "variable rate"}`);
        status.textContent = rates.join(" · ") + ` · Shared duration ${end.toFixed(3)} s`;
        if (repair) addRepairControls(toolbar, repair, panes, takes, () => ticks[index], stop, status, abort.signal);
    }
    void load().catch(error => fail(error.message));
    return () => {
        abort.abort();
        stop();
        for (const video of [...videos, ...tracks.filter(Boolean)]) {
            video.removeAttribute("src");
            video.load();
        }
    };
}
