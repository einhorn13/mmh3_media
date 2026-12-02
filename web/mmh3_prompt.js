import { app } from "/scripts/app.js";
import { chainMethod, createReferenceSocket, promptTags } from "./mmh3_ui_common.js";

const NODE_CLASS = "MMH3Create";
const PROMPT_HEIGHT = 180;
const MIN_NODE_WIDTH = 360;
const EDITOR_HINT = "F2 or right-click › Open prompt editor for a large editor. Type < to insert a reference tag.";

// ---- H3 prompt format: port of mmh3_media/prompt_lint.py and prompt_structure.py ----
// Warnings only: the text is never changed except by an explicit "Insert H3 structure".
// tests/test_prompt_lint.py runs both versions on the same prompts and compares the results.
const LINT_BASE = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md";
const LINT_REF = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md";
const BASE_FIELDS = ["integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"];
const REF_FIELDS = ["subject_definitions", "summary", "retention_analysis", "detailed_description",
    "overall_soundscape", "non_diegetic_music"];
const AUDIO_FIELDS = ["overall_soundscape", "non_diegetic_music"];
const KEYFRAME_MODES = ["i2va", "fl2va", "l2va"];
const PROMPT_MODES = [["t2va", "T2VA · text only"], ["i2va", "I2VA · first frame"], ["fl2va", "FL2VA · first + last frame"],
    ["l2va", "L2VA · last frame"], ["ref2va", "Ref2VA · references"]];
// Source: BASE §2.1 — exact alignment lines; {time} is S.SS, {shot} the final shot index.
const HEADER_TEMPLATES = {
    i2va: "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.",
    fl2va: "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the " +
        "0.00-second mark of the target video; Picture 2 (from Shot {shot}) aligns with the {time}-second " +
        "mark of the target video.",
    l2va: "How the reference pictures align with the target video — <Picture 1> (from [Shot {shot}]) aligns " +
        "with the {time}-second mark of the target video.",
};
const HEADER_START = /^(?:For the target video,|How the reference pictures align with the target video)/;
const HEADER_PATTERNS = Object.fromEntries(Object.entries(HEADER_TEMPLATES).map(([mode, text]) => [mode,
    new RegExp("^" + text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace("\\{shot\\}", "(?<shot>[^\\s)\\]]+)")
        .replace("\\{time\\}", "(?<time>\\S+?)") + "\\s*$")]));
// A line starts after "\n" only, as in the Python port (the /m flag also splits on \r and U+2028).
const FIELD = new RegExp("(?<![^\\n])[ \\t]*(" + [...new Set([...BASE_FIELDS, ...REF_FIELDS])].join("|") + ")[ \\t]*:", "g");
const SHOT = /(?:(?<![^\n])|(?<=[:.!?>]))[ \t]*\[Shot (\d+)\]/g;
const SPEAKER = /\(S\d+(?:\s*,\s*S\d+)*\)|<Audio \d+>/;
const TERMINAL = /[.?!。？！]["'”’)」』]*$/;
const REPEATED = /\.{2,}|…|[?!？！]{2,}/;
const QUOTED_SPEECH = new RegExp("\\b(?:asks|asked|shouts|shouted|whispers|whispered|replies|replied|exclaims|exclaimed|" +
    "sings|sang|yells|yelled|mutters|muttered|answers|answered|(?<=\\) )says|(?<=\\) )said)\\b[^\"“<\\n.]{0,30}?[\"“]", "gi");

const lintIssue = (code, start, end, message, hint, source) => ({code, severity: "warning", start, end, message, hint, source});
const fixed2 = value => Number(value).toFixed(2);

function promptFields(text) {
    const found = [...text.matchAll(FIELD)].map(m => [m[1], m.index + m[0].indexOf(m[1]), m.index + m[0].length]);
    return found.map(([name, start, value], i) => [name, start, value, i + 1 < found.length ? found[i + 1][1] : text.length]);
}

function headerIssues(prompt, mode, duration, lastShot) {
    const issues = [];
    const body = prompt.trimStart();
    const offset = prompt.length - body.length;
    const firstLine = body.split("\n")[0];
    if (!HEADER_START.test(firstLine)) {
        const tail = prompt.slice(offset + firstLine.length);
        const found = tail.search(/For the target video,|How the reference pictures align with the target video/);
        const later = found < 0 ? null : offset + firstLine.length + found;
        // Source: BASE §2.1 — the alignment line must be the first line of the prompt.
        if (later != null) issues.push(lintIssue("header_position", later, later + tail.slice(found).match(HEADER_START)[0].length,
            "Alignment line is not the first line", "Move the alignment line to the very top, followed by one blank line.", LINT_BASE + "#21"));
        // Source: BASE §2.1 — I2VA, FL2VA and L2VA always use their alignment line; T2VA has none.
        if (KEYFRAME_MODES.includes(mode) && later == null) issues.push(lintIssue("header_missing", 0, 0,
            `${mode.toUpperCase()} prompt has no alignment line`,
            "Insert the H3 structure for this mode, or write: " + HEADER_TEMPLATES[mode], LINT_BASE + "#21"));
        return issues;
    }
    const end = offset + firstLine.length;
    const kind = Object.keys(HEADER_PATTERNS).find(m => HEADER_PATTERNS[m].test(firstLine)) ?? null;
    if (kind == null) {
        const guess = firstLine.startsWith("For") ? "i2va" : (firstLine.includes("Picture 2") ? "fl2va" : "l2va");
        issues.push(lintIssue("header_text", offset, end, "Alignment line differs from the official template",
            "Use the exact wording: " + HEADER_TEMPLATES[guess], LINT_BASE + "#21"));
    } else {
        if (mode === "t2va" || (KEYFRAME_MODES.includes(mode) && mode !== kind)) {
            // Source: BASE §2.1 — each mode has its own alignment line; T2VA starts with the fields.
            issues.push(lintIssue("header_mode", offset, end, `${kind.toUpperCase()} alignment line in a ${mode.toUpperCase()} prompt`,
                "Use the alignment line of the connected frames, or none for T2VA.", LINT_BASE + "#21"));
        }
        const {time, shot} = firstLine.match(HEADER_PATTERNS[kind]).groups ?? {};
        if (time !== undefined) {
            // Source: BASE §2.1 — S.SS is the effective video duration with exactly two decimals.
            if (time === "S.SS") issues.push(lintIssue("header_time", offset, end, "Alignment time S.SS is not filled in",
                "Replace S.SS with the clip duration in seconds, e.g. 5.00.", LINT_BASE + "#21"));
            else if (!/^\d+\.\d\d$/.test(time)) issues.push(lintIssue("header_time", offset, end,
                `Alignment time '${time}' is not seconds with two decimals`,
                "Write the clip duration in seconds with exactly two decimals, e.g. 5.00.", LINT_BASE + "#21"));
            else if (duration != null && time !== fixed2(duration)) issues.push(lintIssue("header_duration", offset, end,
                `Alignment time ${time} s differs from the ${fixed2(duration)} s clip`,
                `Write ${fixed2(duration)} as the last-frame time.`, LINT_BASE + "#21"));
        }
        // Source: BASE §2.1 — N is the index of the actual final shot.
        if (shot !== undefined && (!/^\d+$/.test(shot) || (lastShot != null && Number(shot) !== lastShot))) {
            const want = String(lastShot || 1);
            issues.push(lintIssue("header_shot", offset, end, `Alignment line names Shot ${shot}, the last shot is ${want}`,
                `Name the final shot: Shot ${want}.`, LINT_BASE + "#21"));
        }
    }
    // Source: BASE §2.1 — the alignment line is followed by one blank line before the fields.
    if (!/^\r?\n[ \t]*\r?\n(?![ \t]*\r?\n)\S/.test(body.slice(firstLine.length))) issues.push(lintIssue("header_blank_line",
        offset, end, "Alignment line is not followed by exactly one blank line",
        "Leave one empty line between the alignment line and the fields.", LINT_BASE + "#21"));
    return issues;
}

function fieldIssues(prompt, fields, mode, notation) {
    const names = fields.map(([name]) => name);
    if (!names.length) {
        // Source: BASE §2.2 — the prompt body is the three core fields.
        return notation ? [lintIssue("fields_missing", 0, 0, "H3 notation without the core fields",
            "Insert the H3 structure: integrated_multimodal_description, overall_soundscape, non_diegetic_music.",
            LINT_BASE + "#22")] : [];
    }
    const ref = names.includes("detailed_description") || names.includes("subject_definitions") || mode === "ref2va";
    const expected = ref ? REF_FIELDS : BASE_FIELDS;
    const source = ref ? LINT_REF + "#1" : LINT_BASE + "#22";
    const issues = [];
    // Source: REF §5.2 — detailed_description belongs to full-reference mode, base modes use integrated_multimodal_description.
    if (mode != null && mode !== "ref2va" && ref) issues.push(lintIssue("field_mode", 0, 0,
        `Full-reference sections in a ${mode.toUpperCase()} prompt`,
        "Use integrated_multimodal_description for text and keyframe modes.", LINT_REF + "#52"));
    else if (mode === "ref2va" && names.includes("integrated_multimodal_description")) issues.push(lintIssue("field_mode", 0, 0,
        "integrated_multimodal_description in a Ref2VA prompt",
        "Full-reference mode uses the six sections ending with detailed_description.", LINT_REF + "#52"));
    // Sources: BASE §2.2 (three core fields), REF §1 (six sections in this order).
    for (const name of expected) if (!names.includes(name)) issues.push(lintIssue("field_missing", prompt.length, prompt.length,
        `Missing field ${name}:`, `Add ${name}: — write N/A only when it is truly empty.`, source));
    const ordered = fields.filter(([name]) => expected.includes(name));
    ordered.forEach(([name, start], index) => {
        if (index && expected.indexOf(name) < expected.indexOf(ordered[index - 1][0])) issues.push(lintIssue("field_order",
            start, start + name.length, `Field ${name} is out of order`, "Order: " + expected.join(", ") + ".", source));
    });
    // Sources: BASE §4.6–4.7 — each field holds sentences, or N/A when there is no such sound.
    for (const [name, start, valueStart, valueEnd] of fields) if (!prompt.slice(valueStart, valueEnd).trim()) issues.push(
        lintIssue("field_empty", start, valueStart, `Field ${name} is empty`,
            "Describe it, or write N/A (soundscape only for a fully silent clip).", LINT_BASE + "#46"));
    return issues;
}

function clockSeconds(text) {
    const [minutes, seconds] = text.split(":");
    return Number(minutes) * 60 + Number(seconds);
}

function shotIssues(prompt, shots, duration) {
    const issues = [];
    let previous = null;
    shots.forEach((match, index) => {
        const number = Number(match[1]);
        const end = match.index + match[0].length;
        const open = end - 1 - match[1].length - 6;
        // Source: BASE §4.2 — later shots use sequential shot numbers.
        if (number !== index + 1) issues.push(lintIssue("shot_number", open, end, `[Shot ${number}] is shot ${index + 1}`,
            `Number shots in order: [Shot ${index + 1}].`, LINT_BASE + "#42"));
        const pattern = /\s*At\s+(\S+?)(?=[,\s]|$)/y;
        pattern.lastIndex = end;
        const time = pattern.exec(prompt);
        if (index === 0) {
            // Source: BASE §4.2 — do not add a timestamp to the first shot.
            if (time) issues.push(lintIssue("shot1_time", end, time.index + time[0].length, "[Shot 1] has a cut time",
                "Shot 1 starts at 0: remove its time code.", LINT_BASE + "#42"));
            return;
        }
        // Source: BASE §4.2 — each later shot begins with its cut time (REF §5.1: At MM:SS.mmm).
        if (!time) return void issues.push(lintIssue("shot_time_missing", open, end, `[Shot ${number}] has no cut time`,
            "Start the shot with its cut time: At 00:03.500, the camera cuts to …", LINT_BASE + "#42"));
        const text = time[1].replace(/,+$/, "");
        const start = time.index + time[0].length - time[1].length;
        // Source: REF §5.1 — later shots use [Shot N] At MM:SS.mmm.
        if (!/^\d{2}:[0-5]\d\.\d{3}$/.test(text)) return void issues.push(lintIssue("shot_time_format", start,
            start + text.length, `Cut time '${text}' is not MM:SS.mmm`, "Write cut times as At 00:03.500.", LINT_REF + "#51"));
        const seconds = clockSeconds(text);
        // Source: BASE §4.2 — cut times strictly increase and fall within the video duration.
        if (seconds <= (previous ?? 0)) issues.push(lintIssue("shot_time_order", start, start + text.length,
            `Cut time ${text} does not increase`, "Each cut time must be later than the previous one.", LINT_BASE + "#42"));
        else if (duration != null && seconds >= duration) issues.push(lintIssue("shot_time_range", start, start + text.length,
            `Cut time ${text} is past the ${fixed2(duration)} s clip`, "Keep cut times inside the clip duration.", LINT_BASE + "#42"));
        previous = seconds;
    });
    return issues;
}

function speechStart(prompt, position, floor) {
    let start = floor;
    const pattern = /[.!?](?=\s)|<\/d>|\n/g;
    pattern.lastIndex = floor;
    const head = prompt.slice(0, position);
    for (let match; (match = pattern.exec(head));) start = match.index + match[0].length;
    return start;
}

function dialogueIssues(prompt, fields, shots) {
    const issues = [];
    const audio = fields.filter(([name]) => AUDIO_FIELDS.includes(name)).map(([, start, , end]) => [start, end]);
    const floors = [...fields.map(([, , value]) => value), ...shots.map(m => m.index + m[0].length)].sort((a, b) => a - b);
    for (const match of prompt.matchAll(/<d>([^<]*(?:<(?!\/?d>)[^<]*)*)<\/d>/g)) {
        const start = match.index, end = match.index + match[0].length, text = match[1];
        // Sources: BASE §4.6, REF §6 — dialogue and lyrics stay in the description, not in the sound fields.
        if (audio.some(([a, b]) => a <= start && start < b)) issues.push(lintIssue("d_in_audio_field", start, end,
            "Dialogue inside an audio field", "Move the line into the shot where it is heard.", LINT_BASE + "#46"));
        const language = text.match(/^\s*\[[^\]\n]+\]/);
        // Source: BASE §4.4 — inside <d> put the language tag and the spoken words: <d>[English] …</d>.
        if (!language) issues.push(lintIssue("d_language", start, end, "Dialogue has no language tag",
            "Start the line with its language: <d>[English] …</d>.", LINT_BASE + "#44"));
        const spoken = text.slice(language ? language[0].length : 0).trim();
        const floor = Math.max(0, ...floors.filter(f => f <= start));
        const sentence = prompt.slice(speechStart(prompt, start, floor), start);
        if (spoken && !/<(?:cutoff|scenetrans)>\s*$/.test(spoken)) {
            // A cue quoted from reused <Audio N> keeps its own wording (REF §5.4 lyric example has no mark).
            // Source: REF §5.4 — end statements, questions and exclamations with . ? or ! before </d>.
            if (!TERMINAL.test(spoken) && !sentence.includes("<Audio")) issues.push(lintIssue("d_terminal", start, end,
                "Dialogue does not end with . ? or !",
                "Close the line with one terminal mark before </d>, or <cutoff> if the clip cuts it.", LINT_REF + "#54"));
            const repeated = spoken.match(REPEATED);
            if (repeated) {
                // Source: REF §5.4 — remove repeated or decorative punctuation inside <d>.
                const at = start + 3 + text.indexOf(spoken) + repeated.index;
                issues.push(lintIssue("d_repeated_punct", at, at + repeated[0].length, `Repeated punctuation '${repeated[0]}' in dialogue`,
                    "Keep one plain mark (, . ? !); ellipses and ?! runs are dropped.", LINT_REF + "#54"));
            }
        }
        // Sources: BASE §4.4, REF §5.4 — every vocal event names its speaker ID (S1), or <Audio N> for a reused cue.
        if (!SPEAKER.test(sentence)) issues.push(lintIssue("d_speaker", start, end, "Dialogue has no speaker ID before it",
            "Name the speaker in the same sentence: … (S1) says: <d>[English] …</d>", LINT_BASE + "#44"));
        if (sentence.toLowerCase().includes("voiceover")) {
            const after = prompt.slice(end, end + 200);
            const close = after.search(/[.!?](?=\s|$)|<d>|\n/);
            // Source: BASE §4.4 — after every voiceover <d> state that the on-screen lips stay closed.
            if (!after.slice(0, close < 0 ? after.length : close).toLowerCase().includes("lip")) issues.push(lintIssue(
                "d_voiceover_lips", start, end, "Voiceover line without closed lips",
                "Add after </d>: … while his lips remain completely closed.", LINT_BASE + "#44"));
        }
    }
    const tokens = [...prompt.matchAll(/<\/?d>/g)];  // one pass: an open tag must be followed by a close tag
    tokens.forEach((match, i) => {
        if (match[0] === "<d>" && tokens[i + 1]?.[0] !== "</d>") issues.push(lintIssue("d_unclosed",
            match.index, match.index + 3, "<d> is never closed", "Close the line with </d>.", LINT_BASE + "#44"));
    });
    // Sources: BASE §4.4–4.5 — spoken lines go in <d>; double quotes are for visible on-screen text.
    for (const match of prompt.matchAll(QUOTED_SPEECH)) issues.push(lintIssue("quoted_speech", match.index,
        match.index + match[0].length, "Spoken line in quotation marks",
        "Write speech as <d>[Language] …</d>; quotes mean on-screen text.", LINT_BASE + "#45"));
    return issues;
}

// Warnings for one prompt; mode and durationSeconds enable the checks that need them.
function lintPrompt(text, {mode = null, durationSeconds = null} = {}) {
    const prompt = String(text ?? "");
    if (!prompt.trim()) return [];
    const fields = promptFields(prompt);
    const shots = [...prompt.matchAll(SHOT)];
    const notation = shots.length > 0 || prompt.includes("<d>") ||
        /For the target video,|How the reference pictures align with the target video/.test(prompt);
    const issues = [...headerIssues(prompt, mode, durationSeconds, shots.length || null),
        ...fieldIssues(prompt, fields, mode, notation), ...shotIssues(prompt, shots, durationSeconds),
        ...dialogueIssues(prompt, fields, shots)];
    issues.sort((a, b) => a.start - b.start || (a.code < b.code ? -1 : a.code > b.code ? 1 : 0));
    if (!notation && !fields.length) issues.splice(1);  // free prose gets at most one hint
    for (const issue of issues) {
        const before = prompt.slice(0, issue.start);
        issue.line = before.split("\n").length;
        issue.column = issue.start - (before.lastIndexOf("\n") + 1) + 1;
    }
    return issues;
}

function alignmentHeader(mode, {durationSeconds = null, lastShot = 1} = {}) {
    const template = HEADER_TEMPLATES[mode];
    if (!template) return "";
    // Source: BASE §2.1 — S.SS is the effective video duration formatted to exactly two decimals.
    return template.replace("{time}", durationSeconds == null ? "S.SS" : fixed2(durationSeconds))
        .replace("{shot}", String(Math.max(1, Math.trunc(lastShot))));
}

// Explicit user action only: the mode's alignment line on top plus every missing field; the text is kept.
function insertStructure(prompt, mode, {durationSeconds = null} = {}) {
    let text = String(prompt ?? "").trim();
    const newline = text.indexOf("\n");
    const first = newline < 0 ? text : text.slice(0, newline);
    if (HEADER_START.test(first)) text = (newline < 0 ? "" : text.slice(newline + 1)).trim();
    const ref = mode === "ref2va";
    const expected = ref ? REF_FIELDS : BASE_FIELDS;
    const fields = promptFields(text).filter(([name]) => expected.includes(name));
    const preamble = fields.length ? text.slice(0, fields[0][1]).trim() : "";
    // A kept field runs to the next kept one: text under another mode's field is not dropped.
    let segments = fields.map(([name, start], i) => [name, text.slice(start, fields[i + 1]?.[1] ?? text.length).trim()]);
    if (!fields.length) {
        const main = ref ? "detailed_description" : "integrated_multimodal_description";
        // Source: BASE §2.2 — the description opens with [Shot 1]; REF §7 puts each section's text on its own line.
        const body = ref || text.startsWith("[Shot 1]") ? text : `[Shot 1] ${text}`.trim();
        segments = [[main, `${main}:` + (body ? (ref ? "\n" : " ") + body : "")]];
    }
    const present = new Set(segments.map(([name]) => name));
    for (const name of expected) {
        if (present.has(name)) continue;
        const rank = expected.indexOf(name);
        const at = segments.findIndex(([other]) => expected.indexOf(other) > rank);
        segments.splice(at < 0 ? segments.length : at, 0, [name, `${name}:`]);
    }
    // Source: BASE §2.2 — fields in this order, separated by a blank line.
    text = [...(preamble ? [preamble] : []), ...segments.map(([, segment]) => segment)].join("\n\n");
    const header = alignmentHeader(mode, {lastShot: [...text.matchAll(SHOT)].length || 1, durationSeconds});
    // Source: BASE §2.1 — the alignment line comes first, then one blank line, then the fields.
    return header ? `${header}\n\n${text}` : text;
}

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

// The alignment line's <Picture 1> names a keyframe, not a reference socket.
function withoutAlignmentLine(text) {
    const body = String(text ?? "").trimStart();
    return HEADER_START.test(body) ? body.slice(body.split("\n")[0].length) : String(text ?? "");
}

// Nodes without reference sockets may name tags inherited from their source, so they are not checked.
function nodeTagStatus(node, prompts) {
    if (!acceptsReferences(node)) return "";
    return tagStatus(prompts.map(widget => withoutAlignmentLine(widget.value)).join("\n"), promptTags(node));
}

// A frame socket counts when its source node is neither muted (2) nor bypassed (4).
function activeLink(node, input) {
    if (input?.link == null) return false;
    const links = node.graph?.links;
    const link = links?.get?.(input.link) ?? links?.[input.link];
    const origin = link ? node.graph?.getNodeById?.(link.origin_id) : null;
    return ![2, 4].includes(origin?.mode);
}

// Keyframe mode of MMH3 Create from its connected frames; null when unknown or text only.
function promptMode(node) {
    if (node?.comfyClass !== NODE_CLASS) return null;
    const linked = name => (node.inputs ?? []).some(input => new RegExp(`(?:^|\\.)${name}$`).test(input.name ?? "") &&
        activeLink(node, input));
    const first = linked("first_frame"), last = linked("last_frame");
    return first && last ? "fl2va" : first ? "i2va" : last ? "l2va" : null;
}

const lintCache = new WeakMap();
// Format warnings of every prompt widget, cached per text and mode (the canvas redraws often).
function nodeLintIssues(node, prompts) {
    const mode = promptMode(node);
    return prompts.flatMap(widget => {
        const text = String(widget.value ?? "");
        const cached = lintCache.get(widget);
        if (cached?.text === text && cached.mode === mode) return cached.issues;
        const issues = lintPrompt(text, {mode});
        lintCache.set(widget, {text, mode, issues});
        return issues;
    });
}

function lintStatus(issues) {
    if (!issues.length) return "";
    return `H3 format: ${issues[0].message} (line ${issues[0].line})` + (issues.length > 1 ? ` · +${issues.length - 1} more` : "");
}

// Replace the widget text with the structured prompt: an explicit menu action, undoable as one change.
function applyStructure(node, widget, mode) {
    const text = insertStructure(widget.value, mode);
    if (openEditor?.widget === widget) return openEditor.replace(text);
    node.graph?.beforeChange?.();
    widget.value = text;
    const inline = promptTextarea(widget);
    if (inline && inline.value !== text) inline.value = text;
    widget.callback?.(text);
    node.graph?.afterChange?.();
    node.graph?.setDirtyCanvas(true, true);
}

function structureMenu(node, widget, label) {
    const detected = promptMode(node);
    const options = PROMPT_MODES.map(([mode, title]) => ({
        content: mode === detected ? `${title} (connected frames)` : title,
        callback: () => applyStructure(node, widget, mode),
    }));
    return {content: label, has_submenu: true, submenu: {options}};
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
    // Inserts the alignment line and empty fields only when a mode is picked here.
    const structure = document.createElement("select");
    structure.title = "Insert the H3 alignment line and the empty fields of a mode; your text becomes the description";
    const detected = promptMode(node);
    structure.append(new Option("Insert H3 structure…", ""), ...PROMPT_MODES.map(([mode, label]) =>
        new Option(mode === detected ? `${label} (connected frames)` : label, mode)));
    const actions = document.createElement("span");
    actions.style.cssText = "display:flex;gap:8px";
    actions.append(structure, close);
    header.append(title, actions);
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
    // Format warnings of the official H3 guide; a click selects the text it is about.
    const notes = document.createElement("div");
    notes.setAttribute("aria-label", "H3 prompt format warnings");
    notes.style.cssText = "max-height:18vh;overflow:auto;color:#e0b050;font-size:12px;display:grid;gap:2px";
    panel.append(header, editor, footer, notes);
    overlay.append(panel);

    const inline = promptTextarea(widget);
    const refresh = () => {
        count.textContent = `${editor.value.length} characters · ${editor.value.trim() ? editor.value.trim().split(/\s+/).length : 0} words`;
        const available = promptTags(node);
        const status = nodeTagStatus(node, prompts);
        tags.textContent = [available.length ? `Tags: ${available.join(" ")}` : "No reference tags connected", status]
            .filter(Boolean).join(" · ");
        tags.style.color = status ? "#e0b050" : "";
        notes.replaceChildren(...lintPrompt(editor.value, {mode: promptMode(node)}).map(issue => {
            const row = document.createElement("div");
            row.textContent = `⚠ Line ${issue.line}: ${issue.message} — ${issue.hint}`;
            row.title = `Source: ${issue.source}`;
            row.style.cursor = "pointer";
            row.addEventListener("click", () => { editor.focus(); editor.setSelectionRange(issue.start, issue.end); });
            return row;
        }));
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
    const replace = text => { editor.value = text; sync(); editor.focus(); };
    structure.addEventListener("change", () => {
        if (structure.value) replace(insertStructure(editor.value, structure.value));
        structure.value = "";
    });
    overlay.addEventListener("mousedown", event => { if (event.target === overlay) dismiss(); });
    attachTagCompletion(editor, node);
    node.graph?.beforeChange?.();
    document.body.append(overlay);
    refresh();
    editor.focus();
    editor.setSelectionRange(editor.value.length, editor.value.length);
    openEditor = {close: dismiss, widget, replace};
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
        const suffix = widget => prompts.length > 1 ? ` (${widget.label || widget.name})` : "";
        return prompts.flatMap(widget => [{
            content: `Open prompt editor${suffix(widget)}`,
            callback: () => openPromptEditor(node, widget, prompts),
        }, structureMenu(node, widget, `Insert H3 structure${suffix(widget)}`)]);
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
            if (this.flags?.collapsed) return;
            const lines = [nodeTagStatus(this, prompts), lintStatus(nodeLintIssues(this, prompts))].filter(Boolean);
            if (!lines.length) return;
            ctx.save();
            ctx.font = "12px sans-serif";
            ctx.fillStyle = "#e0b050";
            ctx.textAlign = "left";
            lines.forEach((line, index) => ctx.fillText(`⚠ ${line}`, 4, this.size[1] + 16 * (index + 1)));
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
