import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

const SETTING = "MMH3.Validation.Policy";
const OPTIONS = {"Server default": null, "Strict": "strict", "Permissive": "permissive"};
let selectedPolicy = null;
let pending = [];
let flushTimer = null;

function attachPromptPolicy() {
    const fetchApi = api.fetchApi;
    // ComfyUI's native queue and the repair dialog submit through this API.
    api.fetchApi = function (route, options) {
        if (selectedPolicy && route === "/prompt" && options?.method === "POST" && typeof options.body === "string") {
            let body;
            try {
                body = JSON.parse(options.body);
            } catch {
                return fetchApi.apply(this, arguments);
            }
            if (body?.prompt && (body.extra_data == null ||
                (typeof body.extra_data === "object" && !Array.isArray(body.extra_data)))) {
                body.extra_data = {...body.extra_data, mmh3_validation_policy: selectedPolicy};
                return fetchApi.call(this, route, {...options, body: JSON.stringify(body)});
            }
        }
        return fetchApi.apply(this, arguments);
    };
}

// Group bursts (one node may report several issues) into one compact toast.
function report(detail) {
    pending.push(...(detail?.issues ?? []));
    clearTimeout(flushTimer);
    flushTimer = setTimeout(() => {
        const issues = pending.splice(0);
        if (!issues.length) return;
        const text = issues.slice(0, 4).map(issue => issue.message).join("\n") +
            (issues.length > 4 ? `\n… and ${issues.length - 4} more (see the server log)` : "");
        const toast = app.extensionManager?.toast;
        if (toast?.add) {
            toast.add({severity: "warn", summary: `MMH3 ${detail?.policy === "permissive" ? "Permissive run" : "warning"}`,
                detail: text, life: 9000});
        } else {
            console.warn("[MMH3]", text);
        }
    }, 250);
}

app.registerExtension({
    name: "mmh3.media.validation.policy",
    settings: [{
        id: SETTING,
        category: ["MMH3", "Validation", "Policy"],
        name: "Validation policy",
        type: "combo",
        options: Object.keys(OPTIONS),
        defaultValue: "Server default",
        tooltip: "Applies to prompts queued from this browser. Strict stops on known incompatible combinations. " +
            "Permissive runs them unchanged and shows a warning. Missing files and impossible shapes always stop.",
        onChange: value => { selectedPolicy = OPTIONS[value] ?? null; },
    }],
    setup() {
        attachPromptPolicy();
        api.addEventListener("mmh3.validation", event => report(event.detail));
    },
});
