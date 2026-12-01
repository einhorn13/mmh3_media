# MMH3 Media for ComfyUI

**Video with synchronized sound from MiniMax H3 — generate, continue, edit and refine in a few nodes.**

MMH3 Media is a set of ComfyUI nodes and ready-made workflows for the MiniMax H3 audio-video model. Every result is saved as an `.mmh3` file that keeps the video, sound, prompt, references and generation state together, so you can continue, edit or upscale it later.

[Features](#features) · [Install](#installation) · [Quick start](#quick-start) · [Workflows](#workflows) · [Nodes](#main-nodes) · [Presets](#sampling-presets) · [Tips](#tips) · [Help](#troubleshooting)

## Features

- **Short, readable graphs.** Each task is one node: **H3 Generate**, **H3 Continue**, **H3 Edit**, **H3 Refine**. Models, sampling and decoding happen inside.
- **Models picked for you.** **H3 Engine** finds the right checkpoint, text encoder and VAEs, and uses the fast Turbo preset when its LoRA is installed. Every choice can be overridden.
- **Drag-and-drop media.** Drop pictures, videos or audio into **MMH3 Create**. Click a card to insert its tag, such as `<Picture 1>`, into the prompt.
- **Your soundtrack stays yours.** Keep a song or voice track during generation and extend it across continuations without re-encoding.
- **Continue and pick the best take.** Extend a scene, reroll it, start a new scene, then accept the take you like. **MMH3 Long Video Studio** builds a long music video scene by scene.
- **Edit, bridge, upscale, control.** Regenerate the picture or the sound separately, bridge two clips, upscale, follow a pose or depth video, or replace an object by mask.
- **Fast iterations.** Models stay loaded between runs: changing the prompt or seed only samples again. Decode a quick draft first and the final quality later, without sampling again.

## Installation

The current node set targets **ComfyUI v0.46.0**. Optional features check their installed node schemas before expansion. In the ComfyUI folder:

```bash
cd custom_nodes
git clone https://github.com/einhorn13/mmh3_media.git ComfyUI_mmh3_media
```

Or download the ZIP and extract it to `ComfyUI/custom_nodes/ComfyUI_mmh3_media`, so that `__init__.py` is directly inside. No extra Python packages are needed. Restart ComfyUI and refresh the browser.

### Models

| Model | Folder |
| --- | --- |
| H3 FL2VA (text and frames) and/or H3 Ref2VA (references) | `models/diffusion_models/` |
| H3 text encoder (Qwen3-VL) | `models/text_encoders/` |
| H3 video VAE and audio VAE | `models/vae/` |
| Turbo LoRAs (optional, faster) and your own LoRAs | `models/loras/` |

Optional, only for the related features:

- **Refine / upscale:** ComfyUI v0.44 native `LatentUpscaleModelLoader` + `MiniMaxH3LatentUpscaleWithModel` with H3 3D-conv weights in `models/latent_upscale_models/`, or [H3 Latent Upscaler Plus](https://github.com/xmarre/Comfyui_Minimax_h3_latent_Upscaler-Plus) or the original [LBH upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler), with its weights.
- **Control and inpaint:** an H3 Fun Control checkpoint in `models/model_patches/` or `models/controlnet/`.
- **Inpaint by object:** SAM 3.1 in `models/checkpoints/`.
- **FastH3 V2:** a complete [FastH3 Comfy checkpoint](https://huggingface.co/FastVideo/FastVideo-FastH3-Comfy) for fast text-to-video.
- **FastH3 OmniRef:** install the complete INT8 ConvRot or BF16 [OmniRef Comfy checkpoint](https://huggingface.co/FastVideo/FastH3-Omni-Comfy) in `models/diffusion_models/` for eight-step generation with references.
- **SageAttention:** [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) and the `sageattention` package.

## Quick start

```mermaid
flowchart LR
    C["MMH3 Create<br/>prompt + media"] --> G["H3 Generate"] --> S["MMH3 Save Result<br/>video + .mmh3"]
    E["H3 Engine<br/>models + quality"] --> G
```

1. Open [Quick start](example_workflows/mmh3_quick_start.json) on the canvas.
2. Enter a prompt in **MMH3 Create** and press **Run**. The example uses automatic model selection and generated sound.
3. **MMH3 Save Result** saves the video and the editable `.mmh3` archive. To set a specific size or duration, insert **H3 Video Settings** between Create and Generate.

To continue, open [Continue with references](example_workflows/mmh3_continue_references.json) and load the saved `.mmh3` in **1 · Source**.

## Workflows

All workflows are in [example_workflows](example_workflows). Optional loaders, such as a reference picture or an end frame, sit next to the main nodes in bypass mode: select one and press **Ctrl+B** to use it. The same key bypasses an optional step you don't need.

| Task | Workflow | What it does |
| --- | --- | --- |
| Generate | [Quick start](example_workflows/mmh3_quick_start.json) | Generate from a prompt and save video with its source packet. |
| | [Control generate](example_workflows/mmh3_control_generate.json) | Follow a pose, depth or edge video. |
| | [Detailed FL2VA](example_workflows/mmh3_f01_fl2va_detailed.json) | Text-to-video with optional first and last frames, every H3 step as its own node. |
| | [Detailed Ref2VA](example_workflows/mmh3_f01_ref2va_detailed.json) | Video from picture and optional video references, every H3 step as its own node. |
| Continue | [Continue with references](example_workflows/mmh3_continue_references.json) | Extend, reroll, start a new scene and accept takes with **Review H3 Segment**, while re-anchoring the identity picture. For a plain continuation, bypass **2 · Identity reference** and **3 · Set Picture 1**, set **task_family → auto** in the Continue options and rewrite the prompt. |
| Edit | [Inpaint](example_workflows/mmh3_inpaint.json) | Track an object with SAM 3.1 and replace it from a prompt. |
| | [Control refine](example_workflows/mmh3_control_refine.json) | Set **Control → Inpaint** and enable the mask loader to regenerate a masked area. Keep the control video only as optional pose guidance; otherwise bypass it. |
| Refine | [Control refine](example_workflows/mmh3_control_refine.json) | **H3 Refine** with structural guidance; bypass the control nodes for a plain full-frame or tile upscale. |
| | [Processing plan](example_workflows/mmh3_processing_plan.json) | Preview output geometry, windows, tile coordinates and repeated processing without sampling. |
| | [Latent upscale](example_workflows/mmh3_f07_latent_upscale.json) · [Tile upscale](example_workflows/mmh3_f07_native_tile_upscale.json) | Full-frame or tiled refine with every step visible. |
| | [Progressive handoff](example_workflows/mmh3_f07_progressive_handoff.json) | Experimental; needs `MiniMax-H3-Flow-Aligned-Regenerate` and H3 Latent Upscaler Plus. |
| Assemble | [Stitch](example_workflows/mmh3_f05_stitch.json) | Join clips with a cut, a crossfade or an automatic seamless transition. |
| | [Latent stitch](example_workflows/mmh3_f05_latent_stitch.json) · [Upscale + stitch](example_workflows/mmh3_f05_latent_stitch_upscale.json) | Join continuation parts seamlessly in latent space, optionally upscaling each part. |
| Long video | [Long video lipsync](example_workflows/mmh3_f18_long_video_lipsync.json) · [Long video assembly](example_workflows/mmh3_f18_long_video_assembly.json) | Stages of the automated long-video pipeline. |
| Packets | [Reference management](example_workflows/mmh3_f13_reference_management.json) · [Preflight](example_workflows/mmh3_f15_preflight.json) | Reference aliases and scenes; check a packet before a long run. |

Some tasks need only one node, without a separate workflow:

- **Edit picture or sound, or bridge two clips:** add **H3 Edit** between **MMH3 Load** and **MMH3 Save Result** and connect an **H3 Engine**. For a bridge, connect a second **MMH3 Load** to `packet_b`. **Standard - 20 steps** gives the cleanest edits.
- **Long video for one song:** add **MMH3 Long Video Studio**, connect an identity picture (**Load Image**) and the full song (**Load Audio**), then generate, review and accept scenes one by one.

[API templates](example_workflows/automation) support batch automation; run `python automation_runner.py --help` for options.

## Main nodes

| Node | Purpose |
| --- | --- |
| **MMH3 Create** | Prompt, seed and media for a new video. |
| **H3 Video Settings** | Aspect ratio, resolution and length, always aligned to what H3 accepts. |
| **H3 Engine** | Models, sampling preset, LoRAs and speed optimizations. Auto by default. |
| **H3 Generate** | Generates video and sound; optionally keeps your soundtrack. |
| **H3 Continue** | Continue, reroll, new scene, reanchor or continue from any video. |
| **Review H3 Segment** | Draft or Accept a take; only accepted takes advance the chain. |
| **H3 Edit** | Edit picture or sound separately, or bridge two clips. |
| **H3 Refine** | Upscale and refine a result. The settings panel identifies which node supplies the models and geometry. Connecting Engine or Processing Plan disables the corresponding local fields. Disconnecting restores their values. Expand **Last resolved settings** after a run to see what was used. |
| **H3 Processing Plan** | Inspect the exact aligned output, windows, overlaps and geometric processing overhead before refinement. |
| **H3 Control** | Pose, depth or edge guidance, or masked inpaint, for the next Generate, Continue or Refine. |
| **MMH3 Save Result** / **MMH3 Load** | Save the video and `.mmh3`; open a saved result again. |
| **H3 Re-decode Latent** | Decode a saved result again, e.g. draft first, final quality later. |
| **MMH3 Add Reference** / **MMH3 Put · Advanced** | Add a reference, or replace a frame or resource in a packet. |
| **MMH3 Get** | Select a resource by kind and ID or role/order. Connect its matching typed output (latent, image, video, audio, mask or JSON). The other media outputs stay empty. Also returns presence, resource ID and descriptor JSON. |
| **MMH3 Video Stitch** | Join clips into one video with matching sound. |
| **MMH3 Long Video Studio** | Long video for one song, scene by scene, with review of every take. |
| **MMH3 Mask Timeline** / **MMH3 Mask For Segment** | Keep a static or tracked mask on the source clock; each segment gets the mask of its own source interval. |
| **MMH3 Repair Segment Plan** / **MMH3 Repair Compare** | Regenerate one interval of a clip; check both seams against the original. |

## Sampling presets

Choose a preset in **H3 Engine → Preset** (or in **H3 Sampling** in the detailed workflows). **Auto** uses Turbo 4 steps when its LoRA is installed, otherwise Standard 20 steps. A preset you select explicitly stops with an error that names the missing LoRA file instead of running without it. Under the preset selector a status line shows which files the preset will load, or which one is missing (✗); press **R** after installing a file.

| Preset | Steps | Needs |
| --- | --- | --- |
| Standard - 20 steps | 20 | — |
| Turbo - 4 steps | 4 | FL2VA v1.3 or Ref2VA v1.0 four-step weights for the selected model family. |
| Turbo - 8 steps | 8 | FL2VA v1.2 or Ref2VA v1.1 eight-step weights for the selected model family. |
| FastH3 V2 - 8 steps | 8 | A FastH3 V2 checkpoint |
| FastH3 OmniRef - 8 steps | 8 | OmniRef checkpoint and References to video. Uses Euler/simple, shifts 12/3 and native VSA. Choose the profile with Auto checkpoint, or select the checkpoint with Auto profile. |
| Einhorn - 6 steps | 6 | Four LoRAs, see below |
| Taomate, VDN-H3, FastH3 dense | 3–50 | Experimental; their own LoRAs or weights |
| Custom | any | Set steps, shifts, sampler and scheduler yourself |

<details>
<summary><b>Einhorn - 6 steps</b></summary>

A tuned stack for both FL2VA and Ref2VA checkpoints: `res_multistep` / `simple`, 6 steps, video shift 10, audio shift 3, with these LoRAs:

| LoRA in `models/loras/` | Strength |
| --- | --- |
| `minimax/turbo/minimax_h3_ref2va_turbo_4step_v1.0_768p_bf16.safetensors` | 1.0 |
| `minimax/turbo/TaoMate-3step.safetensors` | 0.3 |
| `minimax/custom/pika_h3_flex_ref2va_v1_avg_rank_55_bf16.safetensors` | 1.0 |
| `minimax/minimax_h3_fl_into_ref_lora_r256_bf16.safetensors` | 0.25 |

Files are found by name in any subfolder. If one is missing, or installed twice, the run stops with an error naming the file. Keep **LoRA mode** on *auto* to load this stack, or use *extension* to add your own LoRAs on top.

With **Optimizations → Off**, H3 Engine also applies the preset's optimizations: Sol (ComfyUI) attention (tau 1.0, active from 0.20 to 0.90, 4096 minimum tokens, 256 extra tokens, `exact_kv_and_rows`), FP16 accumulation and SageAttention *auto*. Sol needs a recent ComfyUI and SageAttention needs KJNodes; whichever is missing is skipped. **Optimizations → Custom** replaces them with your own settings.

</details>

## Tips

**Preview before refinement.** Open the Processing plan workflow, select a source `.mmh3` and run it: no diffusion model or VAE is loaded. It reads the saved AV latent to check its dimensions. The node displays half-open frame/pixel intervals, the actual overlaps (including the larger overlap at a boundary), and extra frame-pixel work including tile context padding. This is a geometry proxy per denoise evaluation, not a runtime or peak-VRAM estimate. Full coordinates are available in `plan_json`.

The tile grid outlines each write region. The dashed outline shows the selected tile's sampled context and hatching marks actual overlap. Click a tile or frame window to inspect its coordinates. With the grid or timeline focused, use the arrow keys to step through selections or Home/End to jump to either end. Run the node again after editing settings to update the preview.

Connect **H3 Processing Plan → plan_json** to **H3 Refine → processing_plan** to use the previewed method, scale, tile dimensions, overlap and tone option instead of Refine's corresponding widgets. Connect the same source packet and H3 Engine to both nodes. A changed source or context-window configuration requires a new preview. Native context windows currently support `full_frame` refinement only; the plan reports their per-denoise schedule rather than independent sampling jobs. The standalone preview workflow has no render/save branch.

**Optional tile tone correction.** Enable `tone_match` in the plan or in H3 Refine's advanced options (also available on Native Tile Refine). It measures a median RGB offset against already finished tile overlaps, limits each channel to ±0.05, and uses one correction across the entire clip. It is off by default and leaves the first tile unchanged. With `masked_tiles`, the existing final mask composite still protects pixels outside the mask. This corrects small spatial tone steps; it does not perform per-window temporal correction or remove texture/motion seams.

**Control and Inpaint across windows.** In **H3 Engine**, select **Native H3** under **Context windows**. Connect **H3 Control** to **Generate** or to **Refine** in `full_frame` mode. Each sampling window uses the corresponding frames from the control video, inpaint source and tracked mask. For a short example use 39 frames at 24 FPS, a 22-frame window and a 5-frame overlap. For a single-frame mask, use `pad_hold_last` with a source clip of the target length. For Refine, supply control frames and masks at the output resolution, or use a scale of 1 to reuse them at their existing size. Windows with extra guide or anchor tokens raise a compatibility error.

<details>
<summary><b>Keep your own soundtrack</b></summary>

- In **H3 Generate**, set **Source audio → Keep source**. The track comes from the media tray, an audio reference or the **source_audio** input. It is protected during sampling and delivered unchanged.
- **cut** trims or pads the track to the video length; **stretch** fits the whole track, preserving pitch.
- For one long song, use **cut** when generating, then **Audio mode → Continue source** in H3 Continue. Each continuation picks up exactly where the previous one ended.
- With several tracks, Auto uses the first and logs a warning. Enter `audio:0` or `video:0` to choose explicitly.
- Edit and Refine keep the source sound by default.

</details>

<details>
<summary><b>Continue, reroll and review</b></summary>

- **Continue** keeps the end of the previous clip as context. **Reroll accepted** tries another version of an accepted segment; **New scene** and **Reanchor** start fresh, the latter from an image.
- Switch **Review** to **Accept** to keep a take, then use **Continue from this result** on the save node to move on. **Draft** never advances the chain.
- **Audio mode:** *Generate* creates new sound, *Continue source* follows a protected song, *New audio* introduces another track.
- **Open Project Manager** on Load, Review or Save nodes shows all takes on a timeline.
- Pin two saved takes and choose **Open frame comparison**. Use the shared timeline or **−1 frame** and **+1 frame** to inspect both takes. Each step reaches the next frame boundary in either video. Each side shows its own frame number. Switch **Audio A** and **Audio B** to audition the same interval. Comparison ends with the shorter take.
- For a long video to one song, use **MMH3 Long Video Studio** instead.

</details>

<details>
<summary><b>Control and inpaint</b></summary>

- Make a control video with any preprocessor (DWPose, depth, Canny, …), connect it to **H3 Control** and pick the matching type. Strength and the active part of sampling are adjustable.
- **Inpaint** regenerates the white area of a mask; **Off** removes control.
- H3 Control only stores the instruction. The next Generate, Continue or Refine applies it automatically. In Refine, use `full_frame` or `tiles`.

</details>

<details>
<summary><b>Quality, speed and LoRAs</b></summary>

- **Sampling preset:** choose one explicitly for repeatable results; see [Sampling presets](#sampling-presets).
- **LoRAs:** set **LoRA mode** to *custom* (replace the preset's LoRAs) or *extension* (add to them) in H3 Engine and add files by searching their names. Continue reuses the LoRAs recorded in the source automatically.
- **Optimizations → Custom** offers attention backends, FP16 accumulation and SageAttention when installed.
- **Draft first:** in **Generation options → Advanced**, set **Video decoder → draft** for quick previews. Later, use **MMH3 Load → H3 Re-decode Latent → MMH3 Save Result** for the final quality without sampling again.
- **Video references:** select **Follow timeline** on a video card to let continuations read the next part of a long reference video.

</details>

<details>
<summary><b>Prompt tags and long prompts</b></summary>

`<Picture 1>`, `<Video 1>` and `<Audio 1>` refer to references in their current order. The tray, the Create inputs and the archive gallery show the same tags. Removing or reordering references can renumber them.

- Type `<` in a prompt to pick a tag from the connected references and tray cards (arrows, Enter or Tab, Esc).
- Press **F2** in a prompt, or right-click the node → **Open prompt editor**, for a large resizable editor. Edits apply immediately.
- Drag tray cards to reorder references. Video cards show a frame (hover to preview), audio cards a waveform (click to play).

</details>

<details>
<summary><b>Masks over time and repairing part of a clip</b></summary>

In Project Manager, open a frame comparison and choose **Repair this interval…**. Choose A or B, move the shared playhead to the first and last frames, and mark each endpoint. Preview shows the effective H3 interval. **Generate repaired take** uses Standard sampling and saves a new project draft. **Keep source audio** preserves the take’s PCM. Turn it off to replace the sound inside the repair interval. Review the saved draft before accepting it. The source needs a current interactive segment plan and a saved H3 latent with the same frame count as its preview.

- **MMH3 Mask Timeline** stores a mask with its FPS and source start: one mask for every frame (*static*) or a tracked MASK batch.
- **MMH3 Mask For Segment** picks, for every frame of the segment, the mask shown at the same source instant, so a continuation's context frames get exactly the masks of its parent. A mask that does not cover the segment stops with an error; it is never stretched. Connect its MASK to **MMH3 AV Edit Policy**, and its preview to Preview Image.
- **MMH3 Repair Segment Plan** marks an interval to regenerate: *replace* (whole frames), *masked* (only the mask area) or *seam* (a window around a cut). It shows the actual boundaries after rounding to the VAE frame groups before you sample. Audio is kept by default.
- Sample the returned latent, apply **MMH3 AV Protection Restore**, decode, then compare with **MMH3 Repair Compare**. It shows original | repaired side by side and how much each seam jumps compared with the source motion. The source file is never changed.

</details>

<details>
<summary><b>Validation policy: Strict or Permissive</b></summary>

**Settings → MMH3 → Validation policy** applies to prompts submitted from the browser. It controls how known incompatible combinations are handled, such as stacked attention optimizations or FastH3 dense with sparse attention.

- **Strict** stops with an error that explains the conflict.
- **Permissive** runs your values unchanged and shows a warning.
- **Server default** uses the ComfyUI server's configured mode. Headless jobs also use this mode by default. Set `MMH3_VALIDATION_POLICY` to `strict` or `permissive` on the server. The fallback is Strict.

Each queued prompt keeps its validation mode throughout execution. Validation-dependent cache entries are keyed by mode. Missing files, damaged archives and impossible shapes always stop.

</details>

<details>
<summary><b>Runner progress</b></summary>

The runner binds a checkpoint to its API workflow template. To continue with a changed sampler or graph, use a separate checkpoint. A run that has already dispatched a job requires its original workflow fingerprint.

The **MMH3 Runs** sidebar tab lists checkpoints in the output folder, with progress, the current segment and the last error. The first visit builds the local `.mmh3-runs.sqlite3` index. New runner saves register automatically. Click **Refresh** after copying a checkpoint into the output folder. **Pause** finishes the current segment, **Cancel** stops only that runner's prompt, and **Resume** clears a pause request. A runner that already exited must be started again from the terminal.

</details>

## Troubleshooting

| Problem | Try this |
| --- | --- |
| Missing nodes | Check the ComfyUI console for import errors, then restart and refresh the browser. |
| A model is not found | Check the model folders above. In **H3 Engine**, select the file instead of Auto. |
| "Invalid file" on an empty loader | Pick a file, or bypass the loader with **Ctrl+B** if you don't need it. |
| Missing `H3FlowTrajectory` or similar nodes | Only Progressive handoff needs them; install the extensions named in its note. |
| Out of memory | Lower the resolution or length; make long videos with Continue or MMH3 Long Video Studio. |
| A saved result is not listed | Click Refresh (**R**) in ComfyUI; keep **path override** empty in MMH3 Load. |
| A workflow looks broken after an update | Open the latest example workflow from this folder. |
| Refine reports missing sampling provenance | Pack the source with its sampling profile. Exact tail reuse also requires the executed sigmas. |
| Protected Continue reports a missing audio timeline | Use a source saved with its audio timeline, or choose generated audio for the continuation. |

To update, run `git pull --ff-only` in the node folder, or replace the folder with the new ZIP. Keep your own workflows elsewhere.

When reporting a bug, include the ComfyUI version, the workflow JSON and the first error from the console.

## Native H3 components and reproducibility

- **Auto models:** only compatible task-named stock H3 safetensors are considered; pruned INT8 ConvRot has priority. A missing task checkpoint or VAE stops with an installation/selection error. HyperFlow Flash/GGUF, VDN and QuantFunc need their own loaders and are excluded. Explicitly selected renamed stock files remain supported; their task family may be unknown.
- **Decoder VAE:** in H3 Engine advanced settings, keep *Same as encoder* or select **Sol Auto** / an explicit Sol-H3-VAE filename. Put the weights in `models/vae/`. Sol Auto requires exactly one matching file. Video VAE remains the encoder used for references, keyframes, control and imported clips. **H3 Re-decode Latent** also accepts Sol Auto. No weights are downloaded automatically.
- **Sol:** noncausal whole-clip, distilled video decoding; audio VAE is unchanged. It cannot use the TAEH3/TRT streaming implementation. Start with a short saved latent and compare faces, textures and VRAM to stock INT8 VAE. Decoder class, filename, effective compute dtype and distillation status are recorded. VAE Compute Dtype is optional and requires the matching core node.
- **Native H3 context windows:** H3 Engine → advanced **Context windows → Native H3**. Defaults: 124-frame window, 39-frame overlap, pyramid fusion, FreeNoise enabled. Both lengths must use 17n+5; overlap must be shorter than the window. Supported in Generate, Continue, Edit and full-frame Refine. Tile refine rejects this setting explicitly. This is AV-aware windowing inside sampling; it does not replace scene planning or identity re-anchoring.
- **Learned upscale:** the adapter prefers the native core pair when both schemas match; otherwise Plus/LBH remains supported. Native execution uses the host's device/dtype/offload policy; the cuda/bf16 defaults mean host-managed execution. Explicit device/precision overrides require Plus/LBH. The offload toggle applies to Plus/LBH only. Native weights must be selected by their installed filename (typically `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`). Refinement still runs after spatial enlargement.
- **Long Video Studio:** auto continuation now saves the accepted segment, persists a handoff UUID, ends its graph and queues a fresh top-level prompt containing only the project key. No previous packet or expanded graph is forwarded. Duplicate handoff reservations are ignored; a foreign prompt cannot consume a pending handoff. After cancellation, failed validation or restart, use **recover**, inspect the project, then **generate_next**. Models may remain cached; this bounds graph lifetime, not GPU allocator caches.
- **FastH3 V2:** retained the official ComfyUI 8-step simple/res_multistep recipe and 10/3 AV shifts. It records the executed sigma tensor, training scope (T2VA), integration scope (ComfyUI T2VA/I2VA/FL2VA), and that equivalence with FastVideo's trained ladder is unverified. Ref2VA is experimental, not established parity. Do not substitute an unverified manual ladder as a fix.
- **Archives:** new compact-engine runs record actual sigmas/dtype, resolved model names, inexpensive file identities (size/mtime, **not content hashes**), runtime versions, requested engine configuration, effective context-window settings and decoder metadata. LoRA hashes retain their existing contract.
- **Validation:** CPU/schema tests verify orchestration and graph contracts. GPU smoke reports end-to-end time and workflow SHA256; it does not measure per-stage time, peak VRAM or perceptual quality. Windows/4090 quality and speed comparisons of the new core components remain a separate GPU acceptance run.

Upstream contracts: [H3 windows](https://github.com/Comfy-Org/ComfyUI/pull/17425), [native upscale](https://github.com/Comfy-Org/ComfyUI/pull/17412), [Sol decoder](https://github.com/Comfy-Org/ComfyUI/pull/17411), [VAE compute dtype](https://github.com/Comfy-Org/ComfyUI/pull/17450), [FastH3 V2 training scope](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2).

## License

[LICENSE](LICENSE)
