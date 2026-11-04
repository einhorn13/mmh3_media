# MMH3 Media for ComfyUI

**Video with synchronized sound from MiniMax H3 — generate, continue, edit and refine in a few nodes.**

MMH3 Media is a set of ComfyUI nodes and ready-made workflows for the MiniMax H3 audio-video model. Every result is saved as an `.mmh3` file that keeps the video, sound, prompt, references and generation state together, so you can continue, edit or upscale it later.

[Features](#features) · [Install](#installation) · [Quick start](#quick-start) · [Workflows](#workflows) · [Nodes](#main-nodes) · [Presets](#sampling-presets) · [Tips](#tips) · [Help](#troubleshooting) · [Changes](#changelog)

## Features

- **Short, readable graphs.** Each task is one node: **H3 Generate**, **H3 Continue**, **H3 Edit**, **H3 Refine**. Models, sampling and decoding happen inside.
- **Models picked for you.** **H3 Engine** finds the right checkpoint, text encoder and VAEs, and uses the fast Turbo preset when its LoRA is installed. Every choice can be overridden.
- **Drag-and-drop media.** Drop pictures, videos or audio into **MMH3 Create**. Click a card to insert its tag, such as `<Picture 1>`, into the prompt.
- **Your soundtrack stays yours.** Keep a song or voice track during generation and extend it across continuations without re-encoding.
- **Continue and pick the best take.** Extend a scene, reroll it, start a new scene, then accept the take you like. **MMH3 Long Video Studio** builds a long music video scene by scene.
- **Edit, bridge, upscale, control.** Regenerate the picture or the sound separately, bridge two clips, upscale, follow a pose or depth video, or replace an object by mask.
- **Fast iterations.** Models stay loaded between runs: changing the prompt or seed only samples again. Decode a quick draft first and the final quality later, without sampling again.

## Installation

You need ComfyUI with MiniMax H3 support. In the ComfyUI folder:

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

- **Refine / upscale:** [H3 Latent Upscaler Plus](https://github.com/xmarre/Comfyui_Minimax_h3_latent_Upscaler-Plus) or the original [LBH upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler), with its weights.
- **Control and inpaint:** an H3 Fun Control checkpoint in `models/model_patches/` or `models/controlnet/`.
- **Inpaint by object:** SAM 3.1 in `models/checkpoints/`.
- **FastH3 V2:** a complete [FastH3 Comfy checkpoint](https://huggingface.co/FastVideo/FastVideo-FastH3-Comfy) for fast text-to-video.
- **SageAttention:** [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) and the `sageattention` package.

## Quick start

```mermaid
flowchart LR
    C["MMH3 Create<br/>prompt + media"] --> V["H3 Video Settings<br/>format + length"] --> G["H3 Generate"] --> S["MMH3 Save Result<br/>video + .mmh3"]
    E["H3 Engine<br/>models + quality"] --> G
```

1. Drag [Control generate](example_workflows/mmh3_control_generate.json) onto the ComfyUI canvas.
2. For an ordinary generation without a pose or depth video, select **2 · Control video** and **3 · Control** and press **Ctrl+B** to bypass them.
3. In **MMH3 Create**, write a prompt. Add media with **+ Media** or drag files onto the tray. Leave it empty for text-to-video.
4. For references, choose **References to video** and click a card to insert its tag into the prompt. Image cards can also be the first or last frame.
5. Choose the aspect ratio and length in **H3 Video Settings**. **Auto** follows your first image.
6. Press **Run**. **MMH3 Save Result** shows the video and saves both the video file and the `.mmh3`.

To continue, open [Continue with references](example_workflows/mmh3_continue_references.json) and load the saved `.mmh3` in **1 · Source**.

## Workflows

All workflows are in [example_workflows](example_workflows). Optional loaders, such as a reference picture or an end frame, sit next to the main nodes in bypass mode: select one and press **Ctrl+B** to use it. The same key bypasses an optional step you don't need.

| Task | Workflow | What it does |
| --- | --- | --- |
| Generate | [Control generate](example_workflows/mmh3_control_generate.json) | Compact graph: **MMH3 Create → H3 Video Settings → H3 Generate**. Follows a pose, depth or edge video; bypass the two control nodes for plain text, frame or reference video. |
| | [Detailed FL2VA](example_workflows/mmh3_f01_fl2va_detailed.json) | Text-to-video with optional first and last frames, every H3 step as its own node. |
| | [Detailed Ref2VA](example_workflows/mmh3_f01_ref2va_detailed.json) | Video from picture and optional video references, every H3 step as its own node. |
| Continue | [Continue with references](example_workflows/mmh3_continue_references.json) | Extend, reroll, start a new scene and accept takes with **Review H3 Segment**, while re-anchoring the identity picture. For a plain continuation, bypass **2 · Identity reference** and **3 · Set Picture 1**, set **task_family → auto** in the Continue options and rewrite the prompt. |
| Edit | [Inpaint](example_workflows/mmh3_inpaint.json) | Track an object with SAM 3.1 and replace it from a prompt. |
| | [Control refine](example_workflows/mmh3_control_refine.json) | Set **Control → Inpaint** and enable the mask loader to regenerate a masked area. Keep the control video only as optional pose guidance; otherwise bypass it. |
| Refine | [Control refine](example_workflows/mmh3_control_refine.json) | **H3 Refine** with structural guidance; bypass the control nodes for a plain full-frame or tile upscale. |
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
| **H3 Refine** | Upscale and refine an existing result. |
| **H3 Control** | Pose, depth or edge guidance, or masked inpaint, for the next Generate, Continue or Refine. |
| **MMH3 Save Result** / **MMH3 Load** | Save the video and `.mmh3`; open a saved result again. |
| **H3 Re-decode Latent** | Decode a saved result again, e.g. draft first, final quality later. |
| **MMH3 Add Reference** / **MMH3 Put · Advanced** | Add a reference, or replace a frame or resource in a packet. |
| **MMH3 Video Stitch** | Join clips into one video with matching sound. |
| **MMH3 Long Video Studio** | Long video for one song, scene by scene, with review of every take. |

## Sampling presets

Choose a preset in **H3 Engine → Preset** (or in **H3 Sampling** in the detailed workflows). **Auto** uses Turbo 4 steps when its LoRA is installed, otherwise Standard 20 steps. A preset you select explicitly stops with an error that names the missing LoRA file instead of running without it. Under the preset selector a status line shows which files the preset will load, or which one is missing (✗); press **R** after installing a file.

| Preset | Steps | Needs |
| --- | --- | --- |
| Standard - 20 steps | 20 | — |
| Turbo - 4 steps | 4 | FL2VA: `minimax_h3_fl2va_turbo_4step_v1.3_768p_bf16` (or the older `minimax_h3_fl2v_turbo_4step_v1.1_768p_comfyui_bf16`); Ref2VA (shifts 12/3): `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16`, or v0.1 |
| Turbo - 8 steps | 8 | FL2VA: `minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16`; v1.0 768p or its `resized_avg_rank_24` copy is used if v1.1 is not installed. Ref2VA (shifts 12/3): `minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16`, or v1.0 768p |
| FastH3 V2 - 8 steps | 8 | A FastH3 V2 checkpoint |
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
<summary><b>Prompt tags</b></summary>

`<Picture 1>`, `<Video 1>` and `<Audio 1>` refer to references in their current order. The tray, the Create inputs and the archive gallery show the same tags. Removing or reordering references can renumber them.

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
| Red "missing" MMH3 nodes in an older workflow | These rarely used nodes were removed: MMH3 Generate (legacy), H3 Model for Task (legacy), MMH3 Chain Start / Commit / Validate, MMH3 Control Configure / Preflight, MMH3 Masked Edit Condition, MMH3 H3 Control Apply, MMH3 Reference Cache Store / Get / Verify, MMH3 Resolve Report, MMH3 Inspect, MMH3 H3 Provenance / Compatibility, MMH3 H3 Decoded Upscale Prepare, MMH3 H3 External Tile Finalize, MMH3 H3 Audio Master Timeline, MMH3 Long Video Upscale Settings, MMH3 Automation Report, MMH3 Batch Stitch, MMH3 Put (simple), MMH3 Move, MMH3 Source LoRA List and MMH3 Reference Schedule. Rebuild the step with H3 Continue, H3 Control, MMH3 Add Reference / MMH3 Put · Advanced or MMH3 Preflight, or start from a current example. |
| An old `.mmh3` will not open | Archives from before format v0.3 are not supported. |

To update, run `git pull --ff-only` in the node folder, or replace the folder with the new ZIP. Keep your own workflows elsewhere.

When reporting a bug, include the ComfyUI version, the workflow JSON and the first error from the console.

## Changelog

**2026-11-04** — Workflows and nodes simplified: 27 rarely used nodes removed and the example workflows rebuilt around H3 Generate, Continue, Edit, Refine and Control. **This breaks older workflows** that use the removed nodes; start from the current examples (see [Troubleshooting](#troubleshooting) for the list). Also: Turbo presets use the latest lightx2v LoRAs and support Ref2VA, a missing preset LoRA is an error, and the preset selector shows whether its files are installed.

## License

[LICENSE](LICENSE)
