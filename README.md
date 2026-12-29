# MMH3 Media for ComfyUI

> [!WARNING]
> **The 29 December 2026 update breaks compatibility with older workflows.** If you’re upgrading, open the matching [example workflow](example_workflows) from this version, then copy over your prompts and settings. Save it as a new workflow so you still have the original.

MMH3 Media generates video with synchronized sound using MiniMax H3. You can start with a prompt, guide a shot with reference images or use your own soundtrack. When you save a clip, you get a video to play and an editable `.mmh3` file. Open that file later to extend the shot, change the picture while keeping the sound, or render it at a higher resolution.

## Install

Use ComfyUI 0.46.0 or later with MiniMax H3 support and its bundled Python packages. The node schemas and example workflows passed CPU validation on ComfyUI 0.50.0. Some optional presets require additional nodes.

1. On this repository's GitHub page, choose **Code > Download ZIP**. Extract the package into `ComfyUI/custom_nodes/ComfyUI_mmh3_media/` so that `__init__.py` sits directly inside that folder.
2. Put the model files in the folders below. For the first workflow, use an **H3 FL2VA** checkpoint, the H3 text encoder and both VAEs.
3. Restart ComfyUI and refresh the browser.

| Model | Folder under ComfyUI |
| --- | --- |
| [H3 FL2VA](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/diffusion_models) for prompts and start or end frames | `models/diffusion_models/` |
| [H3 Ref2VA](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/diffusion_models) for reference images or clips | `models/diffusion_models/` |
| [H3 Qwen3-VL text encoder](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/text_encoders) | `models/text_encoders/` |
| [H3 video VAE and H3 audio VAE](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `models/vae/` |

For **Video VAE**, choose a `minimax_h3_video_vae_*` file. The optional Sol models only decode video. Select one under **Decoder VAE**. Auto recognizes official filenames in subfolders. If several builds are installed, you can select the exact file in **H3 Engine**.

## Make your first clip

1. Drag [mmh3_quick_start.json](example_workflows/mmh3_quick_start.json) from the installed package onto the ComfyUI canvas.
2. In **MMH3 Create**, describe what happens in the shot and what you want to hear. The example already has a prompt if you want to try it as it is.
3. Click **Run**. **H3 Generate** finds the models automatically and makes the clip. The save node writes the video and the `.mmh3` file in the ComfyUI output folder using the prefix `MMH3/QuickStart`.

The workflow opens in App Mode with the prompt, task and seed; switch to the graph to add nodes. Add **H3 Engine** to choose models or speed, **H3 Video Settings** for size and length: connect the engine to the `engine` input of **H3 Generate** and insert the settings between **MMH3 Create** and **H3 Generate**. Without **H3 Engine**, Generate, Continue and Edit use Auto. Auto sampling picks **Turbo - 8 steps** for Ref2VA (**Turbo - 4 steps** if only that LoRA is installed) and **Turbo - 4 steps** for FL2VA; without a matching turbo LoRA it uses **Standard - 20 steps**.

### Choose a Turbo LoRA

For the optional [LightX2V Turbo adapters](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/main), put one copy of each file you want in `models/loras/` or a subfolder. Keep the original filenames. Each preset uses strength 1.0.

| Task | Turbo - 4 steps | Turbo - 8 steps |
| --- | --- | --- |
| FL2VA | `minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors` | `minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors` |
| Ref2VA | `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` | `minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors` |

Both presets use Euler with the simple scheduler. MMH3 sets video/audio shifts to **6/3 for FL2VA** and **12/3 for Ref2VA**. The [LightX2V shift recommendation](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/57) applies to FL2VA only.

Select the eight-step FL2VA preset manually. If Auto cannot identify a unique adapter, it tries the next eligible preset. Selecting Turbo explicitly reports missing or duplicate files.

### Use a complete accelerated checkpoint

Select a preset below and leave **Checkpoint** on **Auto** to find the matching file in `models/diffusion_models/`. Keep **LoRA mode** on **auto**. These presets need no Turbo LoRA. Leave both the preset and checkpoint on **Auto** to use a base H3 model.

| Preset and weights | Intended input | Sampler / scheduler | Video / audio shift |
| --- | --- | --- | --- |
| [FastH3 V2 - 8 steps](https://huggingface.co/FastVideo/FastVideo-FastH3-Comfy/tree/main/diffusion_models) | Text prompt | res_multistep / simple | 10 / 3 |
| [FastH3 OmniRef - 8 steps](https://huggingface.co/FastVideo/FastH3-Omni-Comfy/tree/main/diffusion_models) | Ref2VA references | Euler / simple | 12 / 3 |
| [TurboH3 I2VA - 4 steps](https://huggingface.co/Kijai/MiniMax-H3_comfy/tree/main/diffusion_models) | First frame only | Euler / simple | 12 / 3 |

Both FastH3 presets use native VSA. For TurboH3, keep the [four-update schedule](https://huggingface.co/TurboDiffusion/TurboH3-FL2VA-I2VA) paired with the I2VA checkpoint. H3 Engine warns about mismatched manual selections and keeps your choices.

### H3 Express Fast

For a three-call text-to-video render, connect **H3 Engine** to **H3 Generate** and select `H3 Express Fast + LynnReal` or `H3 Express Fast + SMD + LynnReal`. Leave **LoRA mode** on **auto**, **Optimizations** on **Off**, and both decoder controls at their defaults. Both presets use Euler with sigmas `1, 0.96, 0.706, 0`. SPEED runs the first step at 0.75 resolution and the other two at full resolution. Sol block-sparse attention uses tau 1.3 with a dense start. LynnReal decodes the video, and the H3 audio VAE handles sound.

| Express Fast dependency | Where it goes |
| --- | --- |
| [LightX2V 4–8 step DARE-TIES](https://huggingface.co/silveroxides/MiniMax-H3_tests/blob/main/experimental/minimax_h3_fl2v_lightx2v_turbo_4to8step_v0.1-v1.0_768p_v4_step600_dareties.safetensors) | `models/loras`, strength 0.90 in both presets |
| [SMD T2VA 4-step](https://huggingface.co/zjwfufu/SMD-MiniMax-H3-T2VA-4step-ComfyUI) | `models/loras`, only for the SMD preset, loaded second at 0.30 |
| [LynnReal light VAE](https://huggingface.co/Kijai/MiniMax-H3-experimental/blob/main/minimax_h3_lynnreal_light_vae_int8_convrot.safetensors) | `models/vae`, as the video decoder |
| [ComfyUI-SPEED-Sampler](https://github.com/StanLukuvka/ComfyUI-SPEED-Sampler) and [H3 AdaLN LoRA Fix](https://github.com/PlagueKind/ComfyUI-PlagueKind-Nodes/tree/main/ComfyUI-H3-AdaLN-LoRA-Fix) | Install the custom nodes alongside ComfyUI with native Block Sparse Attention and Comfy Kitchen INT8 attention. Follow the AdaLN node's setup for the pruned checkpoint. SPEED uses the [PolyForm Noncommercial license](https://github.com/StanLukuvka/ComfyUI-SPEED-Sampler#license). |

The external benchmark measured 10.7× for the turbo preset and 10.6× with SMD on a 5-second shot, using the pruned INT8 FL2VA checkpoint on an RTX 5090. These figures refer to warm renders. [H3 Speedups benchmark](https://plox-1.github.io/h3-speedups/#board=mixes&rank=quality)

### Other generation options

The prompt editor of **MMH3 Create** checks the prompt structure against the MiniMax H3 prompt guide and lists hints. It never changes your text. **Insert H3 structure** adds the alignment line and empty fields of a mode.

For four-step text-to-video or reference-to-video with synchronized sound, select **AnyFlow 2.0 - 4 steps** in **H3 Engine** and connect it to **H3 Generate**. Use a plain FL2VA checkpoint for a text-only shot and a plain Ref2VA checkpoint for reference inputs. Install the [NVlabs ComfyUI branch](https://github.com/NVlabs/AnyFlow/tree/anyflow2-comfyui) on ComfyUI 0.47 or later and put the matching `AnyFlow2-H3-T2VA-33B-4step.pt` or `AnyFlow2-H3-Ref2VA-33B-4step.pt` in `models/loras/`. The preset applies the matching video/audio adapter at strength 1 and runs Euler with its four-step schedule. Choose a different preset for first/last-frame guidance, Continue, Edit or H3 diffusion refinement. [Official weights](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections)

For editing, set **Encoding** in **MMH3 Save Result** to **Custom** and `format` to `mov (ProRes 422 HQ)`: a 10-bit master with 24-bit PCM sound. In **Advanced**, `loudness` applies one gain toward a delivery target such as −14 LUFS (the `.mmh3` keeps the original sound), `clean_head` warns about a click in the first 0.6 s or fades it out, `crf` sets the encoder quality (−1 keeps its default), and `subtitles` writes `.srt` and `.vtt` files next to the video from the quoted lines and time codes in the prompt.

If a run stops after sampling, the sampled latent waits in `output/MMH3/_recovery` until the result is saved; open it in **H3 Re-decode Latent**.

## Start a chain of clips

Open [Start](example_workflows/mmh3_start.json) to make the first clip of a shot that you will extend. As it is, the clip starts from the prompt in **MMH3 Create**. To start from an image, select the bypassed **Optional first frame** node, press **Ctrl+B** to enable it and choose the picture. **H3 Video Settings** sets the size and length. The clip is saved with the prefix `MMH3/Start`; extend it with [Continue with references](example_workflows/mmh3_continue.json).

## Use your own soundtrack

Connect a **Load Audio** node to the `source_audio` input of **H3 Generate**. With **Source audio** on **Auto**, the track is kept exactly; without a connected track, H3 generates the sound. The clip length comes from **H3 Video Settings**, not from the track. With **Audio fit** on **cut**, a longer track is trimmed and a shorter one is padded with silence; **stretch** fits the whole track into the clip without changing its pitch. The saved clip plays your audio rather than a regenerated copy.

## Make a long video

Use this for a full song or voice track. It needs the **H3 Ref2VA** model.

1. Open [Long video](example_workflows/mmh3_long_video.json). Load a character image and the full audio track.
2. In **MMH3 Long Video Studio**, name the project and set `scene_seconds` (5 to 15.1). The models are found automatically when the project is created; to pick other files, connect an **H3 Engine** to `engine`. Optional `shot_list`: one scene per paragraph, and `[6s]` at its start or end sets its length; the audio track still sets the total length.
3. Run with `action` on `generate` (the **Generate drafts** button): every scene gets a draft in one run. A scene that fails is skipped and retried by the next `generate`. Pause in the MMH3 Runs side panel or cancel in ComfyUI to stop after the current scene.
4. Watch the drafts. Select a weak take, run `retake` for that scene and `generate` again; `accept` keeps a specific take. Then run `assemble`: each scene uses its accepted take, otherwise its latest one, and the status names those scenes. The video and the `.mmh3` file appear in `output/<project>`.

Run `generate` again with the same project name to resume after a restart; finished drafts and accepted takes stay. To extend one shot without a prepared track, use [Continue with references](example_workflows/mmh3_continue.json) instead.

## Work with a saved clip

| To do this | Start here |
| --- | --- |
| Transfer a performance to another character | Open [Single-shot motion transfer](example_workflows/mmh3_motion_transfer.json). Load a source video and a character image. Describe both panels and the movement in **H3 Motion Transfer**. Set **width** and **height** for the output and **guide_width** for the source panel. A narrower guide uses less canvas space and retains the source proportions. The workflow saves only the generated right panel with the source soundtrack and frame rate. |
| Continue a shot with the same subject | Open [Continue with references](example_workflows/mmh3_continue.json). Select the saved `.mmh3` in **Source**, choose an identity image and describe the next shot. Set **Review** to **Accept** when you want to continue from that take. To hold the face and color to the first frame of the scene in static or medium shots, set **Keystone** to **Chain root** in **Advanced**. To continue from an earlier point of the take, set **Continue from** in **Advanced**. Prompt time codes such as `[0s-2s]` count from the first new frame; `prompt_timing` = `whole_window` counts from the start of the window. |
| Change the picture or sound | Open [Edit](example_workflows/mmh3_edit.json) and select a saved clip. The default regenerates the picture and keeps the sound. Set **picture** to **Keep** and **sound** to **Regenerate** to regenerate only the sound. To keep the sound of another take, leave **Edit** on **Video and audio** and connect that take to **Source B**: the result uses its sound. |
| Change the aspect ratio | Add **H3 Reframe** after a saved clip to change it to 9:16, 1:1 or 4:5 without cropping: **H3 Generate** paints the margins, and the sound and timing stay. Connect its `audio` output to the `source_audio` input of **H3 Generate**. Like inpainting, it needs an H3 Fun Control model in `models/model_patches/`. |
| Loop a clip or add frames before it | In [Edit](example_workflows/mmh3_edit.json), set **Edit** to **Loop** or **Prepend**. **Loop** generates **gap_frames** that lead from the last frame back to the first; **Prepend** generates **New frames** that lead into the first frame. The video contains the whole clip and the new frames, with the source sound unchanged. Prompt time codes count from the first new frame; for **Loop** and **Bridge two clips**, `prompt_timing` = `whole_window` counts from the start of the window. |
| Repair a few frames | In **Project Manager**, pin two takes and open the frame comparison. It shows a sync score and a sound check for each take, and a strip of where the takes differ; click the strip to jump there. Choose **Repair this interval**, select the take and mark the first and last frames. Generate the repair, then review the new draft. |
| Replace one line of dialogue | In **H3 Edit**, set **Edit** to **Repair interval**, set the start and end of the line and connect a recorded line to `new_line`; to take the interval from a timed line of the prompt, set `prompt_line` in **Advanced**. The lips are redrawn to the recording, and the sound outside the line stays exact. |
| Choose between takes | In **Project Manager**, give each take a rating and a note, search the takes or filter them by minimum rating. Accepting another take needs no new render. Going back to an earlier take makes the following scenes that continued exactly from it accepted again, if their archives are intact. Removed takes go to the trash. Takes are hard links to the saved files, so do not overwrite a take's file in place with another program. |
| Upscale a clip | Open [Upscale](example_workflows/mmh3_upscale.json), select an archive with an H3 latent and choose a **method** in **H3 Refine**. Use **full_frame** or **tiles** for a custom scale and denoise strength. Use **steppe_spatial_x2** for exactly 2× width and height, **steppe_temporal_x2** for 24 → 48 fps, or **steppe_spatial_temporal_x2** for both. |
| Join clips | Open [Stitch](example_workflows/mmh3_stitch.json) to join clips with a cut or crossfade. |

The [example workflows](example_workflows) also include [pose guidance](example_workflows/mmh3_control.json) and [inpainting](example_workflows/mmh3_inpaint.json). For batch jobs, use the [API templates](example_workflows/automation) with `python automation_runner.py --help`.

### Repair motion blur at 24 fps

Install [HyRo34 Temporal Upscaler v3](https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler). Put [BobMcoy’s V3-A weights](https://huggingface.co/BobMcoy/MinimaxH3_Temporal_Upscaler4x) (`minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors`) in `models/h3_temporal_models/` and restart ComfyUI. These weights are licensed under **CC BY-NC 4.0 for non-commercial use only**.

Open [Upscale](example_workflows/mmh3_upscale.json) and load an `.mmh3` archive with the original H3 latent. The shot must be at least 22 frames long. In **H3 Refine** (labeled **3 · Upscale**), set **method** to `desmear_v3`.

The detector expands fast motion up to 4× internally. A masked two-step DMAD pass uses the H3 model and saved conditioning inputs. It skips calm clips and can cover the full shot for widespread motion. Scale, denoise, steps and tile controls are ignored. Expanded clips can require substantial VRAM. Try a short shot first. Output keeps the original dimensions, duration and **24 fps**. Keep source audio uses the original soundtrack. Turning it off decodes the original audio latent. Keep the input archive for latent editing and continuation. The new archive is for playback.

### Steppe in H3 Refine

Install [ComfyUI-Steppe](https://github.com/tensorforger/ComfyUI-Steppe) with H3 Video support (tested with 1.4.1). Select **4step** for a fast pass or **base** for the 30-step model. Leave **steps** at 0 to use the model default. The Steppe loader can download the selected checkpoint on first use. For offline use, place the matching `steppe_h3_video_259M_*.safetensors` file in `models/latent_upscale_models/`. [H3 Video weights](https://huggingface.co/TensorForger/Steppe-H3-Video/tree/main)

Spatial upscale keeps an editable joint H3 latent at 24 fps. Temporal upscale needs at least 22 source frames. For a 22-frame clip, Steppe decodes 39 frames and MMH3 holds the last frame for five more ticks, giving 44 frames at 48 fps and the original running time. **Keep source audio** retains the source soundtrack. The temporal archive contains the playback result. Use the original 24 fps archive for further latent edits or continuation.
