# MMH3 Media for ComfyUI

MMH3 Media generates video with synchronized sound using MiniMax H3. You can start with a prompt, guide a shot with reference images or use your own soundtrack. When you save a clip, you get a video to play and an editable `.mmh3` file. Open that file later to extend the shot, change the picture while keeping the sound, or render it at a higher resolution.

## Install

Use a ComfyUI installation with MiniMax H3 support. This package targets ComfyUI 0.46.0 and uses the Python packages that come with it.

1. On this repository's GitHub page, choose **Code > Download ZIP**. Extract the package into `ComfyUI/custom_nodes/ComfyUI_mmh3_media/` so that `__init__.py` sits directly inside that folder.
2. Put the model files in the folders below. For the first workflow, use an **H3 FL2VA** checkpoint, the H3 text encoder and both VAEs.
3. Restart ComfyUI and refresh the browser.

| Model | Folder under ComfyUI |
| --- | --- |
| H3 FL2VA for prompts and start or end frames | `models/diffusion_models/` |
| H3 Ref2VA for reference images or clips | `models/diffusion_models/` |
| H3 Qwen3-VL text encoder | `models/text_encoders/` |
| H3 video VAE and H3 audio VAE | `models/vae/` |

## Make your first clip

1. Drag [mmh3_quick_start.json](example_workflows/mmh3_quick_start.json) from the installed package onto the ComfyUI canvas.
2. In **MMH3 Create**, describe what happens in the shot and what you want to hear. The example already has a prompt if you want to try it as it is.
3. Click **Run**. **H3 Generate** finds the models automatically and makes the clip. The save node writes the video and the `.mmh3` file in the ComfyUI output folder using the prefix `MMH3/QuickStart`.

The workflow opens in App Mode with the prompt, task and seed; switch to the graph to add nodes. Add **H3 Engine** to choose models or speed, **H3 Video Settings** for size and length: connect the engine to the `engine` input of **H3 Generate** and insert the settings between **MMH3 Create** and **H3 Generate**. Without **H3 Engine**, Generate, Continue and Edit use Auto. Auto sampling picks **Turbo - 8 steps** for Ref2VA (**Turbo - 4 steps** if only that LoRA is installed) and **Turbo - 4 steps** for FL2VA; without a matching turbo LoRA it uses **Standard - 20 steps**.

The prompt editor of **MMH3 Create** checks the prompt structure against the MiniMax H3 prompt guide and lists hints; it never changes your text. **Insert H3 structure** adds the alignment line and empty fields of a mode.

For editing, set **Encoding** in **MMH3 Save Result** to **Custom** and `format` to `mov (ProRes 422 HQ)`: a 10-bit master with 24-bit PCM sound. In **Advanced**, `loudness` applies one gain toward a delivery target such as −14 LUFS (the `.mmh3` keeps the original sound), `clean_head` warns about a click in the first 0.6 s or fades it out, `crf` sets the encoder quality (−1 keeps its default), and `subtitles` writes `.srt` and `.vtt` files next to the video from the quoted lines and time codes in the prompt.

If a run stops after sampling, the sampled latent waits in `output/MMH3/_recovery` until the result is saved; open it in **H3 Re-decode Latent**.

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
| Upscale a clip | Open [Upscale](example_workflows/mmh3_upscale.json) and select a saved clip. It needs H3 latent upscale weights in `models/latent_upscale_models/`. The models come from **H3 Engine** and the tile size is chosen automatically; the plan is written under **H3 Refine**. |
| Join clips | Open [Stitch](example_workflows/mmh3_stitch.json) to join clips with a cut or crossfade. |

The [example workflows](example_workflows) also include [pose guidance](example_workflows/mmh3_control.json) and [inpainting](example_workflows/mmh3_inpaint.json). For batch jobs, use the [API templates](example_workflows/automation) with `python automation_runner.py --help`.

The nodes MMH3 Compare, MMH3 Export, MMH3 Preview, H3 Conditioning Cache, H3 Prepare Keyframe, MMH3 Mask Timeline, MMH3 Mask For Segment, MMH3 Repair Compare, MMH3 Unpack, MMH3 Video Upscale, H3 Reference Cards, Prepare H3 Segment, MMH3 Preflight, MMH3 Reference Report, H3 Reference Image Size and Video Reference · Timeline are deprecated and will be removed in the next release.
