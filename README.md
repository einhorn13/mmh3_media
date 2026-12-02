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
3. Leave **H3 Engine** on **Auto** and click **Run**. **H3 Engine** is optional: without it, Generate, Continue and Edit also use Auto. **H3 Generate** makes the clip. The save node writes the video and the `.mmh3` file in the ComfyUI output folder using the prefix `MMH3/QuickStart`.

To choose the duration or resolution, insert **H3 Video Settings** between **MMH3 Create** and **H3 Generate**.

For editing, set `format` in **MMH3 Save Video** to `mov (ProRes 422 HQ)`: a 10-bit master with 24-bit PCM sound. In **Advanced**, `subtitles` writes `.srt` and `.vtt` files next to the video from the quoted lines and time codes in the prompt.

## Use your own soundtrack

Connect a **Load Audio** node to the `source_audio` input of **H3 Generate**. With **Source audio** on **Auto**, the track is kept exactly; without a connected track, H3 generates the sound. The clip length comes from **H3 Video Settings**, not from the track. With **Audio fit** on **cut**, a longer track is trimmed and a shorter one is padded with silence; **stretch** fits the whole track into the clip without changing its pitch. The saved clip plays your audio rather than a regenerated copy.

## Make a long video

Use this for a full song or voice track. It needs the **H3 Ref2VA** model.

1. Open [Long video](example_workflows/mmh3_long_video.json). Load a character image and the full audio track.
2. In **MMH3 Long Video Studio**, name the project and set `scene_seconds` (5 to 15.1). The models are found automatically when the project is created; to pick other files, connect an **H3 Engine** to `engine`. Optional `shot_list`: one scene per paragraph, and `[6s]` at its start or end sets its length; the audio track still sets the total length.
3. Run with `action` on `generate` (the **Generate drafts** button): every scene gets a draft in one run. A scene that fails is skipped and retried by the next `generate`. Pause in **MMH3 Runs** or cancel in ComfyUI to stop after the current scene.
4. Watch the drafts. Select a weak take, run `retake` for that scene and `generate` again; `accept` keeps a specific take. Then run `assemble`: each scene uses its accepted take, otherwise its latest one, and the status names those scenes. The video and the `.mmh3` file appear in `output/<project>`.

Run `generate` again with the same project name to resume after a restart; finished drafts and accepted takes stay. To extend one shot without a prepared track, use [Continue with references](example_workflows/mmh3_continue.json) instead.

## Work with a saved clip

| To do this | Start here |
| --- | --- |
| Transfer a performance to another character | Open [Single-shot motion transfer](example_workflows/mmh3_motion_transfer.json). Load a source video and a character image. Describe both panels and the movement in **H3 Motion Transfer**. Set **width** and **height** for the output and **guide_width** for the source panel. A narrower guide uses less canvas space and retains the source proportions. The workflow saves only the generated right panel with the source soundtrack and frame rate. |
| Continue a shot with the same subject | Open [Continue with references](example_workflows/mmh3_continue.json). Select the saved `.mmh3` in **Source**, choose an identity image and describe the next shot. Set **Review** to **Accept** when you want to continue from that take. To hold the face and color to the first frame of the scene in static or medium shots, set **Keystone** to **Chain root** in **Advanced**. To continue from an earlier point of the take, set **Continue from** in **Advanced**. Prompt time codes such as `[0s-2s]` count from the first new frame; `prompt_timing` = `whole_window` counts from the start of the window. |
| Change the picture or sound | Open [Edit](example_workflows/mmh3_edit.json) and select a saved clip. The default regenerates the picture and keeps the sound. To keep the sound of another take, connect it to **Source B** and set **Audio from** to **Source B**. |
| Loop a clip or add frames before it | In [Edit](example_workflows/mmh3_edit.json), set **Edit** to **Loop** or **Prepend**. **Loop** generates **gap_frames** that lead from the last frame back to the first; **Prepend** generates **New frames** that lead into the first frame. The video contains the whole clip and the new frames, with the source sound unchanged. Prompt time codes count from the first new frame; for **Loop** and **Bridge two clips**, `prompt_timing` = `whole_window` counts from the start of the window. |
| Repair a few frames | In **Project Manager**, pin two takes and open the frame comparison. It shows a sync score and a sound check for each take, and a strip of where the takes differ; click the strip to jump there. Choose **Repair this interval**, select the take and mark the first and last frames. Generate the repair, then review the new draft. |
| Upscale a clip | Open [Upscale](example_workflows/mmh3_upscale.json) and select a saved clip. It needs H3 latent upscale weights in `models/latent_upscale_models/`. |
| Join clips | Open [Stitch](example_workflows/mmh3_stitch.json) to join clips with a cut or crossfade. |

The [example workflows](example_workflows) also include [pose guidance](example_workflows/mmh3_control.json) and [inpainting](example_workflows/mmh3_inpaint.json). For batch jobs, use the [API templates](example_workflows/automation) with `python automation_runner.py --help`.
