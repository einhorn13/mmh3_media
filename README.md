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
3. Leave **H3 Engine** on **Auto** and click **Run**. **H3 Generate** makes the clip. The save node writes the video and the `.mmh3` file in the ComfyUI output folder using the prefix `MMH3/QuickStart`.

To choose the duration or resolution, insert **H3 Video Settings** between **MMH3 Create** and **H3 Generate**. To use your own soundtrack, drop the audio file into **MMH3 Create** and choose **Keep source** under **Source audio** in **H3 Generate**.

## Work with a saved clip

| To do this | Start here |
| --- | --- |
| Transfer a performance to another character | Open [Single-shot motion transfer](example_workflows/mmh3_motion_transfer.json). Load a source video and a character image. Describe both panels and the movement in **H3 Motion Transfer**. Set **width** and **height** for the output and **guide_width** for the source panel. A narrower guide uses less canvas space and retains the source proportions. The workflow saves only the generated right panel with the source soundtrack and frame rate. |
| Continue a shot with the same subject | Open [Continue with references](example_workflows/mmh3_continue_references.json). Select the saved `.mmh3` in **Source**, choose an identity image and describe the next shot. Set **Review** to **Accept** when you want to continue from that take. |
| Change the picture or sound | Connect **MMH3 Load** to **H3 Edit**, connect **H3 Engine**, then send the result to **MMH3 Save Result**. Choose whether to regenerate the picture or the sound. |
| Repair a few frames | In **Project Manager**, pin two takes and open the frame comparison. Choose **Repair this interval**, select the take and mark the first and last frames. Generate the repair, then review the new draft. |
| Upscale a clip | Open [Latent upscale](example_workflows/mmh3_f07_latent_upscale.json) and select a saved clip. The native upscaler needs H3 latent upscale weights in `models/latent_upscale_models/`. |
| Join clips | Open [Stitch](example_workflows/mmh3_f05_stitch.json) to join clips with a cut or crossfade. |

The [example workflows](example_workflows) also include pose guidance, inpainting and long videos. For batch jobs, use the [API templates](example_workflows/automation) with `python automation_runner.py --help`.
