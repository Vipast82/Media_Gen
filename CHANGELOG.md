# Changelog

## 5.14.1 (2026-11-11)
- "Suggest from installed models" on the Private page: proposes a preset for each installed model file that has none, with the usual settings for the families it recognises by file name (NoobAI, Illustrious, Pony, common SDXL photo checkpoints, Anima, Chroma, LTX fine-tunes). Unrecognised files get engine defaults and a note.

## 5.14.0 (2026-11-11)
- Presets for the private tools: a named model with its settings (engine, file, LoRAs, steps, CFG, sampler, scheduler, quality tags, negative prompt) and a line saying what it is good at. Picking one in the form fills everything in; "Save these settings as a preset" makes one from the form; one preset per kind can be the default.
- Chat access for private libraries, off by default (Private page). While on, MCP clients see the private libraries and their jobs and get `private_image` and `private_video` with a short listing: the chat model picks a preset by its description. File links then work like any other library's.
- Anima engine for `private_image` (Anima from diffusion_models with its Qwen text encoder and the Qwen-Image VAE; the graph is the model's official one).
- The chat instructions on the Connect page no longer name private libraries unless chat access is on.

## 5.13.1 (2026-11-11)
- Console layout pass for small windows. The menu scrolls on its own (it was cut off in any window under about 1035 px tall), its Library and System groups fold and remember it, and it tightens up in short windows. Under 760 px wide the menu is a drawer behind a Menu button.
- Jump to (Ctrl K or /): any page, any tool, or a job id.
- Pages lay themselves out from the room they have: Voices and Uploads are reflowing lists instead of wide tables, long transcripts fold to two lines, the Jobs table drops columns and keeps the tool under the name, grids never force sideways scrolling, and the Create form keeps its Queue job button in view.

## 5.13.0 (2026-11-11)
- Private libraries: a third library type that stays inside the console. It is never listed or reachable over MCP, its jobs and files are left out of the console's lists unless it is the selected library, log lines carry no job or file names from it, and its jobs are removed from ComfyUI's history when they finish. An optional PIN locks all private libraries (lists, files, previews).
- Two console-only tools for models you install yourself: `private_image` (any SDXL-class checkpoint, or Chroma, with LoRAs and image-to-image) and `private_video` (an LTX-2.5 fine-tune picked by file name, on the built-in LTX-2.5 graph, text-to-video and image-to-video with sound). Prompts are passed through unchanged.
- Reference pictures for the private tools are saved per library with a confirmation that the picture shows the user or an adult who agreed; the tools accept those and results made in a private library.
- Projects can't be placed in a private library (project names are offered to chat clients).

## 5.12.0 (2026-11-11)
- AI images that should contain text (words in quotes in the prompt) are read back with OCR and re-rendered with a new seed when the text is wrong (`IMAGE_TEXT_RETRIES`); the best take is kept.
- New quality check: the narration of explainer, tutorial and presenter videos is transcribed and compared with the script.
- Console: a job that finishes or fails shows a clickable notice on any page, the tab title counts running jobs, Health has a Memory card (RAM and ZFS cache), brand kit files are hidden from Uploads, check flags on the dashboard.
- Fixes: the vertical copy of a two-format explainer now gets the brand kit too; deleting a job removes its parts folders and step records, also for failed jobs; retrying a job keeps its project; deleting a library removes its projects and characters; a paused queue no longer holds back the last step of a job already running; raw clips are no longer flagged for loudness; finishing can never fail a job; linked model folders work on the Models page; the peak limit after branding is lower.

## 5.11.0 (2026-11-10)
- Projects and brand kits (colours, fonts, caption style, logo, intro, outro) with a `project` field on the main tools.
- Quality checks on every result: contact sheet, loudness, peaks, black and frozen picture, silence, OCR read-back.
- `POST /upload` accepts JSON with base64 files, for chat front ends that receive attachments.
- Fix: presenter videos with a script under 5 seconds.

## 5.10.0 (2026-11-10)
- LTX-2.5 as the default engine for text-to-video and image-to-video (`generate_video(engine=...)`, `VIDEO_ENGINE`); lip-sync stays on LTX-2.3. The two model families are never held in memory together.

## 5.9.0 (2026-11-10)
- Console Models page: installed model files, downloads from Hugging Face, Civitai or any https link (resumable, checksummed), models needed by a ComfyUI template, saved access tokens.

## 5.8.0 (2026-11-10)
- Libraries can be created and deleted, each commercial or personal. Saved characters. `create_presenter_video`, `create_short_film`. Console ease-of-use pass.

## 5.7.0 (2026-11-09)
- `create_parody_music_video`, `convert_voice` (Chatterbox VC), `create_comic`.

## 5.6.0 and 5.6.1 (2026-11-09)
- `create_explainer_video`, `create_tutorial_video`, parallel graphics rendering. 5.6.1 fixes the final render on ffmpeg 5.1.

## 5.5.0 (2026-11-08)
- The studio: `edit_video`, `add_captions`, `make_graphic` (stills and animations), `reformat_video`, `check_text`.

## 5.1 to 5.4 (2026-11-07 and 08)
- Parody and cover songs: `separate_stems`, `analyze_song`, `generate_parody_song` with a word check, smoother vocals and auto-tune. Client compatibility pass (flat schemas, forgiving arguments, Connect page).

## 5.0 (2026-11-06)
- Web console: create forms for every tool, queue, jobs, files, uploads, voices, stats, health, logs.

## 4.x (2026-10-27)
- Voices (VoxCPM2, Breeze TTS 2), voice registration and dialogue scenes. LeVo 2 songs.

## 3.x (2026-10-26 and 27)
- Images (FLUX 3 Klein, Krea 2), background removal, upscaling, video with sound (LTX-2.3), music videos, prompt rewriting with a local LLM.

## 2.x
- Audio only: ACE-Step music, Stable Audio beds and sound effects.
