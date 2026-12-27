# Media_Gen: state at the move to Claude Code (2026-12-23)

Written at the end of a long chat session that took the project from 5.62 to 5.65.2. CHANGELOG.md has every
release with what ran on the server; this file is the short version plus what is open. Update it when a release
closes an item, or delete it once it is stale.

## Where things stand

- Repo head: version **5.65.2** on `main`. The server was still running **5.65.1** when this was written:
  5.65.2 is packaged and waiting for a deploy (`bash deploy.sh mcp`).
- 78 tools. Tests: 83 of 85 files pass; the two that fail need PyTorch or picture fixtures that the old workspace
  did not have (`check_5626.py`, `check_qa3d_strict.py`). Run them once on a machine that has both.
- ComfyUI 0.49.0. The singer image was rebuilt for 5.65.0 (Beat This! and Inworld Voice Isolator added).

## What the last releases added, and how each did on the server

| Feature | Version | On the server |
|---|---|---|
| `relight_image` | 5.64.0 | Works. The candle preset drew a candle into the picture; fixed in 5.65.0, not re-run. |
| `generate_video(multi_shot=[...])` | 5.64.0 | Works: three shots, real cuts, same character. |
| `generate_texture(maps="learned")` (Comfy Tatami) | 5.64.0 | Works. Flatter, physically truer maps than the derived ones; little fine grain in the normal map. |
| `remove_video_background` | 5.65.0 | Works (BiRefNet per frame): 168 frames in 66 s, hair kept. |
| `split_image_layers` (Qwen-Image-Layered) | 5.65.0 | Works with limits: lettering and frames separate cleanly, objects mostly do not; asks for more layers than it finds give plain or empty layers. |
| `find_beats` (Beat This!) | 5.65.0, fixed 5.65.1 | Works: 9 s for a 45 s song. |
| `isolate_voice` (Inworld Voice Isolator) | 5.65.0 | Works: on speech mixed with noise at equal level the voice track matched the clean speech (correlation 0.985, SI-SDR 15 dB). |
| `generate_dance_video` default = copy an LTX reference dance | 5.65.1 | Works: the person really dances. Wan Dancer never did (five runs) and is by request only. |
| `copier="scail2"`, the default copier since 5.65.2 | 5.65.0 | Works across chunk joins; about a third quicker than Wan Animate 2. |
| Reference dance at 480p standard | 5.65.2 | **Not run.** Check time and whether the dance is still good. |
| `create_clone_music_video(beat_cuts=true)` | 5.65.1 | **Not run** (an hour or more per minute of song). |
| Learned time estimates, RAM-pressure cache fix (`keep_small.py`) | 5.63.5, 5.63.6 | Work. |

## Things learned the hard way

- **Wan Dancer does not dance on this card.** Quick and careful plans, every energy, music drive up to 1.6: a sway
  at most, and the careful plan takes an hour for 5 s. Do not spend more time on it.
- **How much of a large model sits in VRAM does not set the speed.** Unloading the text encoder before sampling was
  built (5.65.1), measured, and switched off (5.65.2): no gain. ComfyUI reserves about 8 GB for sampling itself.
- **LTX at the best level runs its refine passes wholly off the card for long clips** (10 s at 720p: "0.00 MB
  usable", about 140 s a step). Open; see below.
- **Best-level video slowed down when free RAM fell under ComfyUI's cache limit**: its cache dropped every result of
  the running prompt and nodes ran twice. `keep_small.py` keeps the small results. More free RAM helps too.
- **The details file of a result is `<name>.json`.** A tool whose result is a JSON file must write both into one.
- **A runner must mark its own job started**, or it reads "queued" while it runs and never feeds the estimates.
- **A plan-fitting rule tuned on one run breaks on the next** (3D assemblies, dubbing). Check a rule against
  several real runs before shipping it.
- **A test clip must contain what the tool is tested on.** The first voice-isolation test had one spoken line and
  looked like a failure; a mix with known clean speech settled it.

## Settings without a restart (5.67.0)

`mcp/build/livesettings.py` holds the list of settings and changes them while the server runs. Not yet tried on the server:
pointing it at Foundry-Router there, and a job that uses it for writing and for looking at pictures.

## Open items, most useful first

1. Deploy 5.65.2 and run one default music-only dance (time, and quality with the 480p reference).
2. LTX best level: why the refine passes get no VRAM for 10 s clips, and whether a lower refine resolution or
   shorter chunks avoids it.
3. 3D assemblies: the cart passed once after three failed fitting rules; run it several more times. The handle
   comes out off-centre from the shape model. Helper processes keep about 3 GB of RAM after an assembly.
4. Tatami: blend its large-scale maps with fine grain from the picture; time a second run (the first included the
   30 GB first load).
5. Beat cuts: run a clone music video; then consider the same grid for `create_music_video` and `stitch_videos`.
6. Not built from the gap research (each needs its own environment or container): speaker diarisation
   (Nemotron 3 Diarization), AudioSR, Seed-VC. Also SAM 3.1 + MatAnyone 2 matting (custom node pack).
7. Console: the forge skin is on every page, but only the dashboard was redesigned. `relight`, the four 5.65 tools
   and the dance options have plain generated forms.
8. `docs/tool-reference.md` has a "New in v5.64 and v5.65" section; the older sections were not re-read against
   the code.

## How live testing was done

- Queue test jobs through the console API (`POST /api/tools/<name>` with `{"args": {...}}`), named with a prefix
  per round (for example `g565_...`) so they can be found and cancelled without touching anyone else's jobs.
- Read results, not statuses: frame tiles and motion measures for video, levels and transcripts for audio, alpha
  statistics for cut-outs, and the ComfyUI log (`/internal/logs/raw`) for how models were loaded and timed.
- Compare against the previous version's numbers for the same job before calling something faster.
- The motion measure used for dances: mean absolute change between frames at 10 fps, 120x208 grey. Wan Dancer
  scored 0.7-1.6, copied dances 6.6-8.7.
