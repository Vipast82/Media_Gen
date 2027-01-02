# Media_Gen: where things stand

CHANGELOG.md has every release with what ran on the server; this file is the short version plus what is open. Last brought up to date for
**5.75.0** (2027-01-02). Update it when a release closes an item.

## State

- `main` holds 5.68.3. Everything since is in pull requests, each on top of the one before: 3D printing (5.69.0 to 5.72.4), Picture to SVG (5.73.0),
  then 5.74.0 and 5.75.0. Merge them in that order.
- The server runs 5.74.0. 5.75.0 is packaged and has not run there.
- 84 tools. Two test files need what is not in the repository (`check_5626.py` PyTorch, `check_qa3d_strict.py` pictures); all others pass.

## What came after 5.65

| What | Version | On the server |
|---|---|---|
| Fixes to 3D models: limbs, tails, ears, lettering, sheets with several views | 5.66.0 to 5.68.3 | Works; some figures still come out with small faults |
| Settings without a restart, Foundry-Router as the language model | 5.67.0 | Settings work. A job that writes and looks at pictures through the router has not been reported |
| Install scripts for Linux and Windows | 5.68.0 | A whole Windows install has not been run |
| 3D printing for the Snapmaker U1, mixed colours, time and grams by number of colours | 5.69.0 to 5.72.4 | Works up to the sliced file. No print on the real printer has been reported |
| Picture to SVG on vtracer 1.1 | 5.73.0 | Deployed; no picture converted there yet |
| Privacy and reliability fixes, tool groups for chat, fixed package versions, safer deploys | 5.74.0 | Deployed; the server answers and builds 3D models and pictures |
| 3D: a shape too large for the card is made at 512 voxels at once; objects are not checked for a head, eyes or legs | 5.75.0 | **Not run** |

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

## Python packages

`mcp/build/requirements.in` is what the server image asks for, `requirements.lock` the exact versions it installs. To renew them, with Python 3.12:

```
python3.12 -m venv /tmp/new && /tmp/new/bin/pip install -r mcp/build/requirements.in
/tmp/new/bin/pip freeze | grep -vi '^opencv-python==' | sort -f > /tmp/new.lock
```

Put the result under the comment lines of `requirements.lock`, run the tests in that environment, build the image, and say in the CHANGELOG what moved.
`opencv-python` stays out: its 5.x hides `opencv-python-headless` 4.x, which has the face finder that `reformat_video` uses.

## Open items, most useful first

1. Deploy 5.75.0, then build one of the props that ran out of memory (`env5_chest_mg5730`, `80f5166fcf07`) and one sign or tree, and look at both.
2. A real print on the U1, with a photo of the result.
3. LTX best level: why the refine passes get no VRAM for 10 s clips, and whether a lower refine resolution or shorter chunks avoids it.
4. 3D assemblies: run the cart several more times. Helper processes keep about 3 GB of RAM after an assembly.
5. Not reported as run: a default music-only dance (480p reference) and `create_clone_music_video(beat_cuts=true)`.
6. Tatami: blend its large-scale maps with fine grain from the picture; time a second run.
7. Not built (each needs its own environment or container): speaker diarisation (Nemotron 3 Diarization), AudioSR, Seed-VC, SAM 3.1 with MatAnyone 2.
8. The repository has no licence file; that is the owner's choice.

## How live testing was done

- Queue test jobs through the console API (`POST /api/tools/<name>` with `{"args": {...}}`), named with a prefix
  per round (for example `g565_...`) so they can be found and cancelled without touching anyone else's jobs.
- Read results, not statuses: frame tiles and motion measures for video, levels and transcripts for audio, alpha
  statistics for cut-outs, and the ComfyUI log (`/internal/logs/raw`) for how models were loaded and timed.
- Compare against the previous version's numbers for the same job before calling something faster.
- The motion measure used for dances: mean absolute change between frames at 10 fps, 120x208 grey. Wan Dancer
  scored 0.7-1.6, copied dances 6.6-8.7.
