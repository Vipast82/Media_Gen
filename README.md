# Media_Gen

A self-hosted, one-stop media generator: one MCP server and web console that make music, sound, speech, images, video and 3D models on a single 16 GB NVIDIA GPU, and assemble them into finished pieces (music videos, explainers, tutorials, Shorts and Reels, short films, comics, parody songs).

Any MCP client can drive it (it was built for a local LLM router with AnythingLLM and Open WebUI in front), and everything can also be done by hand in the console.

## In short

- **One server, 78 tools**: ask in a chat client or fill in a form, and get a finished file back.
- **Everything runs at home.** The models run on your own card; nothing is sent to a cloud service.
- **Whole pieces, not only clips**: scripts, voices, pictures, music, captions and the edit come out as one video.
- **Results are checked** before you see them: loudness, black or frozen picture, spelling in images, missing parts on 3D models.

| | | |
|---|---|---|
| <img src="docs/demos/images/concert-poster.jpg" width="270" alt="Art deco concert poster titled Blue Note Night"> | <img src="docs/demos/images/potter-hands.jpg" width="270" alt="Hands shaping clay on a potter's wheel"> | <img src="docs/demos/images/bakery-sign.jpg" width="270" alt="Bakery at dusk with a readable painted sign"> |
| **Pictures** with readable text | Photo-real pictures | Signs spelled as asked |
| <img src="docs/demos/3d/fox-knight.webp" width="270" alt="Turning 3D model of a fox knight"> | <img src="docs/demos/3d/crow-detective.webp" width="270" alt="Turning 3D model of a crow detective"> | <img src="docs/demos/3d/bear-king-walk.webp" width="270" alt="Rigged 3D model of a bear king walking"> |
| **3D models** from one picture | Textured, game-ready GLB | Rigged and animated |
| <a href="docs/demos/video/pickup-truck.mp4"><img src="docs/demos/video/pickup-truck.webp" width="270" alt="A red pickup truck passing a cornfield at sunset"></a> | <a href="docs/demos/video/short-film-lost-robot.mp4"><img src="docs/demos/video/short-film-lost-robot.webp" width="270" alt="A lighthouse keeper finds a small robot"></a> | <a href="docs/demos/video/presenter-woodworker.mp4"><img src="docs/demos/video/presenter-woodworker.webp" width="270" alt="A woodworker speaking to the camera"></a> |
| **Video** with sound (click for the clip) | A short film from two lines of story | A talking presenter from a script |

Listen: [indie pop song](docs/demos/audio/indie-pop-song.mp4) · [folk instrumental](docs/demos/audio/folk-instrumental.mp4) · [designed voices](docs/demos/audio/designed-voices.mp4) · [sound effects](docs/demos/audio/sound-effects.mp4)

**[See the full showcase](docs/SHOWCASE.md)**, with the prompt, the model and the time each one took on an RTX 4060 Ti 16 GB.

## What it makes

| | Tools |
|---|---|
| Finished videos | `create_explainer_video`, `create_tutorial_video`, `create_presenter_video`, `create_short_film`, `create_music_video`, `create_clone_music_video`, `create_parody_music_video`, `create_comic` |
| Pictures and graphics | `generate_image`, `edit_image`, `make_graphic` (title cards, thumbnails, infographics, memes with exact text), `relight_image`, `remove_background`, `segment_image` (cut out an object), `split_image_layers`, `upscale_image`, `paint_image` (inpaint / outpaint), `image_to_svg`, `check_text` |
| Video clips and editing | `generate_video`, `generate_dance_video`, `generate_singing_video`, `edit_video` (timeline), `retake_video` (redo part of a clip), `remove_object_from_video`, `remove_video_background`, `add_captions`, `reformat_video`, `stitch_videos`, `add_audio_to_video`, `interpolate_video`, `upscale_video` (SeedVR2 or RelayVSR), `dub_video` (translate and re-voice) |
| Voice | `generate_speech`, `generate_dialogue`, `create_podcast` (two-host episodes from a topic or documents), `register_voice`, `convert_voice`, `list_voices` |
| Music and sound | `generate_music`, `repaint_music` (redo part of a song), `generate_bgm`, `generate_sfx`, `generate_foley` (sound for a silent video), `generate_song_personal` |
| Songs and parody | `separate_stems`, `isolate_voice`, `find_beats`, `analyze_song`, `generate_parody_song`, `make_duet_song` |
| Game assets | `generate_texture` (seamless PBR material: colour, normal, roughness, metalness, height, AO), `generate_icon_set` (icon atlas + Luau module), `generate_sprite_sheet` (poses on one sheet, Roblox flipbooks), `create_character_sheet` (turnaround from one picture) |
| 3D | `generate_3d_model` (one picture in; a detailed Hi3D mesh and a textured, game-ready GLB out), `create_3d_assembly` (a model in moving parts), `build_vehicle`, `repaint_3d_model`, `check_3d_model` (Roblox and 3D-print checks), `preview_3d_model` (turntable video), `convert_3d_model` (FBX, OBJ, STL), `rig_3d_model` (UniRig skeleton and skin weights, Roblox-ready FBX), `animate_3d_model` (Puppeteer: rig and animate from a motion prompt or video) |
| 3D printing | `create_3d_print` (signs, tags, stands, logos and figures in up to 4 filament colours, with exact lettering and sizes, from words, a picture or a drawing; one filament can be a dissolvable support; also QR codes, photo reliefs and lithophanes, screw threads, gears, Gridfinity bins, and things larger than the printer in pieces with pins), `edit_3d_print` (change a print or any 3D file), `check_3d_print` (will it print, how long, how much filament). Made for the Snapmaker U1; returns a .3mf project ([how it works](docs/3d-printing.md)) |
| Read and find | `transcribe_media` (word-timed transcript of any audio or video), `review_playthrough` (a playthrough recording with spoken commentary -> bug report, frames, clips, tasks), `media_info` (scene cuts, key frames, on-screen text, loudness), `search_library` and `list_assets` (find earlier results to reuse), `media_status` (what is installed, how busy the server is) |
| Jobs | `media_check_job`, `media_list_jobs`, `media_cancel_job` |

Every generation tool queues a job and returns a job id at once; the result is fetched later. One GPU job runs at a time, and editing, captions and graphics run on the CPU beside it.

Around the tools:

- **Libraries** keep files, voices and characters apart. A *commercial* library (game) uses every model too unless `COMMERCIAL_LIMITS=on`; a *personal* or *household* library can use everything (household is a separate shelf for the family); a *private* library is console-only.
- **Private libraries** stay inside the console: MCP clients never see them, the console leaves them out of its lists unless selected, and an optional PIN locks them. They add two tools that run models you install yourself: any SDXL-class checkpoint, Chroma or Anima for pictures (with LoRAs and image-to-image), and an LTX-2.5 fine-tune for video with sound. Presets save a model with its settings under a name, and two pipelines (`create_private_image`, `create_private_video`) turn an idea into a finished result: prompt written in the model's style, several candidates graded, the best refined, and for video an opening picture first and a retake when a clip comes out black, frozen or silent. The tools are console-only unless you switch chat access on, which opens the private libraries to MCP clients.
- **Projects and brand kits** group a series and put its colours, fonts, caption style, logo, intro and outro on everything made in it.
- **Saved characters** keep the same face and voice across comics, films and presenter videos.
- **Quality checks** run on every result: a key-frame contact sheet, loudness, peaks, black or frozen picture, silence, an OCR read-back of text in pictures, and a check that the narration says the script. AI images that should contain text are re-rendered when the text reads back wrong.
- **Console**: forms for every tool, the live queue, job history, files, uploads, voices, characters, projects, brand kits, a ComfyUI model manager (downloads from Hugging Face and Civitai with saved tokens), stats, health and logs.

The design rule for readable text: AI makes the pictures, a layout engine (headless Chromium over HTML templates) writes the words.

## How it fits together

```
MCP clients / console
        |
   media-mcp  (this repo: MCP server, console, editing, captions, graphics, checks; CPU only)
        |
        +-- ComfyUI     models for audio, images, video, voices
        +-- levo        LeVo 2 songs (LeVo2.cpp)
        +-- singer      SoulX-Singer for parody / cover vocals
        +-- rig         UniRig + Blender: skeletons for 3D models, FBX export (optional)
        +-- puppet      Puppeteer: rigging and video-guided 3D animation (optional)
        +-- slicer      Snapmaker Orca without a screen: settings and a test slice for 3D prints (optional, no GPU)
        +-- an OpenAI-compatible LLM (optional): writes scripts, shot plans and video prompts
```

| Folder | What it is |
|---|---|
| `mcp/build/` | The MCP server and console (`server.py`, `webui.py`, `studio.py`, `producer.py`, `kit.py`, `story.py`, `finish.py`, `private.py`, `models.py`, `mcp_compat.py`, `ui/`, fonts) and its Dockerfile |
| `mcp/workflows/` | ComfyUI graphs in API format, one per model |
| `comfyui/` | A thin ComfyUI image: the code, venv, models and node packs live on a data volume |
| `levo/`, `singer/`, `rig/`, `puppet/`, `slicer/` | The helper services (songs, parody vocals, 3D rigging and FBX, 3D animation, slicing 3D prints) |
| `install.sh`, `install.bat`, `compose.yaml`, `.env.example` | A new install on Linux or Windows ([docs/INSTALL.md](docs/INSTALL.md)) |
| `compose/media-gen.example.yaml` | An example compose file for a TrueNAS SCALE custom app |
| `docs/` | Install guide, showcase and its demo files, tool reference, roadmap, and the prompt used to add chat-attachment support to a router |

## Models

No model weights are in this repo. ComfyUI downloads or you fetch them (the console's Models page can do it): ACE-Step 1.5 XL, Stable Audio 3.0, FLUX 3 Klein, Krea 2, BiRefNet, SeedVR2, LTX-2.3 and LTX-2.5, VoxCPM2, Breeze TTS 2, Chatterbox VC, LeVo 2, SoulX-Singer, TRELLIS.2, Hi3D, UniRig, Puppeteer, Qwen-Image-Edit 2511, RelayVSR.

Each model has its own licence, and several are non-commercial (Breeze TTS 2, LeVo 2, SoulX-Singer). With `COMMERCIAL_LIMITS=on` the server refuses those in commercial libraries (off by default: the game library holds proof-of-concept assets). Check the licences yourself before publishing or selling anything.

## Setup

**New install, Linux or Windows: [docs/INSTALL.md](docs/INSTALL.md).** In short, with an NVIDIA card with 16 GB and Docker in place:

| Windows (Docker Desktop) | Linux |
|---|---|
| Download the ZIP of this repository, unpack it, double-click `install.bat` | `git clone https://github.com/Vipast82/Media_Gen.git && cd Media_Gen && bash install.sh` |

It checks the computer, builds and starts everything, and opens the console at `http://localhost:8190`. The first start downloads
ComfyUI, PyTorch and the node packs (30 to 90 minutes); then you pick the models. Run the same command again to update.

Requirements: Docker with NVIDIA support, one NVIDIA GPU with 16 GB of VRAM (RTX 20 or newer, driver 580 or newer), about 64 GB of RAM (the largest video models keep roughly 16 GB in system RAM while they render), and a few hundred GB of disk for models.

### TrueNAS SCALE, or your own compose file

1. Build the images:

   ```
   docker build -t foundry/comfyui:local comfyui
   docker build -t foundry/media-mcp:local mcp/build
   docker build -t foundry/levo:local levo
   docker build -t foundry/singer:local singer
   docker build -t foundry/rig:local rig        # optional: rig_3d_model and FBX
   docker build -t foundry/puppet:local puppet  # optional: animate_3d_model (needs rig too)
   ```

2. Copy `compose/media-gen.example.yaml`, replace `SERVER_IP`, the `/mnt/POOL/...` paths and the LLM settings, and start it. The compose file mounts `mcp/workflows` read-only at `/workflows` and a state folder at `/state`.
3. Install the node packs (voices, 3D): `bash deploy.sh addons`, with `MG_COMPOSE` and `MG_PROJECT` set as below.
4. Open `http://SERVER_IP:8190/`. The Health page shows what is reachable; Models fetches model files; Connect has copy-ready setup for MCP clients and a live self-test.
5. Point your MCP client at `http://SERVER_IP:8190/mcp` (streamable HTTP; `/sse` for older clients).

To update: unpack the release (or pull) and run `bash deploy.sh` from its folder. With no arguments it rebuilds and restarts `media-mcp` only, which is all most releases need. Name the other parts when the changelog says they changed: `bash deploy.sh mcp rig`, `bash deploy.sh mcp comfyui`, `bash deploy.sh addons` (installs the ComfyUI add-on node packs), or `bash deploy.sh all`. Before it restarts anything it saves the settings, voices and job list to `backups/` (keys are left out), and with jobs running it asks: `--wait` waits for them, `--now` restarts at once. `bash deploy.sh back` starts the image that ran before. Set `MG_COMPOSE` and `MG_PROJECT` if your compose file or project name differ from the TrueNAS app's.

### Main settings (environment variables of `media-mcp`)

Nearly all of these can be changed on the console's **Settings** page while the server runs. A value saved there wins over the
variable and is kept in `state/settings.json`; "Undo" goes back to the variable. Ports, folders and the few others listed
under "Needs a restart" on that page stay in the compose file.

| Variable | Default | Meaning |
|---|---|---|
| `PUBLIC_BASE_URL` | `http://localhost:8190` | The address clients use; download links are built from it |
| `COMFY_URL` | `http://comfyui:8188` | ComfyUI |
| `LEVO_URL`, `SINGER_URL`, `RIG_URL` | empty | The helper services (their tools are off when empty); `SINGER_DIR` and `RIG_DIR` are the folders shared with them |
| `PROMPT_LLM_URL`, `PROMPT_LLM_MODEL`, `PROMPT_LLM_KEY` | empty | OpenAI-compatible LLM for scripts, plans and prompt rewriting. With Foundry-Router: `http://ROUTER_IP:11435/v1`, a persona's name as the model, and a client key made there; the model behind the persona is then chosen in Foundry-Router |
| `PROMPT_LLM_VISION_MODEL` | empty | Another model for looking at pictures. Empty: the same one |
| `GUI_PASSWORD` | empty | Console password. Empty means anyone who can reach the port can use the console |
| `CHAT_TOOLS_PRINT`, `CHAT_TOOLS_SONGS` ... | `1` | `0` hides that group of tools from chat programs (the console keeps them). Settings, Tools for chat, lists them all |
| `JOB_KEEP_DAYS` | `0` | Finished jobs leave the job list after this many days; files, projects and private libraries stay. 0 keeps them all |
| `MCP_TOKEN` | empty | Bearer token for `/mcp`. With a token and no `GUI_PASSWORD`, the console asks for the token as its password, and scripts send it to `/api/*` as `Authorization: Bearer` (otherwise the console API would run the same tools without it). `CONSOLE_OPEN=1` leaves the console open anyway |
| `UI_HOSTS` | empty | Extra host names the console answers on (for a reverse proxy) |
| `TRUSTED_PROXY` | empty | Address(es) or network(s) of your reverse proxy, comma-separated. When set, the wrong-password limits take the client's address from `X-Real-IP` only when the request comes from there |
| `LOGIN_MAX_HOUR` | 60 | Wrong console passwords accepted per hour from all clients together (0 = no limit) |
| `SERVICE_BUSY_WAIT_SECONDS` | 3600 | How long a job waits while the singer or LeVo service is busy with another job before it fails (0 = for ever) |
| `VIDEO_ENGINE` | `auto` | `auto`, `ltx2.5` or `ltx2.3` for shots without lip-sync |
| `QUALITY_CHECKS`, `QUALITY_VOICE_CHECK` | `on` | Turn the checks off |
| `IMAGE_TEXT_RETRIES` | `2` | Extra takes when text in an AI image reads back wrong |
| `COMFY_MODELS_DIR` | `/comfy-models` | ComfyUI's models folder, mounted for the Models page |
| `COMFY_UI_URL`, `COMFY_HOST_DIR` | empty | A link to ComfyUI and its host folder, for the console's hints |
| `MAX_QUEUE`, `JOB_TIMEOUT_SECONDS`, `MAX_UPLOAD_MB` | 20, 1800, 500 | Limits |
| `VIDEO_MAX_SECONDS` | 10 | Longest clip rendered in one go (5-20). Raise it only if your card copes at the resolution you use |
| `VIDEO_LONG_MAX_SECONDS`, `VIDEO_SEGMENT_SECONDS` | 60, 8 | Longest video made by chaining clips, and the longest clip in a chain |
| `PIPELINE_IMAGE_MEGAPIXELS` | 2.0 | Size of the pictures the explainer and comic pipelines generate for a 1080p frame (1.0 = faster) |
| `PIPELINE_SPEECH_QUALITY` | `high` | Speech setting inside finished videos (`standard` = faster) |

## Security

This is built for a trusted home or lab network.

- `/mcp`, `/upload` and `/files` have no authentication. Do not expose the port to the internet.
- Set `GUI_PASSWORD` if other people share the network: the console can delete files and models and holds your Hugging Face token.
- The console never needs the Docker socket. Mounting it (for the log viewer and restart buttons) gives the container root-equivalent access to the host; leave it out unless you want that.
- Settings saved on the console live in `state/settings.json` (mode 600), the language model's key and the console password among them. A saved key is sent only to the address it was saved with.
- Saved tokens live in `state/secrets/` (mode 600) and are never shown again or logged.
- ComfyUI itself has no login. Keep it on the LAN, and see "Ports the compose file publishes" below.
- `MCP_TOKEN` guards `/mcp` only. Links to files in the ordinary (non-private) libraries are open by design: whoever has a link can fetch the file, with or without the token or the console password, so that chat clients can show results.
- When `ALLOWED_HOSTS` is a list, `/files` and `/upload` answer only on those names, the console's names (`UI_HOSTS`, the `PUBLIC_BASE_URL` host) and plain IP addresses, like the console API does.
- A private library keeps a picture or clip only after the age check by the prompt LLM's vision model has passed it: every picture and clip of every job (alternates, steps of a pipeline and long videos included). A file that fails, or that cannot be checked because no vision model is set up or the check fails, is deleted and the job says so.
- A private library's PIN is an access lock in this server, not encryption. Its files are ordinary files in the output folder, and without a PIN (and without `GUI_PASSWORD`) anyone who can reach the port and knows a file's address can fetch it.

### Ports the compose file publishes

`compose.yaml` (install.sh, install.bat) opens the console and ComfyUI on this computer only, and the LeVo service not at all; `--lan` opens the console to the network with a password and a token. The rest of this section is about the example compose file for TrueNAS, which publishes three ports on every address of the host:

| Port | Service | Who can use it |
|---|---|---|
| 8190 | media-mcp (console, `/mcp`, `/files`, `/upload`) | Guarded by `GUI_PASSWORD`, `MCP_TOKEN` and the private PIN as described above |
| 8188 | ComfyUI | Anyone who can reach it. No login; none of media-mcp's passwords apply |
| 8196 | LeVo song service | Anyone who can reach it. No login |

Through port 8188 a device on the network can queue its own workflows on the graphics card, stop or unload a running job (`/interrupt`, `/free`), install node packs when the manager is enabled, and, while a job runs, read its prompt (`/queue`) and its input and output pictures (`/view`). That includes jobs of a private library: media-mcp clears them from ComfyUI only after each step. Through port 8196 it can start, cancel and download songs.

media-mcp does not use these host ports. It reaches both services inside the compose network (`COMFY_URL: http://comfyui:8188`, `LEVO_URL: http://levo:8191`). To restrict them, change the mapping in your compose file:

- `'127.0.0.1:8188:8188'` if a reverse proxy on the same host serves ComfyUI's page (put the proxy's login in front of it);
- `'<address>:8188:8188'` to publish it only on one address of the host, for example the one your proxy connects to;
- or remove the `ports:` entry if you never open ComfyUI's own page. `COMFY_UI_URL` is only the link the console shows.

The same goes for `'8196:8191'`.

## Using it responsibly

Voice cloning, face-driven video, parody and the private tools are powerful. Only use the voices, faces and bodies of people who have agreed (the private tools ask for that confirmation with every reference picture), never depict minors in sexual content, label AI-made media when you publish it, and follow each model's licence (LTX, for one, forbids impersonating people without consent).

## Status

Version 5.68.3. Developed and run on TrueNAS SCALE with an RTX 4060 Ti 16 GB. See `CHANGELOG.md` for what each version added and `docs/roadmap.md` for what is still open.

No licence has been chosen for this repository yet. The bundled fonts are under the SIL Open Font License (`mcp/build/fonts/OFL.txt`); the bundled 3D viewer, model-viewer 4.0.0 (`mcp/build/vendor/`), is Apache-2.0.
