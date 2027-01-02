# Media-Gen MCP — Connection & Tool Reference

## Overview

> **Note (5.74.0):** the server has 84 tools, 80 of them outside the private libraries. The first tables below are an overview of the original ones; newer tools have their own sections further down. The full, always-current descriptions are the ones the MCP server lists to the client (`tools/list`).
>
> **Fewer tools for a chat.** All descriptions together take about 56,000 tokens of a model's memory. Settings, Tools for chat, switches off whole groups (3D printing, songs, game assets and so on). A group that is off is not listed to chat programs; its tools stay in the console and still answer when called by name. Chat programs see the change when they connect again. The tools for jobs, status and finding files are always listed.

Media-Gen is a self-hosted MCP server that makes music, sound, speech, images, video and 3D models on one 16 GB NVIDIA GPU, and assembles finished videos (explainers, tutorials, Shorts). The three song tools added in v5.1 (separate\_stems, analyze\_song, generate\_parody\_song) are described under Tool reference, Songs. Every generation tool queues a job and returns a `job_id` at once; results are fetched later with `media_check_job`.

The server is the `media-mcp` container. It drives three back ends: ComfyUI (`media-comfyui`, port 8188) for most models, LeVo 2 (`media-levo`) for personal songs, and the language model set under Settings for scripts, plans and prompt rewriting. GPU jobs share one queue and run one at a time; quick CPU jobs run beside them.

### Quality levels (5.52)

Every new job runs at a quality level: **best** (the default), **standard** or **fast**. Set it on the console's
Dashboard (Fast / Standard / Best) or with `POST /api/prefs {"quality": "best"}`; a tool call can pass its own
`quality_level`, which wins.

- **best**: tools in the quality system make several candidates and keep the one the judge rates best; the others are
  kept as `alt1`, `alt2`, ... with every candidate's scores in the job's `quality` record and a one-line note.
  5.52: `generate_image` (4 candidates), `edit_image` (3, judged against the pictures being edited) and
  `create_character_sheet` (2 per view, judged against the original picture and the finished front view).
  5.53: `generate_speech` and `generate_dialogue` (3 takes a line; the words check first, then voice match to the
  voice clip and production quality, line by line), `generate_sfx` (4), `generate_bgm` and `generate_music` (2;
  MiniMax and YuE2 songs stay at one take). Audio is judged by the singer service on the CPU: WavLM voice match,
  Meta Audiobox Aesthetics (production quality, enjoyment) and LAION CLAP (text match for sounds).
  5.54: `generate_video` clips up to 10 s (2 takes, judged as strips of six frames in time order; a frozen take
  loses; the runner-up is `alt1_mp4`).
  5.58: `generate_video` image to video (one clip up to 10 s on stock LTX-2.5) runs the **LTX-2.5 DFR** graph instead
  when its files are installed: a half-size first pass, a x2 spatial pass guided by Lightricks' pixel-upscaler
  IC-LoRA, and a x2 temporal pass, so the clip comes out at 48 fps (50 at 25). One take, about 12-15 minutes per 5 s
  at 720p on the 4060 Ti. A picture of another shape is first widened to the frame by FLUX 3 Klein (below), so DFR
  crops nothing. `generate_video` now takes `quality_level` too.
  5.59: best text to video runs DFR too. At the best level the kept LTX-2.5 clip is checked once more with its frames
  time-stamped; when the judge names an obvious fault (a face or hand melting, an object morphing), that stretch is
  rendered again with JoyLTX Retake (picture only; the sound stays) and kept if the judge prefers it side by side
  (`VIDEO_REPAIR=off` turns this off). The widening of a start picture asks for background only, is checked by the
  vision judge for people, body parts or copies of the subject in the new strips, and is painted again (3 tries,
  `EXTEND_TRIES`) before the picture is only cropped. Film and music-video shots are colour-matched to their own
  keyframes. Best-level pictures get a face and hand touch-up (YuNet faces, judge-boxed hands, FLUX 3 Klein at twice
  the size, kept only if the judge prefers it; `IMAGE_DETAIL=off`), and pictures asked at 1.5 MP or more also get a
  SeedVR2 x2 copy (`hires`).
- **Measuring it (5.60).** Console > Compare shows two results for the same request without labels; pick the better
  one with the buttons or the keys 1, 2, 3. "Start a bench run" makes the fixed test set (6 pictures, 3 voices,
  4 sounds, 2 songs, 1 background piece; 2 videos when asked) at standard and at best with the same seeds, into the
  personal library. Two kinds of pairs come out: standard against best (does best win?) and the best job's winner
  against its runner-up (does the judge agree with you?). After 12 judge picks on pictures or on videos, the judge's
  weights for match, cleanness and look are fitted to your picks. API: `/api/bench/cases`, `POST /api/bench/run`,
  `/api/bench/runs`, `/api/compare/next`, `POST /api/compare/vote`, `/api/compare/stats`. `generate_speech`,
  `generate_dialogue`, `generate_sfx`, `generate_music` and `generate_bgm` now take `quality_level` too.
- **5.61:** `repaint_music(song, start_seconds, end_seconds, caption, lyrics, strength)` renders one stretch of a song
  again (a partial-strength re-render spliced in with crossfades; refused when it drifts off the beat). Music best-of
  adds SongEval and, for songs with words, a check of how clearly they are sung. Private library: references are
  checked for public figures and apparent age when saved, and every finished picture and clip is age-checked again;
  unsure, or no check possible, blocks.
- **5.61.2: model-free checks and fairer comparisons.** Best-level video clips are scanned for sudden frame jumps
  (flash frames, pops, cuts); jumps are noted and shown to the repair judge. Music and BGM takes are checked for
  clipping and dropouts, and a defective take loses the best-of. Every pairwise judgement (touch-up before/after,
  video repair before/after, close calls between candidates) is asked with the sides swapped too, and acts only when
  both answers agree. Bench runs larger than the 20-job queue wait and are fed in as the queue has room. The repaint
  keeps the song's own level. MiniMax, YuE2 and ACE Flash songs honour `quality_level`.
- **standard** and **fast**: one take (in 5.52 both behave the same; later releases give standard the higher-quality
  engine settings).
- The judge for pictures is the prompt LLM's vision model (Strata, on its own GPUs): all candidates on one lettered
  sheet scored for match to the brief, flaws and how bad they are, and look; a close call between the top two is
  settled side by side in more detail. If the judge cannot be asked, sharpness picks and the note says so.
- A pipeline's own pictures (3D drawings, assembly parts) stay at one take unless the pipeline asks for best: those
  pipelines run their own checks.

| Tool | What it makes | Engine | Library |
| --- | --- | --- | --- |
| generate\_music | Full songs with vocals or instrumentals | ACE-Step 1.5 XL Turbo / SFT | game (default) or personal |
| generate\_bgm | Background music and loops | Stable Audio 3.0 Medium | game (default) or personal |
| generate\_sfx | Sound effects | Stable Audio 3.0 Small-SFX / Medium | game (default) or personal |
| generate\_speech | One line of speech, designed or cloned voice | VoxCPM2 / Breeze TTS 2 / Ming-3.0 / Fish Audio Drama 3 | required |
| generate\_dialogue | Multi-character scene, per-line files + mixed scene | VoxCPM2 / Breeze TTS 2 | required; Breeze personal only |
| register\_voice | Saves a reusable named voice from a clip or job | Whisper large-v3 turbo (transcript) | required |
| list\_voices | Lists registered voices | — | either |
| generate\_song\_personal | Songs with vocals, higher quality | LeVo 2 large / medium | personal only |
| generate\_image | Images, icons, concept art, textures, UI | FLUX 3 Klein / Krea 2 Turbo / Krea 2 Style | required |
| edit\_image | Edits or combines 1–4 reference images | FLUX 3 Klein edit | required |
| remove\_background | Transparent cut-out PNG | BiRefNet | required |
| upscale\_image | x2 / x4 upscale | SeedVR2 7B / 3B | required |
| generate\_video | Clips with generated sound: 2–10 s in one go, up to 60 s as joined clips | LTX-2.3 (t2v, i2v, ia2v) | required |
| interpolate\_video | Smoother motion, x2–x4 fps | FILM | required |
| add\_audio\_to\_video | Mixes or replaces a video's audio | ffmpeg | required |
| generate\_foley | Sound effects generated to match a video (v5.45) | HunyuanVideo-Foley XXL | required |
| stitch\_videos | Joins 2–60 clips, optional soundtrack | ffmpeg | required |
| create\_music\_video | Lip-synced music video from a song + singer photo | Klein + LTX-2.3 + ffmpeg | personal (default) or game |
| create\_explainer\_video | Narrated explainer from a topic, script or scene list: slides, pictures, music, captions, thumbnail | Strata + VoxCPM2 + Klein + Stable Audio + studio | required |
| create\_tutorial\_video | Narrated how-to from screenshots or recordings: highlight boxes, zoom, step badges, captions | VoxCPM2 + RapidOCR + studio | required |
| create\_parody\_music\_video | Parody song + lip-synced music video + karaoke captions in one call | SoulX-Singer + Klein + LTX-2.3 + studio | personal |
| convert\_voice | Your recording re-spoken in a registered voice, same timing | Chatterbox VC (ComfyUI pack) | required |
| create\_comic | Comic page and/or voiced motion comic with real-text bubbles | Klein + VoxCPM2 + Stable Audio + studio | required |
| make\_graphic, edit\_video, add\_captions, reformat\_video, check\_text | Studio tools (v5.5), see Tool reference, Studio | Chromium templates, ffmpeg, faster-whisper, OpenCV, RapidOCR | required |
| generate\_3d\_model | 3D model from one picture: detailed mesh + textured game GLB | TRELLIS.2 / Pixal3D + Hi3D | required |
| check\_3d\_model, preview\_3d\_model, convert\_3d\_model | Roblox and 3D-print checks, turntable video, FBX / OBJ / STL (v5.24) | trimesh, model-viewer, Blender | required |
| rig\_3d\_model | Skeleton and skin weights, Roblox-ready FBX (v5.24) | UniRig + Blender (`media-rig`) | required |
| generate\_texture, generate\_icon\_set, generate\_sprite\_sheet | Seamless PBR textures, icon atlases, sprite sheets (v5.25) | FLUX 3 Klein, BiRefNet | required |
| create\_character\_sheet | Character turnaround sheet (v5.25) | Qwen-Image-Edit 2511 + Multiple-Angles LoRA, or FLUX 3 Klein | required |
| upscale\_video | Video upscale and restoration (v5.25) | SeedVR2 3B | required |
| dub\_video | Translate and re-voice a video (v5.26), optional lip re-sync (v5.45) | faster-whisper, prompt LLM, VoxCPM2, Mel-Band RoFormer, InfiniteTalk | required |
| create\_podcast | Two-host episode from a topic or documents (v5.26) | prompt LLM, VoxCPM2, Stable Audio | required |
| image\_to\_svg | Vector art (v5.26) | vtracer | — |
| paint\_image | Inpaint / outpaint (v5.26) | FLUX 3 Klein | required |
| transcribe\_media, media\_info, search\_library, list\_assets, media\_status | Read and find (v5.23) | faster-whisper, ffmpeg, RapidOCR | — |
| media\_check\_job | Status and download links for a job | — | — |
| media\_list\_jobs | Recent jobs | — | — |
| media\_cancel\_job | Cancels a queued or running job | — | — |

**Libraries.** Every output goes to one of two libraries that never mix. `game` is for Animal Uprising proof-of-concept assets (the release assets are made by hand) and, like `personal`, can use every model; `personal` is for everything else. With `COMMERCIAL_LIMITS=on` on media-mcp the server refuses non-commercial models (Breeze TTS 2, LeVo 2, UltraTex, animate\_3d\_model) in commercial libraries again. Registered voices also stay in the library they were registered in.

## Connection

Connect any MCP client to `http://SERVER_IP:8190/mcp` using the streamable HTTP transport. It is stateless. It needs a bearer token when `MCP_TOKEN` is set, and none otherwise: then keep the port on the LAN.

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `http://SERVER_IP:8190/mcp` | POST | MCP, streamable HTTP, stateless (recommended) |
| `http://SERVER_IP:8190/sse` | GET | MCP, legacy SSE transport (older clients only) |
| `http://SERVER_IP:8190/health` | GET | JSON status of ComfyUI, workflows, voice nodes, LeVo and the prompt LLM; HTTP 200 when healthy, 503 when not |
| `http://SERVER_IP:8190/upload` | GET, POST | Web page and multipart endpoint for uploading images, audio or video; returns `upload:...` references |
| `http://SERVER_IP:8190/files/<game\|personal>/...` | GET, HEAD | Downloads of finished outputs; these are the links `media_check_job` returns |

**Web console.** A browser console for people runs at `http://SERVER_IP:8190/` (also `/ui`, and `http://mediagen.example.lan/` through Nginx Proxy Manager). It offers:

- forms for every tool, with the same validation as chat;
- the live queue, plus pause and resume;
- job history with retry and delete;
- a file browser with previews and downloads;
- uploads, voices, stats, service health and logs;
- **Connect** (server v5.2): a live MCP test that connects the way a chat client does, copy-ready setup for Foundry Router, AnythingLLM, Open WebUI and Cline/Kilo, the model instructions below, and the settings in effect.

Its JSON API lives under `/api/*`. AI assistants should keep using the MCP tools. If `GUI_PASSWORD` is set, the console needs a login; `/mcp`, `/upload` and `/files` stay open either way. To stop other websites from reaching the API through a borrowed domain name, the console only answers when the address is an IP, `localhost`, the `PUBLIC_BASE_URL` host, or a name listed in `UI_HOSTS`.

### Client setup

Use one route per client. A client that reaches media-gen both directly and through Foundry Router sees every tool twice.

**Foundry Router (the main path).** Router web UI, MCP tab, add a connection:

| Field | Value | Why |
| --- | --- | --- |
| name | `Media_Gen` | Exactly this: Foundry's `/v1/audio/speech` endpoint (`audio.job_servers`) and the coordinator's tool rules look it up by name |
| url | `http://SERVER_IP:8190/mcp` | Same host as `PUBLIC_BASE_URL`, so Foundry fetches finished images and audio and shows them inline in the chat |
| transport | `streamable-http` | |
| timeout\_seconds | `120` | Every tool answers in under a second with a job\_id |
| long\_running | `false` | Not needed: media-gen queues its own jobs |
| persistent\_session | `true` | |

Then run Tool Sync (23 tools) and grant **the whole Media\_Gen server** to each persona that should make media, not single tools, so `media_check_job` and `media_list_jobs` always come along. A client that brings its own tools (AnythingLLM `@agent`, Open WebUI native tools, Cline) gets persona tools only according to its *MCP with client tools* setting: use `all`, or a list that names `Media_Gen`. `dedupe` drops the image, speech and music tools when the client has tools for those.

**AnythingLLM.** Through Foundry: attach Foundry's own MCP endpoint (Foundry UI, Backends, Foundry-MCP aggregator, which prints a ready block). Direct: `anythingllm_mcp_servers.json` in the storage `plugins` folder (Docker: `/app/server/storage/plugins/`):

```json
{ "mcpServers": { "media-gen": { "type": "streamable", "url": "http://SERVER_IP:8190/mcp" } } }
```

Then Agent Skills, MCP Servers, Refresh, keep all 23 tools on, and start messages with `@agent`. AnythingLLM gives up on a tool after about 60 s; media-gen answers in under a second, so a timeout means the call never arrived (for example a model still loading in Foundry).

**Open WebUI (0.6.31 or newer).** Admin Panel, Settings, External Tools, **+**, type *MCP (Streamable HTTP)*, URL `http://SERVER_IP:8190/mcp`, authentication None. Then on the model: tick the tool, and set Advanced Params, Function Calling to **Native**.

**Cline / Kilo Code.**

```json
{ "mcpServers": { "media-gen": { "type": "streamableHttp", "url": "http://SERVER_IP:8190/mcp",
  "disabled": false, "autoApprove": ["media_check_job", "media_list_jobs", "list_voices"] } } }
```

Kilo Code takes the same block with `"type": "streamable-http"`.

**Instructions for the chat model.** Local models use the tools far more reliably with this in the system prompt (AnythingLLM workspace prompt, Open WebUI model prompt, or the Foundry persona). The Connect page has a copy button.

```text
You can make media with the media-gen tools: music, sound effects, speech and dialogue, images, video, music videos and parody songs.

How they work:
- Every generate tool queues a job on a GPU server and answers at once with a job_id. Tell the user what you queued and the job_id, then stop. Do not wait or check in a loop.
- When the user asks about it ("is it done?", "show me"), call media_check_job once (job_id "last" checks the newest job) and give the download links exactly as listed. If it is still running, say so and stop.
- media_list_jobs finds the job the user means. Use media_cancel_job only when asked.
- library is required on most tools: "game" for Animal Uprising game assets, "personal" for everything else. Ask if it isn't clear.
- Image, audio and video inputs take a job_id from an earlier job, an "upload:..." reference or a URL. For their own files, users upload at http://SERVER_IP:8190/upload and paste the upload: reference.
- Write prompts, captions and lyrics yourself, in detail. Leave optional settings out unless the user asks for them.
- One job per request unless the user asks for more; jobs run one at a time.
- Parody songs: analyze_song, then media_check_job to read the numbered lines with syllable counts, then generate_parody_song with new lines of the same length. Test a 30-second section first.
- Words on screen (titles, thumbnails, charts, captions) come from make_graphic, edit_video texts and add_captions, which draw real type. Image models garble text; check_text verifies an image.
- Finished videos: edit_video assembles clips, graphics, narration and music; add_captions adds captions; reformat_video makes vertical Shorts/Reels.
```

**What clients see (server v5.2).** Tool names, parameters and result text are unchanged; the listing and argument handling are friendlier to local models:

- Each parameter's help sits in its own `description` in the JSON schema; the tool description keeps the summary plus one line on job\_ids and media inputs. About 10k tokens for all 23 tools (12k before, with a duplicate output schema per tool).
- Schemas are plain: no `anyOf [x, null]` for optional fields, no titles. Results are plain text (no duplicate structured copy).
- Annotations mark `media_check_job`, `media_list_jobs` and `list_voices` read-only, so clients can auto-approve them.
- Arguments are forgiving: `""`, `"null"`, `"none"`, `"auto"` or `"default"` for an optional field means "leave it out"; `"true"`/`"false"`, `"32"` and `32.0` are converted; a JSON string becomes the list or object it spells; enum values match in any case; `{"args": {...}}` wrappers are unwrapped; a client prefix on the tool name (`Media_Gen-generate_image`) is ignored.
- A wrong argument comes back as one short line per field, for example `generate_image: library must be one of 'game' or 'personal' (got "work")`.
- `/mcp/` works like `/mcp`, and a POST without the `Accept` header the spec asks for still gets an answer.

**Uploading files for a tool.** Chat attachments do not reach the tools: an attached image arrives inside the message and the model cannot copy it into a tool argument. Upload the file on the upload page instead and pass the returned reference, for example `upload:ccb82c6a_photo.jpg`. A script can POST multipart form data to `/upload` (field name `file`, up to 20 files, 500 MB each). It gets JSON back: `{"uploads":[{"ref":"upload:...","kind":"image","file":"photo.jpg"}],"errors":[]}`.

**Ports.** ComfyUI is on 8188 and the MCP server and console on 8190. The LeVo service listens on 8191 inside the app (the example compose file maps it to host port 8196).

## How jobs work

Every generation tool validates its arguments, queues a job and immediately returns a 12-character `job_id` (for example `0f7284a082ec`). It never returns file bytes. Results are collected later with one `media_check_job` call.

1. Call a generation tool. The reply has `job_id`, `STATUS: queued`, the queue position and a time estimate.
2. Give the user the `job_id` and stop. Do not poll in a loop: chat clients time out after about 60 s.
3. When the user asks, call `media_check_job` once. While the job is running it reports progress (for example `step 3/7: clip 2`). When it is done it lists download URLs and file details.
4. To reuse a result, pass its `job_id` as an input to another tool.

**Statuses:** `queued` → `running` → `done`, or `failed` (with an error message) or `cancelled`. Jobs survive container restarts, and a music video resumes from its last finished step. The queue holds at most 20 jobs. Each ComfyUI run inside a job is stopped after 30 minutes (`JOB_TIMEOUT_SECONDS=1800`); a music video is many runs, and a LeVo song may take up to 4 hours.

**Media references.** Any argument that takes an image, audio or video file accepts:

| Form | Example | Meaning |
| --- | --- | --- |
| job\_id | `b1ff69e55a9e` | First matching file of a finished job |
| job\_id#n | `a1b2c3d4e5f6#1` | File n of that job, counting from 0 (`#1` = 2nd file) |
| upload reference | `upload:ccb82c6a_photo.jpg` | A file from the upload page |
| server file URL | `http://SERVER_IP:8190/files/personal/image/fox_1a2b.png` or `/files/...` | Any output of this server |
| http(s) URL | `https://example.com/face.jpg` | Downloaded by the server (max 500 MB) |
| data: URI | `data:image/png;base64,...` | Inline base64; only practical for tiny files |

Accepted file types: images `.png .jpg .jpeg .webp .bmp`; audio `.flac .wav .mp3 .ogg .m4a .opus .aac`; video `.mp4` and other common containers. A job used as input must be `done` and in the same library when the tool cares about libraries (voices, for example).

**Outputs.** Files go to `<your outputs folder>/<game|personal>/<type>/` and are served under `/files/<game|personal>/<type>/`. The type folders are `music`, `bgm`, `sfx`, `speech`, `image`, `video` and `music_video`. Each file has a JSON sidecar with its prompt, model and seed.

- **Audio:** a lossless `.flac` master plus loudness-levelled `.ogg` and `.mp3` copies. For the game library, use the `.ogg` or `.mp3` in Roblox. Levels of the copies (5.44.0): speech -18 LUFS, songs -14 LUFS (-16 in the game library), background music -17 LUFS, all with a -1 dBTP ceiling; sound effects are peak-normalised to -1 dBFS. `generate_bgm` with `loop=true` adds `loop_ogg` / `loop_flac`: a seamless loop cut on a bar line with an equal-power crossfade at the seam.
- **Images:** `.png`, RGBA when the background was removed.
- **Video:** `.mp4` (H.264 + AAC).
- **Music videos** also keep each shot's clip and keyframe in a folder next to the final MP4.

Finished files are moved out of ComfyUI's output folder, so use the `/files` links, not ComfyUI's asset panel.

## Tool reference

This section lists all 23 tools and every parameter. Each entry starts with the tool's own guidance, the same text the server sends to the model, followed by a parameter table. In the tables, **required** means the call fails without that parameter, and "none" means it is optional with no default. Ranges and limits are in the guidance bullets.

### Audio

#### generate\_music

Compose a song or music track with ACE-Step 1.5 XL (can sing lyrics). Licensed for use in the game.

- `caption`: describe the music (max 512 chars). Natural language or comma-separated tags both work. Combine genre/style, mood, instruments, timbre/texture words (warm, crisp, airy, punchy), era, production style and, for songs, the vocal type (e.g. "breathy female vocal"). Avoid conflicting styles. Example: "Upbeat orchestral adventure theme for a kids' game, bouncy pizzicato strings, glockenspiel, playful woodwinds, light snare, bright and heroic". Put tempo and key in bpm/key, not in the caption.
- `lyrics`: up to 4096 chars with section tags on their own lines: \[Intro\], \[Verse 1\], \[Pre-Chorus\], \[Chorus\], \[Bridge\], \[Outro\], \[Instrumental\], \[Guitar Solo\], \[Build\], \[Drop\], \[Fade Out\]. One optional modifier per tag, e.g. "\[Chorus - anthemic\]". Lines of 6-10 syllables, blank line between sections, (parentheses) = backing vocals. Ignored when instrumental is true.
- `instrumental`: leave it out to follow the lyrics (with lyrics the song is sung, without them it is instrumental). true = no vocals even with lyrics; the reply then says the lyrics were not used.
- `duration_seconds`: 10-600. 30-180 s is most stable; very long tracks can repeat.
- `bpm`: 30-300 (most reliable 60-180). key: e.g. "E minor", "F# major", "Bb major". time\_signature: "4/4" (most reliable), "3/4", "6/8" or "2/4". These are ALWAYS sent to the model, so pick values that fit the caption; if omitted they are read from the caption ("120 BPM", "in D minor") or default to 100 BPM, C major, 4/4.
- `language`: ISO code of the lyrics (en, es, ja, ...). Ignored for instrumentals.
- `quality`: "fast" (XL Turbo, 8 steps, \~40 s for 30 s of audio) or "high" (XL SFT, 50 steps, several minutes; needs the SFT model installed on the server).
- `variations`: 1-4 (default 1). More only when the user asks for options or takes; each one is a full GPU run.
- `temperature`: 0.5-1.2 (default 0.85). Lower = more predictable, higher = more adventurous.
- `library`: "game" (default) or "personal" (e.g. a song for a music video).
- `seed`: optional, for reproducible results. name: optional short file name.
- `engine` (5.43.0; "auto" since 5.46.2): "auto" (default) sends a sung English song of up to 240 s to MiniMax Music 3 when it is installed, because ACE-Step's vocals sound scratchy next to it. Instrumentals, `quality="high"`, other languages and longer songs go to ACE-Step, and `cover_of` goes to YuE2. "ace" (ACE-Step 1.5 XL), "minimax" (MiniMax Music 3: the strongest songs; 4-8 minutes per song, up to 240 s) or "yue2" (YuE2 3B: writes a score, then sings it; up to 360 s). For minimax and yue2 put tempo, key, language and vocal type in the caption; bpm and key are added to it when given; quality, temperature and time\_signature apply to ace only. Since 5.44.0 each engine gets the caption in its own trained shape: ACE-Step sees it without BPM / key / time-signature words (those go to its own inputs; "in 3/4" sets time\_signature), MiniMax gets the three-part caption its docs ask for (Global Metadata with BPM and key / Vocal Details / Arrangement; a caption already written that way is kept) and YuE2 a short tag list of about 200 characters.
- `cover_of` (yue2 only): a song whose melody the new song follows, with your lyrics and the caption's style (YuE2 Music Cover), e.g. for parody songs.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `caption` | string | **required** |  |
| `lyrics` | string | `""` |  |
| `instrumental` | boolean | (follows the lyrics) |  |
| `duration_seconds` | number | `60` |  |
| `bpm` | integer (optional) | none |  |
| `key` | string (optional) | none |  |
| `time_signature` | string (optional) | none |  |
| `language` | string | `"en"` |  |
| `quality` | enum | `"fast"` | `fast`, `high` |
| `variations` | integer | `1` |  |
| `temperature` | number | `0.85` |  |
| `library` | enum | `"game"` | `game`, `personal` |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |
| `engine` | enum | `"auto"` | `auto`, `ace`, `minimax`, `yue2` |
| `cover_of` | string (optional) | none | audio reference; yue2 only |

#### generate\_bgm

Background music, loops and stems with Stable Audio 3.0 Medium (instrumental only). Licensed for use in the game.

- `prompt`: genre/style + main instruments + supporting layers + rhythm/percussion + mood/energy, as one sentence. Example: "Calm fantasy forest exploration theme with soft wooden flute lead, warm harp arpeggios, airy string pads and light hand percussion, peaceful and curious".
- `category`: "Music" = full arrangement (default). "Instrument" = one instrument or a small group, for loops and stems, e.g. "Marimba and vibraphone percussive loop with resonant wooden and metallic tones".
- `duration_seconds`: 1-374. Full tracks sound best at about 120-190 s; very short music tends to come out loop-like and very long (5-6 min) drifts from the prompt. Loops: 6-20 s. Stems: 20-180 s.
- `bpm`: optional tempo, added to the prompt the way the model was trained.
- `loop` (5.44.0): also make a seamless game loop (`loop_ogg`, `loop_flac`): cut on a bar line near `duration_seconds` and crossfaded at the seam with equal power, so it repeats with no click or gap. Uses `bpm` (100 when not given).
- `expand_prompt`: let a small language model enrich the prompt first. Default: automatic (on for prompts under 12 words, off for detailed prompts).
- `variations`: 1-4 versions with different seeds (default 1; more only when the user asks for options).
- `library`: "game" (default) or "personal" (e.g. a soundtrack for a personal video).

Stable Audio 3 is instrumental only (no vocals or lyrics; English prompts). Write one or two dense, concrete sentences; the server adds the official 'TrackType' prefix and the 'BPM: X. Length: N seconds.' ending.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `prompt` | string | **required** |  |
| `duration_seconds` | number | `120` |  |
| `category` | enum | `"Music"` | `Music`, `Instrument` |
| `bpm` | integer (optional) | none |  |
| `expand_prompt` | boolean (optional) | none |  |
| `variations` | integer | `1` |  |
| `library` | enum | `"game"` | `game`, `personal` |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |
| `loop` | boolean | `false` | seamless loop files as well (5.44.0) |

#### generate\_sfx

Sound effects, ambiences and one-shots with Stable Audio 3.0. Licensed for use in the game.

- `prompt`: describe the sound source, its material/texture, the space (indoor/outdoor, dry/echoing, close/distant) and how it evolves (attack, decay, movement). Examples: "Wooden door creaking open slowly in an old house, echoing interior, eerie tone" / "Glass bottle shattering on concrete, sharp impact, scattered fragments" / "Quiet forest at dawn with birds chirping and soft wind through leaves".
- `category`: "SFX" = effects and ambiences (default). "One-shot" = a single isolated hit or note for music production.
- `duration_seconds`: impacts/clicks 1-3 s, actions/footsteps 3-6 s, ambiences 6-15 s (one-shots 1-11 s).
- `model`: "medium" (default; better quality and prompt accuracy in Stability's benchmarks) or "small" (Small-SFX, faster).
- `expand_prompt`: let a small language model rewrite the prompt first. Default: automatic (on under 12 words).
- `trim_silence`: trim silence at the start/end of the game copies so the sound fires on time (default true).
- `variations`: 1-4 versions with different seeds (default 1; more only when the user asks for options).
- `library`: "game" (default) or "personal" (e.g. sound for a personal video; then add it with add\_audio\_to\_video).

Stable Audio 3 is instrumental only (no vocals or lyrics; English prompts). Write one or two dense, concrete sentences; the server adds the official 'TrackType' prefix and the 'BPM: X. Length: N seconds.' ending.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `prompt` | string | **required** |  |
| `duration_seconds` | number | `3` |  |
| `category` | enum | `"SFX"` | `SFX`, `One-shot` |
| `model` | enum (optional) | none | `medium`, `small` |
| `expand_prompt` | boolean (optional) | none |  |
| `trim_silence` | boolean | `true` |  |
| `variations` | integer | `1` |  |
| `library` | enum | `"game"` | `game`, `personal` |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |

#### generate\_song\_personal

Write-and-sing songs with LeVo 2 (Tencent SongGeneration 2): strong vocals and full arrangements, up to 4.5 minutes. The LeVo 2 weights are licensed for research/education, not commercial use. `library` defaults to personal; the game library works too while `COMMERCIAL_LIMITS` is off (the default).

- `lyrics`: the words, with section tags on their own lines: \[Intro\], \[Verse\], \[Pre-Chorus\], \[Chorus\], \[Bridge\], \[Instrumental\]/\[Solo\]/\[Break\], \[Outro\]. Short lines, one sung phrase per line. (LeVo's own format "\[verse\] line. line. ; \[chorus\] line." is also accepted.) Keep it under \~1500 characters.
- `style`: comma-separated keywords, NOT sentences: gender (male/female), timbre (warm, bright, dark, soft, magnetic), genre (pop, rock, R&B, jazz, folk, electronic, country, hip-hop, blues), emotion (sad, energetic, romantic, melancholic, inspirational), instruments (piano, acoustic guitar, synthesizer, drums, strings). Example: "female, warm, pop, romantic, piano, acoustic guitar".
- `bpm`: optional tempo (added as "the bpm is N").
- `duration_seconds`: 30-270 (default 150). Give the lyrics room: about 3-4 s per sung line plus intro/outro.
- `model`: "large" (default, best; Q8\_0) or "medium" (a little faster). steps / cfg: renderer settings (default 50 / 1.5; steps 10-100, cfg 0.5-5). Takes about 3.5 minutes per minute of song (measured on the 4060 Ti). The result can be the song for create\_music\_video.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `lyrics` | string | **required** |  |
| `style` | string | **required** |  |
| `duration_seconds` | number | `150` |  |
| `bpm` | integer (optional) | none | 40-220 |
| `model` | enum | `"large"` | `large`, `medium` |
| `steps` | integer | `50` | 10-100 |
| `cfg` | number | `1.5` | 0.5-5.0 |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |

### Voice

#### generate\_speech

Speak one line of text: game dialogue, narration, character barks, announcer lines, personal voice-overs.

- `text`: what to say (max 2000 chars). Punctuation drives the delivery. VoxCPM: a leading "(style)" in the text also works, e.g. "(whispering, scared) Did you hear that?". Breeze: inline vocal events (laugh) (sigh) (cough) (clears throat).
- `voice`: a registered voice name (see list\_voices / register\_voice) or any audio reference to clone for this one line.
- `voice_description`: design a NEW voice from words instead, e.g. "an old grumpy badger, deep gravelly voice, slow". A designed voice changes a little every time; to keep a character consistent, make one good line, then register\_voice it from that job\_id and use voice=... afterwards.
- `style`: delivery for this line, e.g. "angry, shouting", "slightly faster, cheerful tone", "whispering".
- `engine`: "voxcpm" (default; fast, about 30 languages), "breeze" (very natural English, needs a transcript for cloning), "ming" (v5.45, Ming-3.0: top open voice cloning, voice design, emotion and free-form direction, inline [Laughter] [Sigh]) or "drama" (v5.45, Fish Audio Drama 3: the most expressive open voice; free-form stage directions such as [sighs], [whispers] or <whisper>...</whisper> anywhere in the text; slower than real time on the 16 GB card, so best for hero lines). With ming or drama and no voice or description, the model picks a voice. Drama 3 cloning writes a missing transcript with Qwen3-ASR.
- `reference_text`: transcript of a one-off reference clip (improves cloning).
- `quality`: "standard" or "high" (VoxCPM: 10 / 25 steps; Ming: the 0.5B model / the 7.9B MoE "tiny"). cfg: 1-5 (default 2; higher = follows the description more, less natural).
- `variations`: 1-4 takes with different seeds. Game copies are trimmed and loudness-normalised to -18 LUFS (OGG + MP3); the FLAC is the untouched master.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `text` | string | **required** |  |
| `library` | enum | **required** | `game`, `personal` |
| `voice` | string (optional) | none |  |
| `voice_description` | string (optional) | none |  |
| `style` | string (optional) | none |  |
| `engine` | enum | `"voxcpm"` | `voxcpm`, `breeze`, `ming`, `drama` |
| `reference_text` | string (optional) | none |  |
| `quality` | enum | `"standard"` | `standard`, `high` |
| `cfg` | number | `2.0` | 1-5 |
| `variations` | integer | `1` | 1-4 |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |

#### generate\_dialogue

Voice a whole scene: several characters, one consistent voice each, every line saved separately for the game PLUS the full scene as one file with natural pauses.

- `script`: one "Name: line" per line (lines without a name continue the previous speaker), or a JSON list of {"speaker": ..., "text": ...}. Max 60 lines. Per-line delivery: start the line with "(style)" for VoxCPM, e.g. "Baroness: (icy, slow) One star. Dreadful service."; Breeze uses inline (laugh) (sigh) events.
- `cast`: who sounds like what, keyed by the names in the script. Each value is either a string (a registered voice name / audio reference, or else a voice description) or an object {"voice": ..., "description": ..., "style": ...}. Example: {"Baroness": "Baroness", "Piñata": {"description": "squeaky excitable little creature, fast"}}
- `pause_seconds`: silence between lines in the scene file (default 0.35).
- `engine`, `quality`, `cfg`: as in generate\_speech.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `script` | string | **required** | max 60 lines |
| `cast` | object | **required** |  |
| `library` | enum | **required** | `game`, `personal` |
| `engine` | enum | `"voxcpm"` | `voxcpm`, `breeze` |
| `pause_seconds` | number | `0.35` |  |
| `quality` | enum | `"standard"` | `standard`, `high` |
| `cfg` | number | `2.0` | 1-5 |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |

#### register\_voice

Save a voice under a name so later lines can use voice="\<name>" and every line of a character sounds the same.

- `name`: the voice's name (max 40 chars).
- `audio`: a clean 3-30 s clip of one person speaking (an upload:, a URL, or the job\_id of a good generate\_speech take - the usual way to lock in a designed game voice).
- `transcript`: exact words of the clip; if omitted it is transcribed automatically with Whisper (a short job).
- `description`: optional note about the voice.
- `replace`: overwrite an existing voice with the same name.

Voices never move between libraries: a job from the personal library cannot become a game voice.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `name` | string | **required** |  |
| `audio` | string | **required** |  |
| `library` | enum | **required** | `game`, `personal` |
| `transcript` | string (optional) | none |  |
| `description` | string (optional) | none |  |
| `replace` | boolean | `false` |  |

#### list\_voices

List registered voices (name, library, clip length, transcript status). Answers at once; no job.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `library` | enum (optional) | none (both) | `game`, `personal` |

### Images

#### generate\_image

Create an image from a text prompt: concept art, game icons, textures, UI graphics, posters, scenes.

- `prompt`: describe subject, setting, composition, lighting, style and medium. For game assets say what it is and the look, e.g. "Game inventory icon of a glowing blue health potion in a round glass flask, cel-shaded, thick dark outline, centered on a plain background". Text in quotes is rendered as lettering.
- `model`: "klein" (default; FLUX 3 Klein - best prompt following, lettering and photoreal) or "krea" (Krea 2 Turbo - stronger artistic/illustrative looks).
- `aspect_ratio`: "1:1" (default), "2:3", "3:2", "3:4", "4:3", "9:16", "16:9", "21:9".
- `megapixels`: 0.25-2.0 (default 1.0, about 1024x1024). Use upscale\_image for larger results.
- `enhance_prompt`: let a language model expand the prompt first (default true; turn off for exact wording). Klein, Krea and Ideogram use their own prompt writers in ComfyUI; for Qwen-Image (v5.51) the server's prompt LLM rewrites it, keeping quoted lettering word for word.
- `style_reference`: an image whose STYLE (palette, rendering, brushwork) should be copied - keeps a set of icons, cards or concept art consistent. Uses Krea 2 Style Reference. style\_strength 0.3-1.5 (default 1.0).
- `sketch_style`: Krea only - muted minimalist sketch look (darkbrush LoRA).
- `transparent_background`: cut the subject out (BiRefNet) and save a PNG with alpha - ideal for icons, sprites and UI.
- `variations`: 1-4 versions with different seeds.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `prompt` | string | **required** |  |
| `library` | enum | **required** | `game`, `personal` |
| `model` | enum | `"klein"` | `klein`, `krea`, `qwen` (Qwen-Image 2.1 Turbo), `qwen_hq` (Qwen-Image 2.1, 35 steps), `ideogram` (Ideogram 4.6, lettering; ComfyUI 0.48+) |
| `aspect_ratio` | string | `"1:1"` | `1:1`, `2:3`, `3:2`, `3:4`, `4:3`, `9:16`, `16:9`, `21:9` |
| `megapixels` | number | `1.0` | 0.25-2.0 |
| `enhance_prompt` | boolean | `true` |  |
| `style_reference` | string (optional) | none | image reference |
| `style_strength` | number | `1.0` | 0.3-1.5 |
| `sketch_style` | boolean | `false` | Krea only |
| `transparent_background` | boolean | `false` |  |
| `variations` | integer | `1` | 1-4 |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |

#### edit\_image

Edit an image, or combine reference images (instruction based): FLUX 3 Klein (default), Qwen-Image 2.1 (up to 10 references, best at keeping a character the same) or Ideogram 4.6 (lettering and design; keeps the rest of the picture exactly; ComfyUI 0.48+).

- `prompt`: say what to change and what to keep, e.g. "Change the jacket to red leather, keep the face and pose" / "Put the character from the first image into the forest from the second image, same art style" / "Make the person from the reference photo a medieval knight in a castle courtyard, keep their exact face". Refer to references as "the first image", "the second image", ...
- `images`: list of 1-4 image references (the first one is the main image).
- `aspect_ratio`: leave empty to keep the first image's shape, or "1:1", "16:9", "9:16", "4:3", ... to change it.
- `megapixels`: 0.25-2.0 (default 1.0).
- `enhance_prompt`: a vision-language model rewrites the instruction while looking at the images (default true). For Qwen-Image (v5.51) the server's prompt LLM rewrites the instruction from its words alone.
- `transparent_background`: cut out the result (PNG with alpha).
- `variations`: 1-4.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `prompt` | string | **required** |  |
| `images` | list of string | **required** | 1-4 image references (1-10 with qwen) |
| `model` | enum | `"klein"` | `klein`, `qwen`, `qwen_hq`, `ideogram` |
| `library` | enum | **required** | `game`, `personal` |
| `aspect_ratio` | string (optional) | none (follow first image) | same values as generate\_image |
| `megapixels` | number | `1.0` | 0.25-2.0 |
| `enhance_prompt` | boolean | `true` |  |
| `transparent_background` | boolean | `false` |  |
| `variations` | integer | `1` | 1-4 |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |

#### remove\_background

Remove the background of an image (BiRefNet; BiRefNet v2 with cleaner edges on ComfyUI 0.48+ once its file is installed) and save it as a PNG with transparency. Good for game icons, sprites, character cut-outs and UI art.

- `image`: one image reference.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `image` | string | **required** |  |
| `library` | enum | **required** | `game`, `personal` |
| `name` | string (optional) | none |  |

#### upscale\_image

Upscale and restore an image with SeedVR2 (adds real detail, not just bigger pixels).

- `image`: one image reference.
- `scale`: 2 (default) or 4. The result may be at most 4096 px on its longest side.
- `model`: "7b" (default, best quality) or "3b" (faster, lighter).

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `image` | string | **required** |  |
| `library` | enum | **required** | `game`, `personal` |
| `scale` | integer | `2` | `2`, `4`; max 4096 px longest side |
| `model` | enum | `"7b"` | `7b`, `3b` |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |

### Video

#### generate\_video

Generate a video clip WITH matching sound (LTX-2.3: picture and audio are generated together, so footsteps, ambience, speech and impacts are synced to the action).

Modes (chosen automatically from the inputs):

- prompt only → text to video
- prompt + image → image to video (the image is the first frame; make it with generate\_image/edit\_image)
- prompt + image + audio → performance / lip-sync: the person in the image sings or speaks the audio (audio\_start\_seconds picks the part of the audio to use; the original audio is kept)

Parameters:

- `prompt`: describe the action and camera in one flowing paragraph, in present tense: who/what, what happens in order, camera movement (slow dolly in, handheld tracking, static wide), lighting, and the sounds you want ("rain hitting the window, distant thunder"). Dialogue in quotes is spoken.
- `duration_seconds`: 2-10 for one clip (default 5); longer, up to 60, is rendered as several clips, each continuing from the last frame of the one before, and joined (not for lip-sync). The limits are server settings (`VIDEO_MAX_SECONDS`, `VIDEO_LONG_MAX_SECONDS`).
- `resolution`: "720p" (1280x704, default), "720p\_vertical" (704x1280), "square" (960x960), "480p" (832x448), "480p\_vertical" (448x832). 480p renders about twice as fast. (LTX needs sides in multiples of 64.)
- `fps`: 24 (default) or 25.
- `enhance_prompt`: rewrite the prompt with the official LTX prompt guide before rendering. Done by the server's local LLM (seconds) when one is configured - then it is on by default. Without one it falls back to LTX's own Gemma 12B, which adds about 10 minutes on this card, so it is off by default. Either way, a detailed prompt helps.
- `negative_prompt`: optional, things to avoid.
- `variations`: 1-4. Rendering takes about 3-5 minutes per 5 s clip (plus \~1 minute to load the model the first time).
- `engine` (5.43.0): "auto", "ltx2.5", "ltx2.3" or "infinitetalk". InfiniteTalk (Wan 2.1 14B, 480p) turns a picture and an audio track into a singing or speaking performance of any length, up to 10 minutes in one job (a whole song): it renders 81-frame windows at 25 fps, each continuing from the last 9 frames of the one before, and keeps the original audio as the soundtrack. Roughly 1-2 minutes of rendering per second of video; a restart resumes after the last finished window.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `prompt` | string | **required** |  |
| `library` | enum | **required** | `game`, `personal` |
| `image` | string (optional) | none | image reference; enables image-to-video |
| `audio` | string (optional) | none | audio reference; needs `image`; enables lip-sync |
| `audio_start_seconds` | number | `0.0` |  |
| `duration_seconds` | number | `5.0` | 2-10 in one clip; up to 60 as joined clips |
| `resolution` | enum | `"720p"` | `720p`, `720p_vertical`, `square`, `480p`, `480p_vertical` |
| `fps` | integer | `24` | `24`, `25` |
| `enhance_prompt` | boolean (optional) | none (on when the local LLM is configured) |  |
| `negative_prompt` | string (optional) | none |  |
| `variations` | integer | `1` | 1-4 |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |
| `engine` | enum | `"auto"` | `auto`, `ltx2.5`, `ltx2.3`, `infinitetalk` (image + audio, any length, 480p) |

#### interpolate\_video

Make a video smoother by generating in-between frames (FILM frame interpolation). Length and sound stay the same.

- `video`: one video reference.
- `multiplier`: 2 (default, e.g. 24 → 48 fps) to 4.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `video` | string | **required** |  |
| `library` | enum | **required** | `game`, `personal` |
| `multiplier` | integer | `2` | 2-4 |
| `name` | string (optional) | none |  |

#### generate\_foley

v5.45. Sound effects for a video: HunyuanVideo-Foley XXL (fp8) watches the picture and generates 48 kHz sound that follows it (footsteps, doors, splashes, engines, crowds, ambience), then puts it on the video. Long videos are done in passes of up to 15 s, crossfaded over 1 s and levelled to -18 LUFS.

- `video`: one video reference, up to 5 minutes.
- `prompt`: optional words to steer it ("heavy rain on a tin roof, distant thunder"); the picture leads either way.
- `negative_prompt`: sounds to avoid (default: noisy, harsh, distorted, music, speech).
- `mode`: "replace" (default) or "mix" (under the video's own sound). `volume`, `original_volume`: 0-2.
- `quality`: "standard" (30 steps) or "high" (50 steps).
- Gives the video (mp4) and the sound on its own (flac, ogg). It makes sound effects and ambience, not music or speech.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `video` | string | **required** |  |
| `library` | enum | **required** | `game`, `personal` |
| `prompt` | string (optional) | none |  |
| `negative_prompt` | string (optional) | none |  |
| `mode` | enum | `"replace"` | `replace`, `mix` |
| `volume` | number | `1.0` | 0-2 |
| `original_volume` | number | `1.0` | 0-2 |
| `quality` | enum | `"standard"` | `standard`, `high` |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |

#### add\_audio\_to\_video

Put music, a sound effect or a voice track onto a video (ffmpeg, no GPU). Call it several times to layer several sounds. The video keeps its length.

- `video`, `audio`: one reference each (e.g. job\_ids from generate\_video and generate\_music/generate\_sfx).
- `mode`: "mix" (default) layers the audio over the video's own sound; "replace" swaps the soundtrack.
- `at_seconds`: where in the video the audio starts (default 0).
- `audio_start_seconds`: skip into the audio file.
- `volume`: 0-2 for the added audio (default 1).
- `original_volume`: 0-2 for the video's own sound when mixing (default 1).
- `loop`: repeat the audio until the video ends.
- `fade_out_seconds`: fade the end (default 0).

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `video` | string | **required** |  |
| `audio` | string | **required** |  |
| `library` | enum | **required** | `game`, `personal` |
| `mode` | enum | `"mix"` | `mix`, `replace` |
| `at_seconds` | number | `0.0` |  |
| `audio_start_seconds` | number | `0.0` |  |
| `volume` | number | `1.0` | 0-2 |
| `original_volume` | number | `1.0` | 0-2 |
| `loop` | boolean | `false` |  |
| `fade_out_seconds` | number | `0.0` |  |
| `name` | string (optional) | none |  |

#### stitch\_videos

Join video clips into one longer video (ffmpeg, no GPU) - for long-form video made of short generated clips.

- `clips`: 2-60 video references in playing order.
- `transition`: "cut" (default) or "crossfade" (transition\_seconds, default 0.5).
- `resolution`: optional output size ("720p", "720p\_vertical", "square", "480p", "480p\_vertical"); default = first clip.
- `audio`: optional soundtrack (music job\_id etc.) laid over the result.
- `keep_clip_audio`: keep the clips' own sound (default true; mixed under the soundtrack).
- `audio_volume`: 0-2. `audio_start_seconds`: skip into the soundtrack.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `clips` | list of string | **required** | 2-60 video references |
| `library` | enum | **required** | `game`, `personal` |
| `transition` | enum | `"cut"` | `cut`, `crossfade` |
| `transition_seconds` | number | `0.5` |  |
| `resolution` | enum (optional) | none (first clip's size) | `720p`, `720p_vertical`, `square`, `480p`, `480p_vertical` |
| `audio` | string (optional) | none |  |
| `keep_clip_audio` | boolean | `true` |  |
| `audio_volume` | number | `1.0` | 0-2 |
| `audio_start_seconds` | number | `0.0` |  |
| `name` | string (optional) | none |  |

#### create\_music\_video

Make a complete music video for a song, with a lead singer who looks like the person in a photo.

The pipeline: 1) a keyframe per shot (FLUX 3 Klein; the singer's face comes from singer\_image), 2) a video clip per shot (LTX-2.3: "performance" shots lip-sync the singer to that part of the song, "broll" shots animate the scene), 3) every shot is cut to its exact length and the song is laid over the whole video. media\_check\_job shows progress. It resumes where it stopped if the server restarts. Measured: 3 shots / 20 s at 480p took about 20 minutes; a 2-minute 720p video takes roughly 1.5-3 hours.

- `song`: an audio reference, usually the job\_id of generate\_music or generate\_song\_personal (make the song first, with lyrics). The video is as long as the shots, which do not have to cover the whole song.
- `singer_image`: a clear, front-facing photo of the person (upload at the upload page), or a generated image.
- `shots`: the shot list YOU plan from the song's lyrics/structure. Shots must be in order, back to back (each start = previous end), first start 0, 1-10 s each, and must not run past the end of the song. Cut on the beat (one bar at 120 BPM = 2 s), change shot every 4-8 s, \~60-70% performance shots. Leave shots empty to let the server cut the song into \~8 s shots from `concept` (less tailored).
- `concept`: overall look/story used for automatic shots (and as a hint), e.g. "rainy cyberpunk city at night".
- `broll_concept` (5.51): what the automatic b-roll shots show, when it differs from the singer's shots (default: `concept`). Keep the song's subject here, not in `concept`: in the singer's own shots it can turn the keyframe into a split picture.
- Automatic shots follow the singing (5.51): once the vocals are split off, the plan is cut along the sung and instrumental stretches. Sung parts are lip-synced; intros, solos and outros get b-roll and shots of the singer listening with lips closed. A planned performance shot that lands on a part with no singing is rendered without lip-sync. After assembly the vision model checks the mouth where the voice is silent and where it sings, and a mismatch becomes the job's warning.
- `style`: a style phrase added to every prompt, e.g. "35mm film look, shallow depth of field, moody color grade".
- `resolution`: "720p" (default), "720p\_vertical", "square", "480p", "480p\_vertical" (480p renders about twice as fast).
- `fps`: 24 (default) or 25.
- `library`: "personal" (default) or "game" (e.g. a trailer).

Each shot object:

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `start` | number (s) | yes | 0 for the first shot, then the previous shot's `end` |
| `end` | number (s) | yes | 1-10 s after `start` |
| `type` | `performance` \| `broll` | no (default `performance`) | performance = singer lip-syncs this part of the song; broll = animated scene |
| `scene` | string | yes | What the frame looks like: place, outfit, lighting, shot size, e.g. "singing into a vintage microphone on a smoky neon-lit stage, close-up" |
| `motion` | string | no | What happens and the camera move, e.g. "slow push-in while he sings the chorus with eyes closed" |
| `use_singer` | boolean | no | Put the singer in the shot; default true for performance, false for broll; must be true for performance |

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `song` | string | **required** | audio reference |
| `singer_image` | string | **required** | image reference |
| `shots` | list of object (optional) | none | give `shots` or `concept` |
| `concept` | string (optional) | none |  |
| `broll_concept` | string (optional) | `concept` | what automatic b-roll shots show |
| `style` | string (optional) | none |  |
| `resolution` | enum | `"720p"` | `720p`, `720p_vertical`, `square`, `480p`, `480p_vertical` |
| `fps` | integer | `24` | `24`, `25` |
| `library` | enum | `"personal"` | `game`, `personal` |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |

### Songs (server v5.1)

These tools take an existing song apart and re-sing it, in two steps. First `analyze_song`, then `generate_parody_song`, which can give the song new words (parody) or a new voice (cover). They run in the separate `media-singer` container (SoulX-Singer, Apache-2.0) and their results go to the personal library. The first job downloads about 12.5 GB of models.

#### separate\_stems

Split a song into its lead vocal and the instrumental (karaoke track), with Mel-Band RoFormer (lead-vocal karaoke model + de-reverb). Backing vocals stay in the instrumental.

- `song`: the audio (an upload:, a job\_id, a URL).
- `library`: "personal" (default). Use "game" only for music you own (e.g. a generate\_music result). Gives: instrumental (flac + mp3), lead vocal with its reverb (flac + mp3) and the dry lead vocal (flac).

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `song` | string | **required** | 5-900 s |
| `library` | enum | `"personal"` | `game`, `personal` |
| `name` | string (optional) | none |  |

#### analyze\_song

Step 1 of a parody or cover: take a song apart so it can be re-sung with new words or a new voice.

Splits off the lead vocal and the instrumental, transcribes the words, finds every note of the melody and lists each sung line with its timing and syllable count, plus tempo and key. media\_check\_job then shows the numbered lines; write the new lyrics line by line with the SAME syllable count (+-1) so they fit the melody. Works best with one clear lead singer in English; rap, duets, heavy effects and live recordings are harder.

- `song`: the original song (an upload:, a job\_id, a URL); 10 s to 10 minutes. Personal library only. Then use generate\_parody\_song with this job\_id.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `song` | string | **required** | 10-600 s |
| `language` | enum | `"English"` | `English`, `Mandarin`, `Cantonese` |
| `name` | string (optional) | none |  |

#### generate\_parody\_song

Step 2: re-sing an analysed song in another voice on the original melody and beat, over the original instrumental (SoulX-Singer, zero-shot voice cloning).

- `analysis`: job\_id of analyze\_song.
- `voice`: a voice registered in the personal library (register\_voice), or an audio reference of the voice: 5-30 s of one person; a clip of them SINGING gives the most convincing result.
- `mode`: "parody" (default) sings NEW words on the original notes; "cover" keeps the original words and converts the original vocal into the voice (no lyrics needed).
- `lyrics` (parody): one line per sung line of the analysis, either in order or numbered "12: new words" (any order, only the lines you change). "=" keeps a line's original words, "-" mutes it. Blank lines are ignored. Match each line's syllable count (+-1); longer lines are squeezed onto the same notes and sound rushed. Write numbers as words.
- `section_start_seconds`, `section_end_seconds`: render only part of the song (a quick test of one verse, \~30 s); leave empty for the whole song.
- `pitch_shift`: semitones (e.g. -12 for a male voice singing a female song); empty = automatic.
- `vocal_volume_db`: -12..12 relative to the original singer's level. `reverb`: light room on the new vocal. `steps` / `cfg`: 8-64 / 1-6 (defaults 32 / 3).
- `voice_language`: language of the voice clip. `voice_has_music`: true if the clip has music under the voice (it is separated first).
- `control` (parody, v5.3; `smooth` v5.4): `"score"` (default) sings the new words on the original notes and rhythm and keeps them clear; `"smooth"` sings the same notes along a natural pitch curve (glides, light vibrato) for a more flowing line; `"melody"` follows the original singer's exact pitch curve, with about twice the word errors on new lyrics (SoulX's own tests), so use it only for tiny word changes.
- `tune` (v5.4): 0-1 pitch correction toward the song's notes. 0 off (default), 0.3-0.6 natural, 1 hard "auto-tune". `legato` (default true): tiny gaps inside a phrase are closed so words flow. `polish` (default true): the finished-vocal chain. Since 5.51.7: an exciter restores the top octave the 24 kHz singing model lacks (since 5.51.9 it steps up until that octave is within about 10 dB of the original singer's, then a broad tone match moves the vocal toward the original's tone, at most 4 dB per band below 8 kHz and 6 dB above), then de-essing, gentle compression, a level match to the original vocal (K-weighted, while singing, +1.5 dB for new words, `vocal_volume_db` on top), up to 6 dB of presence when the original had more, a convolution plate reverb, and the music's 0.8-5 kHz band ducking about 3 dB only while the voice sings.
- `method` (v5.51.7): "auto" (default) sings in two stages when the voice clip is speech: first in the original singer's voice, then voice conversion turns it into the clip's voice (a spoken clip sung directly sounds spoken). "direct" always sings straight in the clip's voice (best with a clip of the voice singing); "two_stage" always uses both stages. Slower: the second stage adds about a minute per 30 s.
- `word_check` (v5.3, English): speech recognition listens to every new line; lines it can't make out are sung again (up to `retries` extra takes, default 2) and the clearest take of each line is kept. media\_check\_job lists unclear lines with what was heard; the console's job page shows a Word check table. The job also warns when the voice clip is speech: SoulX copies a voice far more clearly from 10-30 s of the person singing.
- Gives the full mix (flac/mp3/ogg) and the new vocal on its own. The result can be the song for create\_music\_video. media\_check\_job lists lines that sound rushed, lines whose new words did not fit (sung with the original words instead) and words that landed on notes too short to sing.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `analysis` | string | **required** | analyze\_song job\_id |
| `voice` | string | **required** | personal voice or audio reference |
| `lyrics` | string (optional) | none | required for parody |
| `mode` | enum | `"parody"` | `parody`, `cover` |
| `section_start_seconds` | number (optional) | none |  |
| `section_end_seconds` | number (optional) | none | section at least 3 s |
| `pitch_shift` | integer (optional) | none (automatic) | -24 to 24 |
| `vocal_volume_db` | number | `0.0` | -12 to 12 |
| `reverb` | boolean | `true` |  |
| `steps` | integer | `32` | 8-64 |
| `cfg` | number | `3.0` | 1-6 |
| `voice_language` | enum | `"English"` | `English`, `Mandarin`, `Cantonese` |
| `voice_has_music` | boolean | `false` |  |
| `control` | enum | `"score"` | `score`, `smooth`, `melody` |
| `tune` | number | `0` | 0-1 |
| `legato` | boolean | `true` |  |
| `polish` | boolean | `true` |  |
| `method` | "auto" \| "direct" \| "two_stage" | `"auto"` | two stages for a spoken voice clip |
| `word_check` | boolean | `true` | English only |
| `retries` | integer | `2` | 0-4 extra takes for unclear lines |
| `seed` | integer (optional) | none |  |
| `name` | string (optional) | none |  |

Example (test the first verse of an analysed song in a registered voice):

```json
{"tool": "generate_parody_song", "arguments": {"analysis": "48d412687365", "voice": "victor", "lyrics": "1: my old truck is parked outside\n2: rusty fenders, cracked and dry\n3: -", "section_start_seconds": 0, "section_end_seconds": 30}}
```

#### Real people dancing and singing (v5.46.0)

These three tools animate a real person from photos for parody and music videos. `likeness_consent` defaults to
true since v5.51 (the owner's own photos, for personal use); false refuses. A photo the vision model reads
as someone under 18, or as a well-known public figure, is refused. Photos of a different shape are outpainted to the
video's shape, not cropped.

**generate_dance_video**(photo, library, likeness_consent, dance_video?, music?, dance_start_seconds, music_start_seconds,
seconds, style, energy, size, prompt, keep_clip_audio, smooth, identity_strength, seed, name). There are two modes:

- With `dance_video`, the person copies that clip's moves (Wan Animate 2 distilled). It renders in windows of 77
  frames at 16 fps and is smoothed to 32 fps. A clip runs up to 120 s, and takes about 10 minutes per 5 s.
- With `music` only, the person dances to the beat. With `engine` "auto" (the default), Wan Dancer is used only for a
  full-body photo in one of its styles (street, kpop, latin, tap, classical); a clip runs 5-30 s and takes 25-40
  minutes per 5 s. Otherwise (a close-up photo, or country, two_step, disco, swing or ballroom), LTX makes a
  reference dance in that style and Wan Animate 2 copies it, which keeps the face. That takes about 20 minutes for
  10 s. `engine` "copy" or "dancer" forces one route. `energy` is low, medium, high or max.

**generate_singing_video**(photo, audio, library, likeness_consent, audio_start_seconds, seconds, vocal_stem, size,
prompt, smooth, seed, name). The whole body sings the vocal (Wan 2.2 S2V). A clip runs up to 40 s, and takes about
3 minutes per 5 s. For close-ups and long takes, use generate_video with `engine="infinitetalk"`.

**create_clone_music_video**(song, characters, library, likeness_consent, parts?, dance_video?, dance_start_seconds,
dance_style, dance_energy, broll?, prompt, size, sharpen, seed, name). This makes the finished video in one call:

- **Characters:** 1-2 people, each given as a saved character name or as {name, photo, body_photo}.
- **Who sings when:** a make_duet_song job brings its own vocals and parts. Otherwise give `parts`
  ([{start, end, who: name | "both" | "dance"}]). Without either, the sung stretches alternate between the people.
- **Shots:** sung parts alternate close-ups (InfiniteTalk) and full-body shots (S2V), 3-10 s each. Shared parts
  switch singer every 5 s. Instrumental stretches become dance shots, with optional `broll` scenery prompts mixed
  in. Dance shots copy `dance_video`, or one LTX reference dance in `dance_style`. `dance_engine` "dancer" uses
  Wan Dancer instead, for full-body photos only.
- **Finishing:** each shot is upscaled 2x when `sharpen` is on, then everything is cut to the song. The result
  includes `mp4` and `shots_json`.
- **Time:** about 1-2 hours per minute of song.

Saved characters can also hold a full-body photo (`body_image`) and the consent statement (`real_person`,
`likeness_consent`).

#### make_duet_song (v5.45.8)

A two-singer song in one job. MiniMax Music 3 sings the whole song with singer A's voice; `analyze_song` splits the
vocal and the instrumental; `transcribe_media` times every sung word on the vocal; `generate_parody_song`
(mode `cover`) re-sings the vocal in singer B's voice; then the lyrics' section headers decide who sings where. The
words of each part are matched to the timed words, and the two vocals are mixed over the instrumental with 0.12 s
hand-overs (both voices at 0.8 on shared parts). The mix is levelled to about -14 LUFS with a -1 dBTP ceiling. Each
step is a child job, so a restart resumes. About 20-30 minutes.

| Argument | Type | Default | Notes |
|---|---|---|---|
| `caption` | string | required | style; "<singer_a> lead vocal" is added when the caption doesn't say it |
| `lyrics` | string | required | section headers say who sings: `[Verse 1 - Female]`, `[Verse 2 - Male]`, `[Chorus - Duet]`, or the names; a header with no singer keeps the one before |
| `voice_b` | string | required | registered voice or an audio reference of singer B |
| `voice_consent` | boolean | `true` | default true since v5.51 (personal use, consent given); false refuses |
| `singer_a` / `singer_b` | "female" / "male" | female / male | who A and B are |
| `name_a` / `name_b` | string (optional) | none | names used in the headers |
| `pitch_shift_b` | integer (optional) | auto | -12 for female A to male B, +12 for the reverse, else 0 |
| `duration_seconds` | number | `150` | 30-240 |
| `library`, `seed`, `name` | | personal | |

Gives `flac`, `mp3`, `vocal_a_flac`, `vocal_b_flac`, `instrumental_flac` and `parts_json` (each part with its start,
end and singer). The result can be the song for `create_music_video`.

### Studio: graphics, editing, captions, formats (server v5.5)

These run on the CPU in their own lane, beside the GPU queue: a caption job or a thumbnail never waits behind a long video render. All return a job_id like the rest, except `check_text`, which answers at once.

**Readable text rule.** AI image models garble small or dense text. Put titles, captions, labels, numbers and thumbnail words on with `make_graphic` / `edit_video` / `add_captions` (real type). Use `check_text` after `generate_image` when the picture itself must contain words.

#### make_graphic

A graphic with exact text, drawn from design templates by a browser engine, or with `animate: true` a video clip of it.

| Parameter | Type | Default | Notes |
| --- | --- | --- | --- |
| `template` | enum | **required** | `title`, `lower_third`, `quote`, `thumbnail`, `list`, `steps`, `stats`, `chart`, `timeline`, `comparison`, `meme`, `text`, `kinetic`, `code`, `end_card`, `caption_bar` |
| `library` | enum | **required** | `game`, `personal` |
| `title` | string | none | Headline. `*word*` = accent colour, `**word**` = highlight block. Shrinks to fit. |
| `subtitle`, `text`, `footer` | string | none | Second line / body / small last line (meme: `text` top, `footer` bottom) |
| `items` | list of strings | none | list/steps `"Title: detail"`, stats `"42%: of voters"`, chart `"Label: 42"`, timeline `"2024: event"`, comparison `"Row | left | right"` |
| `columns` | list | `["Before","After"]` | comparison headings |
| `chart` | enum | bar (column above 7 items) | `bar`, `column`, `line`, `pie`, `donut`; `unit` e.g. `"%"` |
| `image`, `image_mode` | media, enum | none, `background` | background photo, or `side` (subject on the right, thumbnails); the meme picture |
| `logo` | media | none | corner logo |
| `size` | enum | `landscape` | `landscape` 1920x1080, `vertical` 1080x1920, `square`, `portrait` 1080x1350, `thumbnail` 1280x720 |
| `theme` / `font` | enum | `dark` / `modern` | themes `dark`, `light`, `bold`; fonts `modern`, `bold`, `condensed`, `elegant`, `tech`, `comic` |
| `accent`, `align`, `transparent`, `meme_style` | | `#f5b700`, `left`, false, `classic` | transparent = no background, for overlays |
| `animate`, `duration_seconds`, `fps`, `outro` | | false, 6, 30, true | animated: titles slide in, charts grow, counters count, steps reveal, kinetic words pop, code types; transparent animations are ProRes 4444 .mov |

Outputs: PNG (+ JPEG under 2 MB for thumbnails), or MP4 / .mov.

#### edit_video

One timeline. `clips` play in order (a plain reference string is fine); `overlays`, `texts` and `audio` sit on top.

- clip: `{"src", "duration" (images default 4), "trim_start", "trim_end", "speed" 0.25-4, "volume" 0-2, "motion" (images: zoom_in default, zoom_out, pan_left, pan_right, pan_up, pan_down, none), "fit" (cover default, contain, blur), "transition" (how it comes in: cut default, fade, fadeblack, fadewhite, dissolve, slideleft, slideright, slideup, slidedown, wipeleft, wiperight, circleopen, smoothleft, pixelize, radial), "transition_seconds" 0.5}`
- overlay: `{"src", "start", "end", "position" (auto default: frame-sized graphics fill the frame, others centre; or full, center, top, bottom, left, right, top_left, top_right, bottom_left, bottom_right), "width" 0.05-1 (0.35), "x"/"y" fractions, "fade" 0.3, "opacity"}`
- text: `{"text", "start", "end", "style" (caption default, title, lower_third + "subtitle", big)}` or just a string
- audio: `{"src", "start", "trim_start", "duration", "volume", "role" (music default: ducks under speech; voice: narration; sfx), "duck" true, "fade_in", "fade_out" (music 1.5), "loop"}`
- `size` landscape/vertical/square/portrait, `fps` 24/25/30, `keep_clip_audio` true, `loudness` youtube (-14 LUFS, also right for Shorts/Reels/TikTok), broadcast (-23), none; `font`, `accent` for texts; `background`.

#### add_captions

Word-timed captions burned in, plus `.srt` / `.vtt` (for YouTube's caption upload) and the `.ass` file.

| Parameter | Default | Notes |
| --- | --- | --- |
| `video`, `library` | required | |
| `style` | `pop` | `pop` (Shorts: 2-4 big words, current word lights up), `karaoke` (line fills as sung: lyric videos), `clean` (two-line subtitles on a box), `boxed` |
| `lyrics` | none | exact words; timed against the audio so captions read as written |
| `parody_job` | none | a generate_parody_song job: its new lyrics with the exact line timing from the song analysis (for the song or a music video made from it) |
| `words_per_line` | 3 vertical / 4 landscape (pop), 7 karaoke, 12 clean | |
| `position` | `auto` | lower middle on vertical, bottom on landscape; or bottom, middle, top |
| `font`, `color`, `highlight`, `uppercase`, `language` | bold, white, `#f5b700`, pop/boxed, auto | |

Speech recognition is faster-whisper (`CAPTION_MODEL`, default `small`, downloads to /state/models on first use).

#### reformat_video

`format` vertical (default) / square / portrait / landscape; `fit` smart (default: the crop follows the main face), blur, center, fit; `platform` shorts / reels / tiktok / youtube (-14 LUFS, warns past the usual length) or none; `max_seconds`; `fps`.

#### check_text

`image` (or a video with `at_seconds`), `expected` (pieces separated by `|`). Reads the text with OCR and reports PASS/FAIL per piece. Read-only, answers at once.

**Recipes.**
- YouTube Short from a long video: `reformat_video(format "vertical", platform "shorts", max_seconds 60)`, then `add_captions(style "pop")`.
- Parody lyric video: `create_music_video` (or `generate_video` clips + `edit_video`) with the parody song, then `add_captions(style "karaoke", parody_job "<parody job_id>")`.
- Explainer by hand (or use create_explainer_video): `make_graphic` title/chart/steps (animate true), `generate_speech` narration, then `edit_video` with the graphics as clips, the narration as `audio` role voice, music role music, then `add_captions`.
- Thumbnail: `generate_image` the subject, then `make_graphic(template "thumbnail", image "<job>", image_mode "side", size "thumbnail")`.

### Whole videos: explainers and tutorials (server v5.6)

One call makes a finished, narrated video. The voice, pictures and music run on the GPU first; the job then moves to the CPU editing lane for graphics, assembly and captions, so the GPU takes the next job meanwhile. Typical time: a few minutes. Cloned voices and likenesses only of people who agreed.

#### create_explainer_video

Give exactly one of `topic`, `script` or `scenes`.

| Parameter | Default | Notes |
| --- | --- | --- |
| `library` | required | `game`, `personal` |
| `topic` | none | Strata writes the narration and plans the scenes. Put facts, names and numbers that must be right in `notes`; the LLM is told not to invent statistics, but check `script_txt` before publishing. |
| `script` | none | Your narration, word for word. Split into scenes at paragraphs and about 34 words; Strata only chooses each scene's visual. |
| `scenes` | none | Full control: `{"say", "visual": "graphic" | "image" | "media", ...}`. graphic: `template` (title, list, steps, stats, chart, timeline, comparison, quote, text, kinetic, code, end_card) + the make_graphic fields. image: `prompt` (no text in the picture) + optional `title` headline. media: `media` reference + optional `title`, `trim_start`, `keep_audio`. Any scene: `duration` (minimum seconds). |
| `title`, `notes` | none | |
| `length` | 60 | seconds, topic mode (15-600) |
| `tone` | friendly and clear | also picks the music style |
| `format` | landscape | `landscape`, `vertical`, `square`, `both` (16:9 + 9:16 from one job) |
| `visuals` | mixed | `mixed`, `graphics` (no AI pictures, fastest), `images` |
| `image_style` | chosen by the plan | one look for every picture |
| `voice` / `voice_description` / `delivery` / `engine` | designed narrator, voxcpm | a designed narrator speaks line 1, then every other line clones that take, so the voice stays the same |
| `music`, `music_volume` | auto, 0.25 | `auto`, `none`, a prompt, or an audio reference; ducked under the voice |
| `captions` | auto | auto = pop words on vertical, clean lines on 16:9; `pop`, `karaoke`, `clean`, `boxed`, `none` |
| `theme`, `font`, `accent` | dark, modern, `#f5b700` | slides and caption highlight |

Outputs: `mp4` (+ `vertical_mp4` with `both`), `srt`, `vtt`, `thumbnail_jpg` (16:9 / square), `script_txt`, `narration_flac`. The narration lines, pictures and `plan.json` stay in a `<name>_<id>_parts` folder next to the video, for re-edits with edit_video.

#### create_tutorial_video

| Parameter | Default | Notes |
| --- | --- | --- |
| `steps` | required | in order: `{"src", "say", "title", "highlight", "zoom", "shape", "spotlight", "trim_start", "trim_end", "duration"}` or just a reference string |
| `highlight` (per step) | none | `{"find": "Save", "label": "Click Save"}` finds the text on screen with OCR and boxes it; or `{"x", "y", "w", "h"}` as fractions (0-1) or pixels; up to 6 |
| `zoom` / `shape` / `spotlight` | true / box / true | zoom in to the boxes and their labels (max 2.4x) and back out; circle shape; dim the rest |
| `title`, `subtitle`, `intro` | none | title card, with `intro` narration over it |
| `outro`, `outro_subtitle`, `outro_say` | none | end card |
| `number_steps` | true | 1, 2, 3 on the step badges |
| `fit` | contain | contain = whole screen visible with a blurred fill; cover crops |
| `format`, voice fields, `music` (none), `music_volume` (0.18), `captions`, `font`, `accent` | | as above |

Screenshots last as long as their narration; recordings keep their own length when it is longer. Slides plus speaker notes work too: one step per slide image, `say` = the notes.

**Recipes.**
- One-minute explainer for YouTube and Shorts: `create_explainer_video(topic, notes, format "both")`.
- Narrate your own script with your cloned voice: `create_explainer_video(script, voice "victor", library "personal")`.
- Game feature video: `create_explainer_video(scenes [...] with media clips of gameplay, library "game")`.
- Software walkthrough: screenshots + `create_tutorial_video(steps [{src, say, highlight {find}}], title, outro)`.

### Parody and comedy kit (server v5.7)

#### create_parody_music_video

One call runs three jobs in order: `generate_parody_song`, then `create_music_video` on the finished song, then `add_captions` in karaoke style timed to every sung line. Each step is also listed as its own job, so a weak part can be redone alone (retry the song or the video, then run `add_captions` again). Cancelling the parent cancels the running step. Personal library; needs an `analyze_song` job first.

| Parameter | Default | Notes |
| --- | --- | --- |
| `analysis`, `voice`, `singer_image` | required | as in generate_parody_song / create_music_video |
| `lyrics`, `control`, `tune`, `pitch_shift`, `vocal_volume_db`, `word_check` | as generate_parody_song | |
| `section_start_seconds`, `section_end_seconds` | whole song | a ~30 s section is a quick test |
| `shots` / `concept` | performance + b-roll from the lyrics | shot times count from the start of the rendered song (a section starts at 0) |
| `style`, `resolution` | none, 720p | `720p_vertical` for Shorts/Reels; `480p` is faster |
| `captions`, `caption_position` | karaoke, auto | `pop`, `clean`, `boxed`, `none` |

Result: `mp4` (captioned), `srt`, `vtt`, `uncaptioned_mp4`, `song_flac`, `song_mp3`, `song_vocal_only_flac`.

#### convert_voice

Say a line yourself and get it back in a registered voice with your exact timing, pauses and delivery. Uses Chatterbox VC (MIT, so `game` is allowed) through the ComfyUI pack ComfyUI_Fill-ChatterBox, which must be installed in ComfyUI once.

| Parameter | Default | Notes |
| --- | --- | --- |
| `audio` | required | the recording: clean speech, 0.5 s to 10 minutes; long clips are cut at pauses and joined back on the original timing |
| `voice` | required | registered voice name or a 5-30 s clip of the target voice |
| `library` | required | `game` or `personal` |

Result: FLAC + MP3 + OGG, same length as the recording. For singing use `generate_parody_song` mode `cover`.

#### create_comic

AI-drawn panels with real lettering: speech, thought, shout and whisper bubbles, caption boxes and sound-effect words. As a page, and/or a motion comic where every bubble is voiced in its character's voice and pops in as it is spoken.

| Parameter | Default | Notes |
| --- | --- | --- |
| `panels` | required | 1-8: `{"scene", "bubbles": [{"who", "text", "kind", "at", "x", "y", "delivery"}] or ["Fox: line"], "caption", "sfx", "sfx_at", "sound", "characters", "duration"}`; up to 6 bubbles per panel (more is refused: split the talk and tell the user which lines moved); bubbles, sound effects and the caption never overlap |
| `characters` | none | `{"Fox": "description"}` or `{"Fox": {"image", "description", "voice", "voice_description"}}`; a reference picture keeps the character the same in every panel |
| `style` | bold comic ink, flat colours, halftone | one drawing style for every panel |
| `output` | page | `page`, `motion`, `both` |
| `page_size`, `rows`, `title` | square, auto, none | square 2160x2160, portrait 1800x2400, landscape 2400x1350, vertical 1350x2400; rows e.g. `[1, 2]` |
| `motion_size` | vertical | `vertical` (Shorts/Reels), `landscape`, `square` |
| `voices`, `narrate_captions`, `narrator_voice` / `narrator_description`, `engine` | true, true, designed, voxcpm | |
| `music`, `transition`, `accent` | none, slideleft, `#e8402a` | |

Result: `png` + `jpg` page, `mp4` motion comic. Panel pictures stay in the `_parts` folder.

Each panel picture is checked: drawn words, balloons and signs are painted out, and when the local LLM can see pictures, a character drawn twice is redrawn once and each bubble's tail is aimed at where its speaker actually is in the picture (bubbles keep off faces when there's room). A scene that describes a character twice is rewritten so each appears once; a duplicate that survives the redraw is painted out, and so is a figure that isn't in the cast. Each character without a picture gets a reference portrait first, and every panel is drawn from them (character_refs=false to skip); speakers missing from characters are added to the cast. Without a title, the page is titled from the script (title="" for none). If the vision model doesn't answer, the notes say so and media_status shows it. The notes say what was changed or what remains. Time: 1-2 minutes per panel, up to about 5 for a panel with signs, papers or several characters.

**Recipes.**
- Parody Short: `create_parody_music_video(..., resolution "720p_vertical", section_start_seconds, section_end_seconds)` for a 30-60 s hook.
- Comedy line in a friend's voice (with their OK): record it yourself, `convert_voice(audio, voice "friend")`.
- Comic Short: `create_comic(panels, characters with reference pictures, output "both", motion_size "vertical")`.
- Meme: `make_graphic(template "meme", image, text, footer)`. "Comes to life": `generate_video` with the picture as `image`.

### Libraries and characters (server v5.8)

**Libraries.** Every result is saved into a library, and each library has its own files, voices and saved characters. `game` (Animal Uprising, commercial) and `personal` (everything else, personal) are built in. More can be made in the console's Libraries page, each with a type:

| Type | Models allowed | Use for |
| --- | --- | --- |
| commercial | every model while `COMMERCIAL_LIMITS` is off (the default); with it on, only models whose licence allows commercial use | the game's proof-of-concept assets |
| personal | every model | personal projects, comedy, tests |
| household (v5.26) | every model, like personal | a separate shelf for the family: its own files, voices and characters |
| private | every model plus your own presets | console only (chat sees it only when switched on), optional PIN |

A private library with chat access switched on adds four tools: `private_image` and `private_video` (a picture or a clip from one of its presets) and `create_private_image` / `create_private_video` (the same with the library's planning step); their own help in the tool listing describes the options. LeVo songs and the parody tools always save into `personal`. After adding or deleting a library, press **test** on Media_Gen in Foundry Router so chat clients see the new list. Deleting a library keeps its files on disk unless "also delete its files" is ticked.

**Saved characters.** Made in the console's Characters page: a name, a picture (face visible, plain background works best), a description of the look, and a voice (a registered voice in the same library, or a voice description). Use the name in `create_comic` and `create_short_film` (`characters: ["Fox"]`) or `create_presenter_video` (`character: "Fox"`); the same face, outfit and voice come back every time. `list_voices` lists them.

### Characters and stories (server v5.8)

#### create_presenter_video

A talking host from one picture and a script: the script is spoken, cut at pauses into short segments with alternating medium and close-up framing, lip-synced with LTX-2.3, then captioned, with optional music. About 1 minute of rendering per 2-3 s of video at 720p (480p is about half).

| Parameter | Default | Notes |
| --- | --- | --- |
| `photo` or `character` | one required | a picture of the presenter, or a saved character with a picture. Only people who agreed |
| `script` or `audio` | one required | what they say, or a finished narration recording |
| `voice`, `voice_description`, `delivery`, `engine` | designed voice, voxcpm | as create_explainer_video; a saved character brings its own voice |
| `setting` | a bright modern studio | where they are |
| `angles` | true | alternate medium / close-up framing |
| `style` | none | a look for the shots |
| `resolution` | 720p | `720p_vertical`, `480p`, `480p_vertical`, `square` |
| `captions` | auto | `pop`, `clean`, `boxed`, `none` |
| `music` | none | `auto`, a prompt, or an audio reference |

Result: `mp4`, `srt`, `vtt`, `uncaptioned_mp4`, `narration_flac`. The lip-sync step is its own job (listed under "show steps").

#### create_short_film

A short film in one call. Give exactly one of: `story` (an idea; the local LLM writes the script), `script` (`NAME: line` for dialogue, `(action)` or plain lines for what happens) or `shots`. It makes a reference portrait for each character without a picture, voices every line, draws each shot's keyframe from the character references, lip-syncs shots with dialogue and animates the rest (LTX-2.3), adds sound effects and a score, and edits it together with subtitles. Roughly 1 minute per 2-3 s of film at 720p, plus voices and keyframes.

| Parameter | Default | Notes |
| --- | --- | --- |
| `story` / `script` / `shots` | one required | shots: `[{"scene", "characters", "speaker", "line", "delivery", "camera", "duration" (2-8 s), "sound"}]`, 1-30 shots |
| `characters` | from the script | saved names `["Fox"]`, or `{"Name": "description"}`, or `{"Name": {"image", "description", "voice", "voice_description"}}` |
| `title`, `length`, `tone`, `style` | none, 45 s, warm and funny, none | length is for a story idea (15-180 s); style is one look for every shot |
| `resolution` | 720p | `720p_vertical`, `480p` (half the time), `480p_vertical`, `square` |
| `music` | auto | `none`, a prompt, or an audio reference |
| `captions` | none | `clean`, `boxed`, `pop`; .srt/.vtt are always made |
| `engine` | voxcpm | `breeze` in personal libraries only |

Result: `mp4`, `srt`, `vtt`, `script_txt`; character portraits it made and every keyframe and clip stay in the `_parts` folder (save good portraits as characters to reuse them).

**Recipes.**
- Recurring cast: make each character once in the Characters page, then `create_short_film(script, characters ["Fox", "Badger"])` and `create_comic(..., characters ["Fox"])` keep them the same.
- Short with a host: `create_presenter_video(character "Fox", script, resolution "720p_vertical", captions "pop")`.
- Quick test: `resolution "480p"` and a 3-4 shot script before a full 720p run.

### Projects, brand kits and quality checks (server v5.11)

**Projects.** A project groups the results of a series (a Short, its thumbnail, its long version) inside one library. Make them in the console's Projects page. Once at least one exists, these tools take an optional `project`: create_explainer_video, create_tutorial_video, create_presenter_video, create_short_film, create_music_video, create_parody_music_video, create_comic, make_graphic, edit_video, generate_image and generate_video. With `project`, `library` can be left out (the project's library is used); a different library is refused. Press **test** on Media_Gen in Foundry Router after adding or removing a project.

**Brand kits.** A project can have a brand kit (console: Brand kits). It supplies settings the call leaves out (accent colour, title font, graphics theme, caption style and font), the caption colours of every burned-in caption, the logo on graphics, and on finished videos (the create_* tools and edit_video) a logo in a corner plus an intro and outro. The unbranded original is kept as `unbranded_mp4`; subtitle files are shifted by the intro's length.

**Quality checks.** When a job finishes, the server checks it before marking it done (a few seconds on the CPU lane):

| Result | Checks |
| --- | --- |
| Video | contact sheet of key frames (`contact_sheet`), format, loudness against the target, true peak, black stretches, frozen picture (AI-generated motion only), silent sound track |
| Audio | loudness of the master (for information), true peak, mostly silent |
| Picture | text read back with OCR: make_graphic's title, subtitle, text and items; for generate_image and edit_image, any text in quotes in the prompt |

`media_check_job` prints one `quality checks:` line (ok, or the problems). The console's job page shows each check and the contact sheet, with **Run again**.

**Uploading from code.** Besides the multipart form, `POST /upload` accepts JSON: `{"files": [{"name": "photo.png", "type": "image/png", "data": "<base64 or data: URL>"}]}` (up to 20 files, 64 MB per request). The answer is `{"uploads": [{"ref": "upload:...", "kind", "file", "sha256"}], "errors": [...]}`; the same file always gets the same reference.

### 3D models (server v5.20)

**generate_3d_model**(image, library, model="trellis2", detail="1024", game_faces=20000, texture=true, texture_size (1024 in the game library, else 2048), texture_model="auto" ("ultratex" / "hi3d"), ultratex_variant="int8", keep_detail=true, change_picture, shaded_render=false, seed, name)

**Characters from a concept sheet (5.38.0).** With `sheet` or `views`:

| Parameter | Default | What it does |
| --- | --- | --- |
| `shape_from` | "auto" | What decides the shape. "auto": characters are built from one anchor drawing (the side for four legs, the front for upright bodies) with Pixal3D on one picture; the other drawings only paint and check the model. Props (`sheet` + `object`) are built from every view. "anchor" / "views" force one or the other. Concept-sheet drawings disagree with each other, and built together they give doubled tails, legs and props. |
| `anchor_model` | "trellis2" | The one-picture shape model for the anchor. "trellis2" (default since 5.38.2): straight, symmetric bodies and a sound unseen side on the test builds. "pixal3d": follows the drawing's outline more literally, weaker on the side it cannot see. |
| `anchor_view` | "auto" | Which picture is the anchor: "auto" (side for four legs, front for upright), "front", "side", or "three_quarter" (5.38.1): FLUX 3 Klein draws one three-quarter view from every drawing of the sheet and the shape is built from that (`anchor_view_png`); it shows the face, the flank and the tail together. |
| `wings` | "auto" | A winged character whose front shows folded wings gets its front redrawn first with both wings spread (FLUX 3 Klein; the sheet's "wings spread" drawing is a reference when it has one), so the wings are built open and separate and can flap. "spread" always redraws, "as_drawn" never. The redraw comes back as `front_view_png`. Parts route (5.66.0): "auto" and "spread" draw `reference_png` with both wings spread, "as_drawn" as the drawings show them. |
| `refiner` | "auto" | "none": no refiner; the 1024 shape goes straight to the game mesh. Since 5.38.2 this is what "auto" picks for a character built from one drawing of a sheet: on the test builds the refiner's relief broke small parts (eyes inside a monocle into shards, brows welded onto glasses). Pass "hi3d" to refine anyway. "direct3d_native" (v5.45): Direct3D-V3 on ComfyUI's built-in nodes (0.48+), the same 512 -> 1024 (-> 1536) cascade from the front picture and the drawn side and back views, with no add-on to keep working across ComfyUI upgrades. Since 5.62.1 "auto" picks "direct3d_native" for a plain one-picture build when its 1.1 stages are installed (prefs `refiner_single`, else Hi3D): on the 2026-12-21 A/B it was sharper than Hi3D and quicker on the GPU. |
| `shape_views` | "auto" | TRELLIS.2 anchor only: more drawings that shape the model with the anchor. "auto" (default): front and back for a side anchor, the back for a front anchor, each only when it was checked against its mirror partner and agrees (when a pair disagrees, the drawing showing the extra part only paints and checks; a drawing with no partner is left out). Added drawings count half as much as the anchor and only over the first 60% of each stage's steps (5.38.6). ["none"]: the anchor alone. Named drawings ("front", "left", "right", "back", "side", "all") are used even when they disagree. ["agree"] (5.66.0, what the parts route uses): every drawing except one that disagrees with its partner; a tail that only the back drawing can show is no disagreement, and a four-legged animal always keeps its front drawing (5.66.1). The parts route asks for ["left"] for an upright character with a tail (5.66.2): front and side shape it, the back paints it. About one more model pass per drawing. |
| `sampling` | "standard" | 5.38.4: "standard" 12/20/12 steps (structure, shape, full-resolution shape) or "high" 50/50/25. |
| `shape_resolution` | 1024 | 5.38.4: 1024 or 1536 voxels for the shape (1536: more detail, more video memory, longer). |
| `clean_mesh` | true | The refined mesh is rebuilt as one watertight solid before the game mesh is cut: no loose shards, double shells or buried faces. "always": also for an unrefined shape (refiner "none"). |
| `texture_model` | "auto" | UltraTex now paints colour only (no metal map, matte material) from the front drawing plus every side and back drawing that matches the model; where no drawing given to it sees the surface, Hi3D's colours are used. |
| `anchor_image` | none | A three-quarter picture to build the shape from, used as given (not redrawn). |
| `image_view` | "auto" | One picture with turnaround: which side it shows (front, left, right, back); "auto" asks the vision model. |
| `side_view` | "auto" | Which way the side drawing faces ("faces_left" / "faces_right"); "auto" checks where the head points. |
| `skip_views` / `fix_views` / `keep_views` | none | Leave drawings out (`["back"]`), redraw one to agree with the others (`{"back": "the tail points straight back"}`, usually better than skipping), or protect drawings from `check_views`. |
| `check_views` | true | Before building, a back much wider than the front or a side drawn tipped is left out or redrawn. |
| `fix_pose` | true | A side drawn mid-stride is redrawn standing, so a four-legged animal doesn't get a leg at every crossing. |
| `part_check` | true | Named parts are placed in each drawing and checked; a part on the wrong side leaves that drawing out or redraws it. |
| `expected_legs` / `other_ground_contacts` / `expected_parts` | from the description | What the finished model must have; tails or wing tips touching the ground are never counted as legs. |
| `leg_retry` | true | Builds once more only for clearly too many or far too few legs, or a crumpled surface. |
| `qa` / `qa_votes` | true / false | 16 close renders checked by the vision model; `qa_votes` asks twice and keeps only problems seen both times. |
| `mv_fov` | 20 | The multi-view camera's field of view (the rig Pixal3D was trained with). |
| `paint_views` | true | The game model's colours are painted straight from the drawings, each drawing colouring only what it sees. |
| `drop_strays` | true | Small loose pieces under 3 % of the surface are deleted from the game model (the detailed .glb keeps them). |

Order of a build: read the sheet, redraw the anchor if needed (wings, a mid-stride side), shape, turn to face forward, leg and surface checks, at most one rebuild (too many legs, far too few, a crumpled surface, or, since 5.38.2, a part such as a tail that came out as a separate piece clear of the body: that one is rebuilt from the other drawing, which shows where the part joins), paint the kept build, strict review (eyes on head close-ups, single items on both flanks, invented decoration).

Paint clean-up (5.38.2), run after UltraTex on every build, each step reported in the job's notes when it changed something:
- white background that UltraTex baked onto the model through a gap in a drawing (the far leg seen between the near legs) is replaced by Hi3D's colours;
- a patch of fine detail on a surface that the drawings show plain (a vent, a label, a panel) is repainted plain;
- a model that is the same on both sides gets the side drawing, mirrored, as the reference for its other flank, so both flanks are painted alike (5.39.0: not when the description names a one-sided part such as a monocle, satchel or briefcase);
- colours are pulled back to the drawings' (5.38.1);
- the colour map is reduced per UV island and one-texel pale or dark rims along the seams are mended, so no lines show along texture seams.
- small marks painted where no drawing sees the surface (a logo-like squiggle on a cape's back) take the colour round them; long lines such as a trim, strong colour changes and patterns that run on into the seen surface stay (5.38.6);
- open glasses rims get a lens (5.38.5; 5.38.7: it shows the tint and the eyes painted behind it): where the front view shows an opening in a loop of thin geometry and the front drawing shows a solid, tinted lens there, a lens surface is added inside the rim (on `glb` and `glb_hi3d`); see-through glasses (an eye behind a monocle) stay open;
- a side or back drawing's paint is kept only where its view looks at the surface squarely (5.38.7); slanted surfaces take the shape model's own paint, which UltraTex's slanted views had decorated (a logo on a cape's back).

Result of a finished 3D job (5.66.0): `verdict` is "pass", "needs_review" or "fail", and `failed_checks` lists what was found as `{check, level, what}` (checks: `legs`, `surface`, `separate_part`, `shape`, `vision_review`, `outline`, `texture`, `texture_maps`, `drawing_left_out`, `drawn_view`, `reference_picture`, `prop_missing`, `flat`, `pieces`, `not_run`). `status` "done" only says the job ran: read `verdict` before using the model. 5.66.1: give `expected_parts` for what matters (tails, horns, ears, wings, held_props, worn). Each of those is looked for on its own, and one that cannot be found is a fail; a wrong count of an item you did not name is only needs_review and starts no second build.

A character picked from a sheet with `object` is built as a character when `expected_legs` is above 0 or `description` says who it is; without either it is built as a prop.

Build modes (5.42.0, `assembly`): `"merged"` (default) builds ONE model from the clean full-body reference picture with every item on and the views drawn from it, so the items are part of the mesh (no removal, props or placement: the dependable good-enough model); `"kit"` is the parts route below, with each item a separate named part for a human to fine-tune; `"both"` builds the kit and then the merged model as `glb_merged`.

Parts route, `assembly="kit"` (5.40.0, the default for a character from a sheet or views; `route="single"` for one mesh): FLUX Klein redraws the sheet as one clean modelling picture (A-pose front, or the left side on all fours, white background) with the items on, takes the hats, crowns, glasses, held objects, bags, pouches, canteens, bedrolls and bombs off it (checked by the vision model), draws the clean body from the other sides, builds the body from those, draws and builds each prop on its own (2000 triangles), builds the eyewear on the face, and attaches the props at named points (head top, face, neck, chest, back, waist, hands, flanks). Since 5.41.0 each prop is then checked against the reference picture and corrected, up to 5 tries: its outline in the picture (where the picture with items and the one without differ) is matched by moving and scaling the prop, it is moved to the side the picture shows it on, seated against the body, and the local vision model compares a render with the picture and corrects what the measurement can't see (nearer or further, turned). The notes give each prop's placement accuracy (95 % = within 5 % of the body's size of the drawing, within 10 % of its size) and the vision model's score; `parts_json` has them per prop under `check`. The `glb` holds the body and each prop as separate named meshes; `glb_body`, `glb_prop_*`, `parts_json` (attachment points, parent bones), `reference_png`, `body_png` and the view pictures come with it. Clothing that hugs the body stays on the body.

Part fixes (5.39.0), after the paint, on `glb` and `glb_hi3d`, each skipped when it finds nothing clearly wrong and reported in the notes when it acts:
- **eyes** the front drawing shows are repainted sharp from it, both or neither (not behind dark lenses, and not on the sides of a head, where a front view would paint a second eye); black button eyes count too, and when they were not repainted the notes say why (5.67.2);
- **eyewear** seen in the front drawing (glasses, sunglasses; half-moon reading glasses when the description names them) is rebuilt as a clean frame, lens sheets, bridge and level temple arms, and the model's own lumpy eyewear is deleted; a monocle the model has is kept. When lenses are built here, the lens caps above are skipped;
- a **tail** that came out wrong (a thin neck and a club the drawing lacks, lying on the ground where the drawing holds it clear, or swung to one side where the back drawing has it centred) is replaced by a tube swept along the side drawing's tail, with its rings painted; only when the old tail comes off cleanly (a tail fused to a prop is left alone). Needs a side drawing.
- a tail that is only a **stub** of the drawn one is covered by the drawn tail (5.66.3; since 5.67.1 also when it is long enough to pass for a tail), and a **ringed** tail whose paint has no rings, or only faint ones (5.67.2), gets the side drawing's; both only when the description names that tail (for rings: "ringed tail", "striped tail"). Rings go only on a part that covers the drawn tail (5.68.1);
- where two surfaces share one piece of the colour map, the one a drawing sees is repainted from it, and the notes say so (5.68.2);
- a four-legged animal's tail is shaped by the side drawing alone on the character route; the back drawing paints and checks it (5.68.1);
- a tail that is not as drawn and could not be changed is named in the notes, with the reason (5.67.1);
- `game_faces` keeps 5% (at most 1000 triangles) free for these parts on textured builds; a note says so if the parts still take the model over the budget.

`media_cancel_job` now cancels every step under a job (a 3D rebuild has steps of its own) and a cancelled build no longer goes on to paint.

`change_picture` (optional): an instruction that changes the picture first with FLUX 3 Klein (e.g. "exactly one tail, standing straight, arms slightly away from the body"); the model is built from the edited picture, which is kept as `picture_png`. The 3D models take no text, so this is how to correct what they would misread.

`shaded_render` (optional, default false): redraws the picture first as a shaded 3D-style render (three-quarter view, soft studio light, same design and colours). TRELLIS.2 reads depth from shading, so a flat cartoon, line art or pixel art comes out as an even-thickness relief without it. Works alone or with `change_picture`. Every finished model reports `depth_ratio` (thinnest / largest side of the game GLB); under 0.12 the job's warning says the model came out flat and suggests `shaded_render`.

One picture of a single object or character in, GLB files out. BiRefNet cuts the subject out; TRELLIS.2 (`model="trellis2"`, the all-rounder) or Pixal3D (`"pixal3d"`, follows the picture's camera more closely and needs MoGe) builds the coarse shape; two solid remeshes clean it; Hi3D 1.0 refines it in passes up to `detail` (512, 1024, or 1536, which has 8-17 million faces). The game version is decimated to `game_faces` triangles, UV-unwrapped, textured with colour, metal and roughness from TRELLIS.2's texture stage, and given a normal map and ambient occlusion baked from the Hi3D mesh (since v5.51 the AO is multiplied into the colour map at 0.6, `AO_IN_COLOUR`, because Roblox has no AO slot; the separate AO map is then left off). `game_faces=0` skips it and keeps only the detailed mesh; `texture=false` gives a grey model with the normal and AO maps.

Files: `glb` (the game version, or the detailed mesh when there is none) and `glb_detail`. Square pictures with one subject on a plain background work best. Typical time on the 4060 Ti: 10-25 minutes (not yet measured).

Setup: the Hi3D custom nodes (github.com/Aero-Ex/Aero-Ex-ComfyUI-Hi3D) in ComfyUI, and these files (the console's 3D form lists what is missing and downloads it):

| Folder | File | Size | From |
| --- | --- | --- | --- |
| diffusion_models | trellis_2_int8_convrot.safetensors (or trellis_2_bf16) | 5.3 GB | Comfy-Org/TRELLIS.2 |
| vae | trellis_2_shape_vae_bf16.safetensors | 1.1 GB | Comfy-Org/TRELLIS.2 |
| vae | trellis_2_texture_vae_bf16.safetensors | 1.0 GB | Comfy-Org/TRELLIS.2 |
| clip_vision | dino_v3_L_naf_fp32.safetensors | 1.2 GB | Comfy-Org/Pixal3D |
| checkpoints | hi3d_v1.safetensors (or hi3d_v1_int8, 4.3 GB) | 7.7 GB | Aero-Ex/ComfyUI-Hi3D |
| clip_vision | dinov2-large.safetensors | 1.2 GB | Aero-Ex/ComfyUI-Hi3D |
| clip_vision | clip-vit-large-patch14.safetensors | 1.7 GB | Aero-Ex/ComfyUI-Hi3D |
| background_removal | birefnet.safetensors | 0.4 GB | Comfy-Org/BiRefNet (already used by remove_background) |
| diffusion_models, geometry_estimation | pixal3d_int8_convrot.safetensors, moge_2_vitl_normal_fp16.safetensors | 5.6 + 0.7 GB | Pixal3D only |

Licences: TRELLIS.2, Pixal3D, MoGe and BiRefNet are MIT. Hi3D is under the Hi3D Open License v1.0: generated meshes can be used, edited and sold freely; the weights themselves carry its Acceptable Use Policy.

### 3D assemblies with moving parts (server v5.48)

`create_3d_assembly(prompt, library, image | model, plan?, category?, parts_engine?, complete_parts?, max_build?,
formats?, reuse_from?)` makes a model broken into named parts with working joints and one animation per motion, for any kind of
object (cars, trains, aircraft, engines, furniture, anatomy layers).

1. **Plan**: the prompt LLM reads the picture and the request and writes the part tree: each part's parent, its place
   in the object's box (shares of left-right, bottom-top, back-front, seen from the object), its source ("whole": cut
   from the model built from the picture; "build": hidden parts drawn and built on their own), its layer and its
   joint in words (hinge axis and edge, which way it opens and how far; slide; spin; detach with a stow place).
   Repeated parts (wheels, doors, pop-up lights) are instances. Saved as plan_json; edit it and pass it back as
   `plan=` to change anything without re-planning.
2. **Whole model**: generate_3d_model from the picture (single build, textured, 100k-triangle mesh to cut from).
3. **Orient**: elongated objects get their length front to back; a vision check on a side view puts the front at +Z.
   Scaled to the plan's real size in metres, on the ground.
4. **Parts**: with the Hunyuan3D-Part nodes, P3-SAM segments the model and X-Part rebuilds each part closed; parts
   are matched to the plan by place and coloured from the textured model. Without them, each part is cut out along its
   box with clean planar cuts (open underneath). Hidden parts: FLUX Klein draws the part alone from the picture,
   generate_3d_model builds it, it is fitted into its box (mirrored for the other side).
5. **Joints**: pivots from each part's own box and the plan's edge words; the rotation's sign is chosen so the part
   moves the way the plan says it opens; spin loops 360 degrees; detach lifts and stows; "Explode" for machines,
   engines and anatomy; "Open_All" when several things open.
6. **Assembly**: the rig service's Blender (rig_assembly.py) builds a pivot node per part with the hierarchy, one
   glTF animation per motion (NLA tracks), layers as extras; optionally FBX.
7. **Outputs**: glb, viewer_html (three.js: a button per motion, layer toggles, explode slider), closed_png /
   open_png / exploded_png, joints_json (pivots and axes in metres, glTF axes), plan_json.

Added in v5.48.5 and v5.49:
- P3-SAM and X-Part meshes are lined up with the model (axis order, sign and box fit) before matching.
- Side and roof parts whose region stops within 20% of the model's side or top are taken out to it.
- **Parts found by name** (v5.49, optional: WeVisOne-VL on ComfyUI 0.49, plus the rig service's `faceviews` job).
  Parts the segmentation didn't match are looked for by name ("the door of the car") on five views. Each view comes
  with a face-index picture drawn from the same camera, so the masks are voted back onto the model's faces. A face goes
  to a part when at least half the views that see it put it in that part's mask, within the plan's region grown by
  25%. Side words are left out of the query, and the plan's region decides which door is which.
- **Joint review** (v5.49): the model is drawn with every hinge open and the vision model is asked whether each part
  opens from the right edge. A part it says is wrong, with a clear edge to use instead, is hinged again there; an
  unclear answer is reported in the notes and the plan is kept. `joint_review=false` in the plan's params turns it off.
- **Repeated spinning parts** (wheels, gears) cut from the model use the most complete cut, copied and mirrored to the
  others.
- **Inner panels**: each part cut out by its box gets a dark panel just behind it on the body, so opening it shows a
  panel instead of a hole.
- The closed sheet is drawn from the exported GLB, after a check that the GLB matches its parts.

Changed in v5.50 (from the root-cause pass on the Corvette runs, claude/media-gen-assembly-root-causes-2026-12-16.md):
- **One surface.** A GLB keeps a vertex per UV island, so face-to-face steps saw a soup. The cutting now works on the
  faces joined across islands (pieces, holes, smoothing, panel normals), and the rig service joins the vertices before
  Decimate. The 5.49 body came out in 1,634 pieces with cracks between them (the speckle).
- **Clean part masks.**
  - Nine views: the five before, plus both sides, the front and the back.
  - Each view's vote is weighted by how squarely it sees the face.
  - Scores are smoothed over neighbouring faces, fading across folds sharper than 30 degrees.
  - Every part competes for each face (two parts of one name go by the nearer box).
  - Each part keeps the pieces of at least 15% of its largest piece, and holes under 25% of it are filled. P3-SAM's
    parts are cleaned the same way.
  - On the v8 Corvette's faces, the doors went from 11–27 pieces to 1, with half the ragged edge.
- **Measured.**
  - The notes give each cut's pieces and its open edge against a clean outline of its area ("cut check").
  - They list the delivered GLB part by part ("delivered").
  - Warnings flag ragged cuts, parts broken into loose pieces, and parts without texture or colour.
  - `debug_zip` holds the views, masks, face scores, segmentation and boxes, for replaying a run offline.
- **`reuse_from=<job id>`** reuses an earlier assembly's whole model, hidden parts, segmentation, picture, plan and
  seed (a plan given here wins), so a new try of the cutting and joints takes minutes.
- **Plans.**
  - plan_json no longer lists the backing panels, and a plan that does has them dropped.
  - Side-named repeats (WheelFL/FR/RL/RR) form a group, so they share the best cut.
- **Panels and hidden parts.**
  - A panel over a built part (the hood over the engine) goes below it as the bay's floor instead of hiding it.
  - Hidden parts are built at 512 voxels from the start.

Changed in v5.51 (name finder):
- Only side words are taken out of a part's name ("rear hatch" stays; "hatch" alone marked the roof). A part the name misses gets a second try from its look.
- Votes are counted per part, from views whose mask covers at most 60% of the object and touches the part's box. Mirror pairs reach the middle, and a found piece may run past a misplaced box when it starts inside it.
- After the P3-SAM / X-Part cut the pack's worker releases its models (it kept 7.1 GB on the card).

### New in v5.64 and v5.65

**relight_image**(image, library, light="studio", direction?, model="qwen"|"klein", seed?, name?)
The same subject and scene under another light: studio, golden_hour, blue_hour, overcast, hard_sun, moonlight, candle,
neon, rim, dramatic, fire, or your own words; direction left, right, above, below, behind or front. The light's source
stays outside the picture.

**generate_video**(..., multi_shot=["shot one", "shot two", ...])
Several shots in one LTX-2.5 clip: the model cuts inside one generation and keeps the people and the place. `prompt`
says who and where; each entry says what one shot shows. About 3.3 s per shot.

**generate_texture**(..., maps="auto"|"learned"|"derived")
"learned" reads base colour, normal, height, roughness and occlusion from the picture with Comfy Tatami (30 GB);
"derived" computes them from the picture as before; "auto" uses Tatami when it is installed.

**remove_video_background**(video, library, output="webm"|"prores"|"green"|"matte", colour="00B140", smooth=true,
seconds?, keep_audio=true, name?)
The subject of a clip on a transparent background (WebM with alpha or ProRes 4444), on a plain colour, or as the matte
alone. Up to 2 minutes. The matte is always delivered too (`matte_mp4`).

**split_image_layers**(image, library, layers=4, prompt?, size=640|1024, quality="standard"|"best", seed?, name?)
One picture into 2-8 transparent PNG layers that stack back into it (Qwen-Image-Layered). Files: `png` (layer 1),
`layer2_png`, ...

**find_beats**(audio, library, click_preview=true, name?)
Beat and downbeat times, tempo and beats in a bar (Beat This!). Files: `json`, and `mp3` (the song with a click on
every beat). Needs the singer service.

**isolate_voice**(audio, library, keep="main"|"everyone"|"singing", name?)
A recording or a video's sound split into `voice` and `rest` (flac + mp3 each) at 48 kHz. Up to 15 minutes; runs on
the CPU. Needs the singer service.

**generate_dance_video**(..., engine="auto"|"copy"|"dancer", copier="auto"|"animate2"|"scail2", plan="auto"|"quick"|"careful")
Since 5.65.1 a music-only dance copies an LTX reference dance onto the person (`engine="auto"` and `"copy"`); Wan
Dancer runs only with `engine="dancer"` (on this server it has only produced a sway). `copier="scail2"` copies with
SCAIL-2 instead of Wan Animate 2 (one dancer; 19 GB): closer to the clip and quicker in the one comparison so far.
`plan="careful"` is the full-step plan (Wan Dancer 25 steps, SCAIL-2 40 steps); "auto" is the quick plan.

**create_clone_music_video**(..., beat_cuts=true)
Cuts between shots are moved onto the song's beat (downbeats within 0.6 s; cuts where singing starts or stops at
most 0.25 s). Needs the singer service; without it the plan is unchanged.

### New in v5.51

- `generate_bgm(quality="high")`: Stable Audio 3 Medium Base, the undistilled model, at 50 steps and cfg 7. Several
  times slower, with richer arrangements. `"standard"` is the distilled Medium; `"auto"` follows the server default.
- `segment_image(engine="sam3")`: SAM 3.1 cuts out what a short noun phrase names, with crisp object edges.
  `"wevisone"` understands longer descriptions; `"auto"` follows the server default.
- Direct3D-V3 1.1 on the built-in refiner (`refiner="direct3d_native"`): its stage files are used once installed.
- Server settings (5.67.0; `GET /api/settings`, `POST /api/settings {"changes": {"MAX_QUEUE": "30"}}`, `null` goes back to the
  YAML): every setting that changes without a restart, all or nothing. `POST /api/settings/llm/models` and `/api/settings/llm/test`
  list and try language models at an address that is not saved yet. Secrets are write-only.
- Server defaults (`GET/POST /api/prefs`): `bgm_quality` (standard/high), `segment_engine` (wevisone/sam3),
  `d3d_version` (1.0/1.1) and `refiner_auto` (direct3d/direct3d_native, the refiner "auto" picks for several views), `refiner_single` (direct3d_native/hi3d, the one for a single picture, 5.62.1) and `d3d_precision` (int8/bf16, the Direct3D-V3 1.1 stage files).
- Consent flags default to true. The model trash is emptied after `TRASH_KEEP_DAYS` (7).

### New in v5.49 (ComfyUI 0.49)

- `generate_music(engine="ace_flash")`: ACE-Music V1 Flash. It writes an ABC score and a plan (bpm, key, metre,
  language), then the song: up to 600 s, 48 kHz stereo, 30 languages. Put style, tempo, key and vocal type in the
  caption.
- `remove_background(engine="rmbg3")`: RMBG 3.0, a soft alpha matte. Hair, fur, glass and veils stay partly
  see-through; BiRefNet v2 stays the fast default.
- `segment_image(image, query, library)`: WeVisOne-VL cuts out what the query names, giving a cut-out PNG and a mask PNG.
- `remove_object_from_video(video, object, library, start_seconds?, size?, strength?, keep_audio?)`: LTX-2.3 with the
  Obscura Remova IC-LoRA repaints about 4.8 s of the clip without the object. The prompt follows the LoRA card:
  "Remove the {object} from the foreground."
- `retake_video(video, start_seconds, end_seconds, prompt, library, mode?)` (5.56): redo one stretch of a clip and
  keep the rest exactly (LTX-2.5 distilled + the JoyLTX Retake node, all local). mode: video_and_audio (default),
  video_only (keeps the sound and timing), audio_only (keeps the picture). Clips are cut to 20 s at most and
  re-encoded with sides in multiples of 32 and 8k+1 frames; a silent track is added when there is none.
- `generate_video(engine="longcat")` (5.56): LongCat-Video-Avatar 1.6, one photo and speech into a talking video that
  holds the face and lip-sync past 10 minutes (480p, 480p_vertical, square; 720p requests render at 480p). Left at its
  default, duration_seconds takes the whole speech. 5.57.1: W6A8 build (W4A8 if that is the only one installed;
  LONGCAT_VARIANT forces one); on the 4060 Ti about 5-6 minutes per 3.7 s of speech.
- `create_presenter_video(video_engine?)` (5.56): auto (default) uses one continuous LongCat take at the best quality
  level when LongCat is installed, upscaled 2x for 720p; "shots" keeps the cut-at-pauses LTX-2.3 shots with
  alternating framing; "longcat" forces LongCat.
- Transcripts:
  - `register_voice` transcripts come from Qwen3-ASR 1.7B when it is installed.
  - `transcribe_media` adds `accurate_txt` (the Qwen3-ASR words) beside the faster-whisper timings.
  - Speech jobs get a words check: each line is transcribed in the same run, and a take whose words differ by more
    than 35% from the script gets a warning. `WORDS_WER_WARN` sets the limit; `ASR_ENGINE=whisper` turns Qwen3-ASR off.
- Clean-up:
  - BiRefNet v1 and the UltraTex metal/rough LoRA are out of the catalog (the Models page lists the files as unused,
    to move to the trash).
  - LATO.2 is no longer installed by default (`LATO2=1` installs it).

### 3D quality options (server v5.47)

Taken from PixelArtistry's local character pipeline (concept to playable character on a 16 GB card, 2026-12) and
checked against Media_Gen's own build. New generate_3d_model options:

| Option | Default | What it does |
| --- | --- | --- |
| `game_mesh` | "auto" | "lato2": LATO.2 rebuilds the game surface with artist-like topology (200-5000 vertices, about 2 triangles each, so at most about 10,000 triangles); the detailed mesh's relief goes into the normal map. "decimate": the default route. "auto" decimates. In the 5.47 GPU tests (King and Bear at 20k, a wrench at 8k) decimation looked as good or better every time: at 20k LATO.2 stopped near 8-10k faces and left loose pieces (King 161, Bear 64) and a smeared monocle, and on the 8k wrench it gave 250 UV islands against 33. Use "lato2" to try it on a model of your own. A LATO.2 failure is redone by decimation. |
| `unwrap_method` | "pec" | "adaptive": the CPU charting, can give fewer, larger UV islands. |
| `clay` | "auto" | When a refiner runs, FLUX Klein first redraws the picture as a grey clay render and the refiner reads that (ComfyUI's Direct3D-V3: "clay renders or normal maps give the most surface detail"). "shape": the shape model reads it too; colours still come from the colour picture. Not used when its outline moved (match under 0.85). |
| `refine_strength` | 1.0 | Direct3D-V3 built-in: under 1 starts from the coarse mesh's own SDF and adds detail without regenerating the shape (keeps eyes and glasses). |
| `d3d_guidance` | "auto" | Direct3D-V3 built-in. "auto": on 1.1 "override", the 1.1 recipe (15 lcm steps, cfg 1 with CFGOverride 4 over 10-90 % of each stage); on 1.0 "fdg". "fdg": frequency-decoupled guidance (fine relief at 9 on 1.0, 5.5 on 1.1; needs the 5.47 ComfyUI-MediaGen node). "apg", "cfg" also. (5.62.0) |
| `clean_resolution` | "auto" | "auto": a Direct3D-V3 build is cleaned up at its own detail (1024 or 1536) so the refined relief reaches the bakes (a 1536 clean-up feeds a 2M-face bake copy, and falls back to 1024 if the card runs out of memory); other builds at 512. 512, 1024 or 1536 to choose. (5.62.0) |
| `ultratex_pass2` | false | UltraTex's second pass from four 45-degree cameras (denoise 0.6), replacing only texels the first six views saw at a slant. |

Every game model's maps and UVs are now read back (`bakecheck.py`): a black or white AO map, a flipped, scrambled or
noisy normal map, a flat or empty colour map, overlapping islands; plus island count, texture use and stretch. A broken
normal or AO map is taken off the material and the notes say so. check_3d_model reports the same for any GLB.

rig_3d_model:
- `method="skintokens"`: SkinTokens (VAST, MIT) predicts skeleton and skin weights in one pass (Mixamo names for
  upright bodies), then the rig service's Blender clean-up and optional R15 conversion. About a minute.
- `custom_clips`: up to 8 clips described in words (or given as keyframe specs) on the template skeletons; the prompt
  LLM writes the keyframes, Blender bakes them with the feet held by IK, and foot slide is reported per clip.

Setup: `comfyui/addons/install.sh` now also installs ComfyUI-LATO2 (its own Python environment and 4.5 GB of weights;
off by default since v5.49; `LATO2=1` installs it) and ComfyUI-SkinTokens (`SKINTOKENS=0` skips it), and the updated ComfyUI-MediaGen pack
(MediaGenD3DGuidance). The SkinTokens checkpoint (0.7 GB) is on the Models page. Rebuild media-rig as well (the
"finish" and "clips" jobs).

### 3D: check, preview, convert and rig (server v5.24)

Four tools for any 3D model: a `generate_3d_model` job_id (its game `.glb`), an `upload:` (.glb, .fbx, .obj or .stl), a `/files/` link or a URL. A `rig_3d_model` job_id gives its rigged `.glb`; `<job_id>#1` picks the job's second model file (the `.fbx`).

**check_3d_model**(model, library, print_size_mm, name): CPU, seconds. Triangles per mesh, vertices, separate parts, holes (open edges, counted after merging the vertices that UV seams split) and non-manifold edges, size, texture sizes, skeleton, bone influences and animations, plus a thumbnail and a `report_json`. Two verdicts:
- *Game / Roblox*: 20,000 triangles per mesh, maps used at up to 1024 px, at most 4 bone influences per vertex, and the height in studs (1 stud = 0.28 m; if the units look like centimetres it says so).
- *3D printing*: closed (watertight), consistent face directions, no non-manifold edges; with `print_size_mm`, the printed size and volume.
- *Creature checks* (optional): `expected_legs` (legs that reach the ground; 0 for an object such as a chest or a sign, which is then not checked for a head, eyes or legs unless its drawing has a head), `expected_parts` (e.g. `{"tails": 1, "horns": 2}`), `other_ground_contacts` (a tail tip or wing tips that touch the ground and aren't legs) and `qa_votes` (ask the vision check twice and keep only problems seen both times).

**preview_3d_model**(model, library, seconds=6, size=720, elevation=72, background="#2b3038", name): CPU. One full turn as an MP4 (24 fps) and a three-quarter `preview_png`, drawn by headless Chromium with model-viewer on software WebGL, so the GPU stays free. About 1 s per frame at 720 px. STL files are stood up (Z-up to Y-up) first.

**convert_3d_model**(model, library, formats, stl_scale=1, remesh="none", remesh_triangles=10000, bake_size=1024, name): `"stl"` (3D printing, colours dropped, stood Z-up for slicers), `"obj"` (zipped with its .mtl and textures), `"glb"`, and `"fbx"` (Roblox Studio's 3D Importer, Unity, Blender; textures embedded). FBX in or out uses Blender in the rig service. `stl_scale=1000` turns metres into millimetres. `remesh="quad"` makes a game copy with an even, all-quad mesh and a newly baked texture (Blender, rig service); `remesh_triangles` (default 10000, Roblox allows 20000 per MeshPart) and `bake_size` (512-4096, default 1024) set its size.

**build_vehicle**(model, library, length, front_axle, rear_axle, wheel_radius, wheel_width, cut_arches, symmetrize, flip, rim_color, tyre_color, spokes, formats, name): Blender in the rig service, about a minute, no GPU. Turns a car, kart, truck or buggy model into a Roblox vehicle: scaled to `length` studs and stood on the ground, axles found from the side profile (wheel contacts, or empty wheel arches on a body built without wheels), a clean arch cut for each wheel, and four procedural wheels (tyre, rim with spokes, hub) as their own parts with pivots at the hubs (Body, Wheel_FL, Wheel_FR, Wheel_RL, Wheel_RR). Gives .glb and .fbx, CarSetup.lua (a Script that builds springs, steering and drive from a VehicleSeat; tunable with Model attributes), a thumbnail and a JSON report. Best input: generate_3d_model with `fix_views={"all": "remove the four wheels; leave empty, dark wheel arches"}`. The axle and wheel settings override what it finds.

**rig_3d_model**(model, library, method="auto", body_type="auto", clips, seed, formats=["fbx","glb"], skeleton="auto", name).

*Template skeletons (5.38.0, the default for animals; CPU, about a minute).* One fixed skeleton per body type
(`quadruped`, `biped`, `bird`, `bat`), fitted to the model from its shape, so every model of a type has the same bone
names and hierarchy: `Root > Hips > Spine > Chest > Neck > Head`; legs `FrontLeft/FrontRight/HindLeft/HindRight` (or
`Left/Right`) + `UpperLeg, LowerLeg, Foot`; arms `UpperArm, LowerArm, Hand`; wings `WingUpper, WingLower, WingTip`;
`Tail1-4` and `LeftEar/RightEar` when the model has them (18-24 bones). Skin weights are measured through the solid
model, with limbs gated so a leg does not drag its neighbour and a wing does not drag the flank; 4 influences, no
weights on Root. Clips at 30 fps, baked per frame, loops closed: four legs and upright bodies `idle, walk, run,
attack, hit, death`; birds and bats `idle, walk (a hop), flap, glide, takeoff, attack, death`. Walk and run plant the
feet with IK; the flap leads with the upper wing and lags the lower wing and tip. Files: `<name>_rigged.glb/.fbx` with
every clip, and `<name>__<clip>.glb/.fbx` with one clip each (Roblox imports one animation per file). `body_type`
"auto" takes the type from the build's description when `model` is a `generate_3d_model` job, else from the shape.
The fit also checks the model and puts faults in the job's warning: wings folded, tucked or fused to the body (no
flap), the wrong number of legs, legs touching, a mid-stride pose. Those are faults of the model: rebuild it (wings
spread, standing), rigging it again gives the same answer. Known limits: no jaw bone; a cape or coat that touches a
limb is dragged by it; horns in a mirrored pair get ear bones; run is a trot; not yet tried in Roblox Studio.

*UniRig* (`method="unirig"`, or `skeleton="r15"`): GPU, a few minutes. In the `media-rig` container:
1. A model that already has a skeleton, an STL or an FBX goes through Blender first (old bones and animations removed, GLB out).
2. UniRig (MIT, VAST-AI-Research) reads the mesh, predicts a skeleton (its articulation model, any creature or object), then the skin weights, and merges both onto the original textured model.
3. Blender makes it game-ready: at most 4 bone influences per vertex (re-normalised), animations dropped, the rig lifted out of any empty parent node, rotation and scale applied (bones at scale 1, rotation 0) and the rig at the origin; then the rigged `.glb` and `.fbx` (no leaf bones, textures embedded).
4. A skeleton-fit check: the share of joints inside the model's bounds. Under 85 % the job warns and suggests another seed.

Files: `rigged_glb`, `rigged_fbx`, `rig_json` (bones, meshes, triangles, influences, fit) and a thumbnail. In Roblox Studio, import the `.fbx` with the 3D Importer: it arrives as a skinned MeshPart with Bone instances (a custom rig, not R15) to animate in the Animation Editor. Another `seed` gives another skeleton when a limb or the tail is missing. The first rig job downloads UniRig's models (about 2 GB, from Hugging Face `VAST-AI/UniRig`) into `/rig/hf-cache`.

Setup: build `rig/` as `foundry/rig:local` (Python 3.11, torch 2.5.1 + CUDA 12.4, flash-attn, spconv, bpy 4.2; a large image, mostly PyTorch), add the `rig` service from `compose/media-gen.example.yaml`, and set `RIG_URL=http://rig:8198` and `RIG_DIR=/rig` on `media-mcp` with the same data folder mounted at /rig in both (keep it apart from the `rig/` source folder, for example `media-gen/rig-data`). Without it, rig_3d_model and FBX are refused with a clear message and the other three tools still work. `media_status` reports whether the rig service answers and whether its models are downloaded.

Licences: UniRig code and weights MIT; Blender (bpy) GPL, used as a separate program, so its output files are yours; model-viewer Apache-2.0; trimesh MIT.

### 3D printing in up to 4 colours (server v5.69)

Made for the Snapmaker U1 (four filaments, 270 mm cube). How it works, the limits and where the numbers come from: [3d-printing.md](3d-printing.md).
Nothing is ever sent to the printer: the job returns a project to open in Snapmaker Orca.

**create_3d_print**(library, prompt, words, image, drawing, filaments, width, depth, height, dimensions, units, size_mm, size_of="auto", kind="auto",
base="auto", supports="auto", support_style="auto", support_use="auto", support_angle, material, mix="auto", nozzle=0.4, quality="standard", layer_mm,
strength="normal", infill, walls, infill_pattern, brim="auto", ironing=false, fuzzy_skin=false, copies=1, split="auto", orient="keep", simplify=true, review=true, compare=true, design, seed, name).
- `prompt` what to make; `words` the text that must be on it, spelled exactly; `image` a reference picture or a logo.
- `kind`: `"shape"` (exact parts, lettering, traced logos; the CPU lane, 2-10 minutes with the prompt LLM), `"figure"` (drawn in plain colours,
  built with generate_3d_model, made solid; 20-60 minutes), `"auto"` (the LLM decides) `"fit_test"` (five holes and a pin: how much
  room parts need on this printer) or `"color_chart"` (a numbered block for every filament and every colour they can be mixed to).
- `mix` (5.71): colours made from the filaments by thin layers in turns. `"auto"`: where the object needs a colour no filament has; `"off"`: never. They need layers of about
  0.1 mm, so a print takes about twice as long, and they show on upright sides only.
- `filaments`: up to 4 spools in the order they are loaded, by colour and kind: `["red", "white PETG", "#1A1A1A", "dissolvable support"]`. One of
  them can be the support: "dissolvable support" or "PVA", "BVOH", "support for PLA", "white PETG for supports". Left out: what the prompt says ("3
  colours and dissolvable support"), else Settings, 3D printing, else colours that suit.
- Sizes: `width`, `depth`, `height` as `90`, `"90 mm"` or `"3 1/2 in"`; `dimensions` for the others in words ("hole 5 mm, 12 mm from the left edge");
  `drawing` for a picture of a drawing or sketch with sizes on it (read twice; what only one reading found is named). Each size is measured on the
  finished design; one that is off goes back to the LLM. A sculpted figure keeps its proportions and is scaled to fit.
- `supports`: `"auto"`, `"none"`, `"everywhere"`, `"plate_only"`. `support_use`: `"all"` (everything from the support filament; what auto does with one that
  dissolves) or `"interface"` (only where it touches the print). The sliced file is read back: a place that hangs without a support under it has
  the print sliced again with other supports, and is a warning if it stays.
- `review`: the complete check before the print is handed over. The vision model (Settings, Language model; the local one or whatever Foundry-Router serves)
  inspects the print from 16 sides and four close-ups, four large pictures at a time, for holes, broken, missing or floating parts, colours and words. Each fault is
  asked again on its own picture before it counts. A design is repaired and inspected again (twice at most); a sculpture with a serious fault is made once
  more. Then it looks at the sliced print with its supports. The first note and `print3d.ready` are the verdict: ready, not ready (with the reasons), or not
  fully checked.
- `compare` (5.72, default true): the finished print is also sliced in 1, 2, 3 and 4 plain colours. `print3d.options` and the notes give for each the time, the grams of every
  filament, the waste for filament changes and the number of changes; each has its own .3mf and picture. Mixed colours are the last row. A figure needs a few minutes more for it.
- `quality` sets the layer height (0.7, 0.5 or 0.3 of the nozzle), `strength` infill and walls; `layer_mm`, `infill`, `walls` win over them.
- Ready-made parts, asked for in the prompt or written in a design: `qr`, `relief` (also a lithophane; takes `image`), `thread`, `gear`, `gridfinity`,
  `hole` (screws, inserts, nuts). A QR code is read back before it is used.
- `split`: what is larger than the plate is cut into at most 12 pieces with pin holes, up to 800 mm (`"off"`: refused). `orient="best"` lays the print on
  the side that needs the fewest supports.
- `design`: a design as an earlier job returned it (`print3d.design`); built as given, without the LLM.

**edit_3d_print**(model, library, change, words, paint, mix, filaments, the same sizes and print settings, image, drawing, review, compare, seed, name). `model` is the job_id of an
earlier print (its design is changed and built again) or any .3mf, .stl, .glb or .obj. What is left out (`"keep"`) stays as the earlier job had it.
Filaments, one size or print settings alone need no LLM. `paint` (5.71) colours a model that has no colours, or anew: "woodland camouflage uniform, gun metal rifle, tan boots"; its form stays.

**check_3d_print**(model, library, filaments, width, depth, height, size_mm, size_of, the same print settings, review, compare, name). Measures, test-slices and looks; changes
nothing.

**set_3d_print_filaments**(filaments, slot, owned=false). Remembers what is loaded in the printer, for every later print and every chat, until it is told otherwise: `["red", "white",
"black", "yellow"]`, or with a kind (`"black PETG"`, `"dissolvable support"`). `slot` 1-4 exchanges only that one; an empty list forgets them. It is the same setting as
"Filaments loaded in the printer" on the Settings page.

With `owned=true` (5.71) the list is everything the user has, up to 40 spools, not what is in the printer: each print that names no filaments picks the four that suit it best.

**suggest_3d_print_colors**(filaments, wanted, model) (5.71). Read only: which colours a set of filaments can make, and which four to load for the colours an object should have (`wanted`),
for those of a coloured model, or for the most colours. Says for each wanted colour how near it comes.

**get_3d_print_guide**(). Read only: what to ask the user, what makes a print work, and which filaments, slicer and vision model are set right now.

The job's page in the console shows the print in 3D; any .3mf, .stl, .obj or .glb can be opened there.

Files: `print_3mf` (parts, a filament for every part or triangle, the printer's settings), `glb` (the colours), `stl`, `preview_png`, `angles_png`, `supports_png`
and `supports_glb` (the supports as sliced), `sizes_png` (three views with the measured sizes), `report_json` (design, measurements, supports, slice result, the
vision model's verdict); a print in pieces has `piece2_3mf`, `piece3_3mf` ..., `pins_3mf`, `pieces_glb` and `pieces_png` (moved apart);
a figure also has `sculpt_glb` and `picture_png`, which a later change starts from.

Setup: `bash deploy.sh mcp slicer`, then set Settings, Addresses of the other services, Slicer to `http://slicer:8196`. Without it prints are made, but
without the printer's settings and a test slice, and the notes say so. Licences: Snapmaker Orca AGPL-3.0, used unchanged as a separate program;
manifold3d Apache-2.0; fontTools MIT; scikit-image BSD.

### Game assets (server v5.25)

All five are GPU-lane jobs that run several ComfyUI prompts in a row; each finished step is remembered, so a restart of media-mcp resumes the job where it was.

**generate_texture**(prompt, library, material="auto", size=1024, normal_strength=1, repair=true, seed, name). About 2-3 minutes.
1. FLUX 3 Klein draws the surface with a texture prompt (flat, top-down, even light, filling every edge). Since v5.51 it draws with ComfyUI 0.49's Seamless Tiling on the model and its VAE, so the picture already wraps; when its wrap matches (within 1.5x of its own pixel-to-pixel change), steps 2 and 3 are skipped.
2. Offset and cut (CPU, when the picture does not wrap yet): the picture is shifted by half its width so its edges meet in the middle; inside a band there, two minimum-error paths (dynamic programming over the colour difference, Efros & Freeman) decide which copy to keep, so the cut runs where the copies agree. Then the same top to bottom, with the horizontal cut starting and ending on one row so it wraps too. The result tiles both ways; only the cut lines are new.
3. Repair (repair=true): Klein repaints only the cut lines, through a soft mask (SetLatentNoiseMask + DifferentialDiffusion, denoise 0.55). The repaint is colour-matched to its surroundings and blended in only inside the mask, which fades out near the edges, so the wrap stays exact.
4. Maps (CPU, all wrap-aware so they tile too): colour (slow light gradients removed), height (band-pass luminance), normal (OpenGL / Y+, what Roblox SurfaceAppearance and MaterialVariant accept), roughness (material base plus detail and cavities), metalness (metal family only), AO. Plus a 3x3 tiled preview, a lit material ball (`material_glb` and `preview_png`) and a zip of the maps.
5. The seam check in the notes compares the jump across the edges with the texture's own pixel-to-pixel change (1.0 = invisible).

material sets roughness and metalness: stone, brick, wood, metal, fabric, ground, grass, organic, plastic, tiles, ice, other; "auto" reads it from the prompt. For Roblox: Material Manager → MaterialVariant (ColorMap, NormalMap, RoughnessMap, MetalnessMap, StudsPerTile), or a SurfaceAppearance.

**generate_icon_set**(items, library, style, style_image, size=256, transparent=true, seed, name). About 1 minute per icon. One Klein picture per item with one shared style text and seed (or Klein edit copying the style of `style_image`), BiRefNet cut-outs, each cropped to the subject and fitted centred in a square cell, then packed row by row into atlases of at most 1024 px (Roblox's upload size). Files: `atlas_png` (or `atlas1_png`, `atlas2_png`...), `atlas_json` (name, sheet, x, y, w, h per icon), `atlas_lua` (a ModuleScript: paste the uploaded asset ids into `sheets`, then `Atlas.apply(imageLabel, "iron_sword")`), `icons_zip` (each icon alone).

**generate_sprite_sheet**(poses, library, character, prompt, layout="grid", cell=256, fps=8, seed, name). About 1 minute per pose. Without `character`, Klein first draws one from `prompt` (side view, full body). Each pose is a Klein edit of the character picture ("same design, colours, proportions, camera and size"), cut out. All frames get one scale (the largest pose fills its cell) and stand on one baseline, centred. Layouts: grid, strip, flipbook (2x2 or 4x4 for ParticleEmitter.FlipbookLayout; the poses loop to fill every cell). Files: `sheet_png`, `sheet_json` (frame rectangles), `preview_gif`, `frames_zip`, and `character_png` when it was drawn. Separate drawings vary a little from frame to frame: good for pose sets (idle, jump, attack, hurt), not for smooth walk cycles.

**create_character_sheet**(image, library, views=["front","right","back","left"], engine="auto", framing="full", title, seed, name). About 1-2 minutes per view.
- engine qwen: Qwen-Image-Edit 2511 int8 with the Multiple-Angles LoRA (fal, Apache-2.0; prompt `<sks> <azimuth> eye-level shot <medium shot|close-up>`, 8 azimuths) and the Lightning 4-step LoRA (lightx2v, Apache-2.0): ComfyUI's `template_qwen_multiangle`. Files about 31 GB (the 20 GB model streams over the card's PCIe link, so expect a minute or two per view).
- engine klein: FLUX 3 Klein edit with a turn-around instruction per view; less reliable at turning the camera. "auto" uses Qwen once its files are installed.
- Files: `sheet_png` (labelled, white), one PNG per view (`front_png`, `right_png`...), `views_zip`. `<job_id>#1` is the front view (the sheet is #0), a clean input for generate_3d_model.

**upscale_video**(video, library, scale=2, target, max_seconds, engine="auto", seed, name). engine "auto" uses RelayVSR when ComfyUI has its nodes and its files are installed, else SeedVR2; "seedvr2" or "relayvsr" force one. *RelayVSR* (Comfy-Org/RelayVSR, Apache-2.0; v5.27): one step, a Wan-based model paints every 15th frame and the Flash decoder carries it to all frames, much quicker than SeedVR2. Its factor is fixed by the checkpoint pair (`relayvsr_x2_lightx2v_int8_convrot` + `relayvsr_flash_vae_x2_fp32`, or the x4 pair, about 5.3 GB each pair); a target between is reached by sizing each part first (e.g. 720p to 1080p: scaled to 540p, then 2x). It needs a ComfyUI that has the `RelayVSRConditioning` and `VSRDecode` core nodes (0.46.3 has them, 0.42 does not); forcing it on an older ComfyUI is refused with that message. *SeedVR2*: SeedVR2 3B int8 (ComfyUI's `utility_seedvr2_3b_int8_upscale_video`) with temporal chunking on ("auto": the largest chunk that fits free VRAM, 2 latent frames crossfaded). media-mcp cuts the video into parts of at most about 240 frames at 1080p equivalent (decoded frames sit in system RAM), upscales each, joins them and lays the original sound back (H.264 CRF 16). scale 2 or 4, or target 1080p/1440p/2160p (the shorter side); at most 3840 px on the long side and 600 s (UPSCALE_VIDEO_MAX_SECONDS; since v5.46.1 the parts make longer videos possible).

Licences: FLUX 3 Klein (commercial under $5M revenue), BiRefNet MIT, SeedVR2 Apache-2.0, Qwen-Image-Edit 2511 and both LoRAs Apache-2.0.

### Dubbing, podcasts, vector art and inpainting (server v5.26)

**dub_video**(video, language, library, voice="original", speaker_consent=true, style, source_language="auto", background="auto", captions="srt", seed, name). GPU lane; a few minutes per minute of video, up to 15 minutes. Needs the prompt LLM. `lip_sync=true` (v5.45) also re-syncs the lips to the new voice: InfiniteTalk renders the video again in 81-frame windows, each keyed to the source frame where it starts and driven by the clean new voice track, with the dub mix as the soundtrack. It changes how the speaker looks (`speaker_consent` defaults to true since v5.51; false refuses); it works for cartoon characters too. 480p output, upscaled 2x for 720p+ sources up to 120 s; up to 10 minutes; adds about 1-2 minutes per second of video. Best for one speaker facing the camera.
1. faster-whisper transcribes the sound with word timings; words become spoken lines (sentence ends and pauses, merged up to 12 s).
2. The prompt LLM translates 30 lines at a time, each fitted to its original length ("seconds"), names and numbers kept.
3. Background: with the singer service, Mel-Band RoFormer splits off the old voice and keeps the instrumental (music, effects); otherwise the original sound is turned down to 12% wherever anyone speaks ("duck"); "none" gives the voice alone.
4. Voice: `original` clones the speaker from up to 15 s of their clearest lines (taken from the separated vocal when there is one), (`speaker_consent` defaults to true since v5.51). Or a registered voice name, or a description. All lines get one voice.
5. VoxCPM2 speaks the lines (generate_dialogue, 60 lines per part); each line starts at its original time, sped up by at most 1.3x when it is longer than the gap before the next line; a line that still runs over pushes the next back.
6. The mix goes onto the untouched picture. Files: `mp4`, `srt` (translation, at the new times), `original_srt`, `voice_flac`, and `captioned_mp4` with `captions="burn"` (add_captions with the translated text, clean style). Lips are not re-synced.

**create_podcast**(library, topic, text, documents, minutes=5, hosts=["Alex","Sam"], voices, tone="friendly and curious", language="English", music=true, title, seed, name). About 2-4 minutes of work per episode minute; needs the prompt LLM.
1. Source: `text` plus up to 5 documents (txt, md, pdf via pypdf, docx via python-docx, html), up to about 24,000 characters in all (the rest is cut and the notes say so).
2. Outline (2-8 segments, about one per 2.5 minutes), then one call per segment for the conversation at about 150 words a minute: short turns, both hosts in every segment, only facts from the source (or common knowledge).
3. generate_dialogue voices each segment (60 lines per part); `voices` are registered voice names or descriptions.
4. Stable Audio 3 Medium makes a 20 s theme: 8 s as the intro, the last 10 s as the outro (skipped with a note when it isn't installed).
5. Joined with short gaps, levelled to -16 LUFS / -1.5 dBTP, mp3 160k with ID3 chapters (one per segment) and a FLAC master; `transcript_md` and `shownotes_md` (summary and chapter times).

**image_to_svg**(image, library, preset="logo", colors, remove_background=false, name). CPU lane (GPU lane with remove_background). Presets: `logo` (at most `colors` flat colours, default 8, smooth curves), `illustration`, `photo` (many layers, large files), `pixel_art` (exact squares), `line_art` (black and white, filled outlines), `strokes` (a line drawing as single lines with a width, for pen plotters and engraving). With `colors` (always for `logo`) the colours are those of the picture's even areas and of its thin text and lines; soft edges get none. Flat pictures and line drawings are enlarged up to 4 times (to 2048 px) before tracing, pictures over 2048 px are scaled down; the SVG keeps the size of the picture it came from, over 2048 px too. Files: `svg`, `preview_png` (drawn from the SVG by Chromium). vtracer 1.1 is MIT or Apache-2.0.

**paint_image**(image, prompt, library, mask, region, expand_left/right/top/bottom, strength=1, feather=24, variations=1, seed, name). GPU lane, about a minute per take.
- Inpaint: `mask` (white = repaint; the console's mask painter makes one) and/or `region` [x, y, w, h] as fractions.
- Outpaint: `expand_*` adds new canvas (0-1024 px each side), started from the stretched, blurred edge colours, fading 24 px into the picture.
- FLUX 3 Klein repaints through the soft mask (SetLatentNoiseMask + DifferentialDiffusion) at up to about 1.4 MP, then the result is scaled back and blended only inside the mask, so every pixel outside it is the original. `strength` below 1 keeps more of what was there.

### 3D animation (server v5.27)

**animate_3d_model**(model, library, prompt, video, view="front", seconds=5, iterations=200, smooth=true, formats=["fbx","glb"], subject, seed, name). Personal and household libraries only (see licences). GPU; the queued reply gives the time from measured runs (a 5 s clip at 200 iterations is the usual case; the first run on a new puppet image says its estimate is a first guess). Progress shows the iteration count and time left. Needs the `media-puppet` container (Puppeteer) and the rig service (Blender). Steps, in one job:
1. The model (any of the 3D inputs; converted to GLB if needed) goes to the puppet service: it becomes a textured OBJ; Puppeteer predicts a skeleton and skin weights on a copy merged by position (so UV seams don't split the surface) and the weights are mapped back to every textured vertex; then it renders the model from 8 fixed cameras (front, back, left, right and the four diagonals) at 512 px.
2. The guide video: the user's `video` (its first `seconds` are used; it must start from the render of the chosen `view` and keep the camera still), or a child `generate_video` job: LTX image-to-video from the `view` render, "square", with the prompt "<prompt>. Locked-off static camera...". The LTX models must be installed when no video is given (checked when the job is queued).
3. The puppet service cuts the video to 512 px square frames at 10 per second, estimates optical flow (DPFlow), and runs Puppeteer's optimisation (`iterations` steps; depth from Video Depth Anything and point tracks from CoTracker3) to fit the joint rotations and root motion; `smooth` adds its Gaussian smoothing. It writes `motion.npz`: per frame and joint the 4x4 skinning matrix in the OBJ's own coordinates, computed with Puppeteer's own forward kinematics.
4. The rig service builds the mesh straight from the OBJ (its vertex order is what the weights refer to), an armature with a bone per joint, at most 4 influences per vertex, keys every bone so the armature's deform matrix equals Puppeteer's exactly (checked against the skinning formula at three frames; a warning if it differs by more than 0.1 % of the model size), and writes `<name>_animated.glb` and `.fbx` (10 keyframes per second, linear).

Files: `animated_glb`, `animated_fbx`, `compare_mp4` (the guide next to Puppeteer's render of the fitted motion), `guide_mp4` (when LTX made it), `first_frame_png` (the render the guide starts from), `rig_txt` (the RigNet-format rig), `preview_png`, `report_json`. Tips: pick the `view` that shows the moving parts, describe one simple motion, and raise `iterations` when a limb drifts. To use your own guide video, run once with a prompt, take `first_frame_png` to your video tool, and pass that video back with the same `view`.

Setup: build `puppet/` as `foundry/puppet:local` (Python 3.10, torch 2.1.1 + CUDA 11.8, xformers 0.0.23, pytorch3d 0.7.5, flash-attn 2.6.3, Puppeteer at a pinned commit with its submodules), add the `puppet` service from `compose/media-gen.example.yaml`, and set `PUPPET_URL=http://puppet:8199` and `PUPPET_DIR=/puppet` on `media-mcp` with the same data folder mounted at /puppet in both (for example `media-gen/puppet-data`). The first jobs download about 9.5 GB of checkpoints into `/puppet/ckpt` (Michelangelo shape encoder, Puppeteer skeleton and skinning, PartField, CoTracker3, Video Depth Anything Large); DPFlow's weights go to `/puppet/torch`. Without the service the tool is refused with a clear message; `media_status` and the Health page's Puppet card say whether it answers and which files are downloaded.

Licences: Puppeteer code and weights Apache-2.0; CoTracker3 and Video Depth Anything Large are CC-BY-NC-4.0 (non-commercial), PartField's checkpoint carries no licence statement, so with `COMMERCIAL_LIMITS=on` the tool only saves to personal or household libraries.

### Graph check (server v5.27)

The Health page's **Graph check** builds every built-in ComfyUI graph with sample settings (29 graphs: each tool's variants plus the graphs used inside pipelines: Whisper, the Klein masked repaint, the Qwen turnaround, SeedVR2 and RelayVSR video) and checks each against the running ComfyUI's `/object_info` without running anything: every node class exists, every required input is there (including dynamic-combo sub-inputs and autogrow inputs), combo values are allowed choices, numbers are in range, and every link points at an existing output of a compatible type. A combo value naming a model file that isn't installed counts as "needs model files", not broken. It runs when media-mcp starts and whenever ComfyUI reports a new version, and on the "Check the workflows" button; the result is in `state/wfcheck.json`, `GET /api/wfcheck`, `POST /api/wfcheck/run`, and one line of `media_status`.

Known after 0.42: on ComfyUI 0.46.3 with `--disable-dynamic-vram` (needed on driver 590.44), LTX 720p and square clips run out of video memory before decoding; stay on `v0.42.0` until that is fixed (RelayVSR then waits; upscale_video's auto engine uses SeedVR2).

Updating ComfyUI: set `COMFYUI_REF` on the comfyui service to a release tag (for example `'v0.46.3'`), recreate the comfyui container, then look at Health > Graph check once it is back. Graphs that newly "won't run" mean the update broke them: set `COMFYUI_REF` back to the tag you had and recreate it again. An empty `COMFYUI_REF` stays on whatever is checked out (no update).

### Model files and updates (server v5.21)

Every tool form in the console shows which model files the tool needs for the options picked, whether they are installed, and a button to download the missing ones; progress shows in the form. The catalog (`mcp/build/requirements.py`) lists the files each built-in workflow loads and where they come from on Hugging Face. Models > Updates compares installed files with the same file in the same repo once a day (or on Check now) and replaces a file with its newer copy only after the new copy's checksum matches. Automatic installing is a switch on that tab, off by default. A job whose model files are missing is refused when it is queued, with the list of files (from chat too); `MODEL_CHECK=off` in the app YAML turns that off. Models > Clean up lists every installed model file with what uses it (built-in tool, private preset or engine, a job) and deletes the ones nothing uses. FLUX 3 Klein and LTX-2.5 need their licence accepted on Hugging Face and a token under Models > Tokens.

### Read and find (server v5.23)

`transcribe_media` and `media_info` are CPU-lane jobs (they run beside GPU work); `search_library`, `list_assets` and `media_status` answer at once and change nothing. Since v5.27.1 `transcribe_media` drops stretches Whisper itself rates as probably not speech (knocks, music, noise), so it answers "no speech found" for a file with only such sounds instead of inventing words.

#### transcribe\_media

Word-timed transcript of the speech or singing in any audio or video (faster-whisper on the CPU). media\_check\_job shows the transcript itself (about the first 3000 characters), so a chat can read it without downloading.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `media` | string | **required** | Audio or video: upload:, job\_id, /files/ link or URL |
| `library` | string | **required** | Where the transcript files are saved |
| `language` | string | `"auto"` | `"auto"` or a code like `"en"` |
| `name` | string | from the file | |

Files: `txt` (paragraphs with [mm:ss] times), `srt` and `vtt` (subtitle lines), `words_json` (every word with its start and end, plus the lines).

#### review\_playthrough

(5.35.0) A recorded playthrough with the player's spoken commentary becomes a bug and feedback report a coding agent can
act on without watching the video. It runs on the CPU in a lane of its own (a long recording doesn't hold up captions
or edits) and calls nothing outside the server except the configured local text and vision models. media\_check\_job
shows the summary table and the start of the report inline.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `media` | string | **required** | The recording: upload:, `recordings:<path>` (a file in the server's recordings folder, for files over the upload limit; see `list_recordings`), job\_id, /files/ link or URL |
| `library` | string | **required** | Where the report is saved |
| `game`, `build` | string | none | Shown in the report |
| `notes` | string | none | `mm:ss text` lines (one per line), added as issues |
| `glossary` | string | none | Game words, one per line; `heard as -> correct` fixes a word Whisper mishears. Used by the transcription, as a find-and-replace and by the issue finder |
| `markers` | string | default list | Words that start an issue, comma or line separated |
| `language` | string | `"auto"` | |
| `mic_track`, `game_track` | integer | auto | Audio track numbers (0 = first). Auto: the track with most speech is the mic |
| `audio_offset` | number | `0` | -30 to 30 s, shifts the speech against the picture |
| `lookback_seconds` | number | `6` | Window captured before each issue |
| `after_seconds` | number | `3` | Window captured after it |
| `clip_seconds` | number | `10` | 2-60 |
| `frames_per_issue` | integer | `3` | 1-8 key frames |
| `max_burst_frames` | integer | `30` | 1-60 frames in order around the moment (30 = 1.0 s at 30 fps, 0.5 s at 60 fps) |
| `burst_mode` | string | `"auto"` | `every_frame` (fast animation), `even` (spread over the window) |
| `slowmo` | boolean | `true` | A 0.25x clip for every\_frame bursts |
| `vision` | string | `"auto"` | `on` / `off`: describe frames with the vision model (labelled unverified) |
| `read_text` | boolean | `true` | OCR on the frames |
| `whisper_model` | string | server default | `small` (about 0.4x the recording's length), `medium` (about 1x), `large-v3` (about 2.5x) |
| `reuse_job` | string | none | An earlier review's job\_id: its transcript is reused, only the later steps run again |
| `name` | string | from the file | |

Files: `report_md` (playthrough\_report.md: session map, summary table, one section per issue with what was said,
expected, observed, suggested, on-screen text and a model description, relative image links), `issues_json` (schema
version 1), `tasks_md` (proposed changes by area and severity), `timeline_md`, `txt` / `srt` / `vtt` / `words_json`
(the transcript), `bundle_zip` (everything, relative paths). Per issue: key frames, a burst folder, a filmstrip and a
difference strip, a clip with the commentary, a slow-motion clip for fast moments. Things the commentary didn't mention
(freezes, black screens, hitches, error text, long loading) are listed apart until accepted on the review page.

The console's review page (from the job card) lets you correct type, severity, title, said, expected, observed,
suggestion and area, delete, merge, split or retract issues, accept automatic findings, then save: the report,
issues.json, tasks.md and the bundle are written again and marked "reviewed by the user".

**How to record a playthrough**
- Give the mic and the game sound their own OBS audio tracks (Output > Recording > Audio Track 1 and 2).
- Say a marker word each time ("bug", "issue", "expected", "suggestion"), then what you expected and what you see,
  in that order, and pause a moment after each issue.
- Name the place ("inventory screen", "level 2 door") and the key or button you pressed: inputs aren't in the video.
- "Scratch that" or "never mind" takes back the last issue.
- For an animation pass record at 60 fps if disk space allows; keep a stats or FPS overlay on screen when checking
  performance.
- Long recordings: put them in the server's recordings folder and pass `recordings:<path>` instead of uploading.

#### list\_recordings

The files in the server's recordings folder (RECORDINGS\_DIR), newest first, with their `recordings:<path>` references.
`query` filters by name.

#### media\_info

Describes a video, audio file or picture: length, size, codecs, loudness, silence, black or frozen stretches, the scene cuts with their times, a key frame from each scene and a contact sheet, and optionally the text on screen.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `media` | string | **required** | upload:, job\_id, /files/ link or URL |
| `library` | string | **required** | Where the frames and report are saved |
| `scenes` | boolean | `true` | Find scene cuts |
| `scene_threshold` | number | `0.3` | 0.15-0.6; lower finds softer cuts |
| `key_frames` | integer | `12` | 1-24; one per scene, spread out when there are more scenes |
| `read_text` | boolean | `false` | OCR the words on screen in each key frame |
| `name` | string | from the file | |

Files: `report_json`, `contact_sheet`, `frameNN_jpg` (usable as pictures in other tools).

#### search\_library

Finds earlier results by words in their name, prompt, lyrics or text (all words must match), filtered by `tool`, `kind` (image, video, audio, 3d, text), `library`, `project` and `days`; `limit` 1-50 (default 10). Returns job\_ids to pass as inputs to other tools. Pipeline steps, failed jobs, jobs whose files were all deleted and private libraries without chat access are left out.

#### list\_assets

Lists the files in one `library` (optionally one `kind`, or names that contain `contains`), newest first (`limit` 1-100, default 30), with a link every tool accepts as an input and the job\_id that made each file when known. Includes files put into the library by hand.

#### media\_status

What the server can do right now: the ComfyUI version (and the latest release, and the release the built-in workflows were last validated on), how busy the GPU and CPU lanes are and roughly when a new job would start, which tools and options are installed or missing (with the download size), and with `tool` one tool's model files and how long its recent runs took. Chat models should call it before queueing an option that may not be installed.

### Completion notices (server v5.23)

Connect > Notices when a job ends sends an ntfy push and/or a webhook when a top-level job finishes or fails (pipeline steps don't send their own). Settings: ntfy topic URL and optional access token, webhook URL and optional secret, the minimum job length (default 120 s), done and/or failed. `NOTIFY_NTFY_URL` / `NOTIFY_WEBHOOK_URL` in the app YAML set the URLs without the console. Jobs in private libraries are reported without their name or files unless "Name private jobs" is on.

Webhook: `POST` JSON `{"event": "job.done" | "job.failed" | "test", "title", "message", "link" (the job in the console), "job": {"id", "tool", "name", "library", "project", "status", "error", "warning", "created", "started", "finished", "files", "seconds"}, "server": "media-gen", "version"}`. With a secret, the header `X-MediaGen-Signature: sha256=<hex>` is the HMAC-SHA256 of the raw body. Failed deliveries are retried twice.

### Jobs

These three answer at once; they do not create jobs.

#### media\_check\_job

Get the status and result of a media job: queued, running (with progress), done (with download links) or failed (with the reason). Call it ONCE per user request; never in a loop. The links point at the GPU server: give them to the user as they are.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `job_id` | string | `"last"` | 12-character job id; `"last"` (or empty) checks the newest job. Text around the id (`job_id: 0f7284a082ec`) is fine |
| `wait_seconds` | integer | `0` | 0-45: wait up to this long for the job to finish before answering (one call instead of several when a job is nearly done) |

#### media\_list\_jobs

List the most recent media jobs, newest first: job\_id, status, tool, library, name and time. Use it to find the job the user means.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `limit` | integer | `10` | 1-50 |

#### media\_cancel\_job

Cancel a queued or running generation job.

| Parameter | Type | Default | Allowed / notes |
| --- | --- | --- | --- |
| `job_id` | string | **required** | 12-character job id |

## Rules and examples for AI assistants

An assistant using these tools should follow these rules.

1. **Always choose the library.** Use `game` only for Animal Uprising assets; everything else is `personal`. Breeze, LeVo and registered personal voices are never used for `game`.
2. **Submit once, report the job\_id, stop.** Do not poll. Call `media_check_job` once when the user asks. "My last job" means `media_check_job` with `job_id` `"last"`.
3. **This is a remote server.** Give the user download links; never try to read, play or view the files.
4. **Media inputs are references.** Use a `job_id`, an `upload:` reference or a URL. If the user attaches a file in chat, ask them to upload it at `http://SERVER_IP:8190/upload` and paste the `upload:` reference.
5. **Do exactly what was asked.** If the user gives a shot list, a duration or a resolution, send exactly that. Do not add shots or lengthen the video.
6. **Never invent IDs.** Use only job\_ids and upload references returned by the server or given by the user.
7. **On a timeout, check before retrying.** A 60-second timeout usually means the router was loading a model, not that the job failed. Call `media_list_jobs` before resubmitting, so no duplicate is created.

**Which tool for which request:**

| The user wants | Tool | Notes |
| --- | --- | --- |
| A song with vocals for the game | generate\_music (`instrumental: false`) | ACE-Step, game-licensed |
| A personal song with the best vocals | generate\_song\_personal | LeVo 2, personal only |
| Background music or a loop | generate\_bgm | `category: Instrument` for loops/stems |
| A sound effect or ambience | generate\_sfx |  |
| One spoken line | generate\_speech | `voice` (registered or clip) or `voice_description` |
| A conversation between characters | generate\_dialogue | `cast` maps each name to a voice |
| A reusable voice | register\_voice | from an uploaded clip or a good speech job |
| A picture, icon or texture | generate\_image | `transparent_background: true` for icons/sprites |
| A change to an existing picture | edit\_image | up to 4 references |
| A short clip with sound | generate\_video | add `image` for i2v, `image` + `audio` for lip-sync |
| A longer video | generate\_video several times, then stitch\_videos |  |
| A music video starring someone | create\_music\_video | song first, then upload a photo |
| An explainer / information video | create\_explainer\_video | topic, script or scenes; `format: both` for 16:9 + Shorts |
| A tutorial from screenshots | create\_tutorial\_video | `highlight: {find: "text"}` boxes what to click |
| A parody music video in one go | create\_parody\_music\_video | after analyze\_song |
| A line re-spoken in another (consenting) voice | convert\_voice | keeps the user's timing |
| A comic or motion comic | create\_comic | `output: both` for page + video |
| Captions, a vertical cut, a thumbnail | add\_captions, reformat\_video, make\_graphic | |

**Example calls.**

Game icon with a transparent background:

```json
{"tool": "generate_image", "arguments": {"prompt": "Game inventory icon of a glowing blue health potion in a round glass flask, cel-shaded, thick dark outline, centered on a plain background", "library": "game", "aspect_ratio": "1:1", "transparent_background": true, "variations": 2}}
```

Personal song with LeVo 2:

```json
{"tool": "generate_song_personal", "arguments": {"lyrics": "[Verse]\nMorning light across the floor\nCoffee steam and an open door\n\n[Chorus]\nStay a while, stay a while\nLet the whole world wait outside", "style": "female, warm, indie pop, acoustic guitar", "bpm": 100, "duration_seconds": 60, "name": "first levo test"}}
```

Registering a voice, then a scene with it:

```json
{"tool": "register_voice", "arguments": {"name": "Badger", "audio": "3f9c2a1b7d4e", "library": "game"}}
{"tool": "generate_dialogue", "arguments": {"script": "Badger: (grumpy) Who left the gate open?\nFox: (nervous) Not me. Definitely not me.", "cast": {"Badger": "Badger", "Fox": {"description": "young sly fox, quick light voice"}}, "library": "game"}}
```

Lip-synced clip from a photo and a song section:

```json
{"tool": "generate_video", "arguments": {"prompt": "She sings softly to the camera by a rainy window, slow push in, warm lamp light", "image": "upload:1a2b3c4d_me.jpg", "audio": "b1ff69e55a9e", "audio_start_seconds": 12, "duration_seconds": 6, "resolution": "480p", "library": "personal"}}
```

Music video with an exact shot list (this is the verified test job):

```json
{"tool": "create_music_video", "arguments": {"song": "b1ff69e55a9e", "singer_image": "upload:ccb82c6a_photo.jpg", "resolution": "480p", "name": "first levo video", "style": "warm golden-hour film look, soft grain", "shots": [{"start": 0, "end": 7, "type": "performance", "scene": "singing by a sunny kitchen window, close-up", "motion": "slow push in"}, {"start": 7, "end": 13, "type": "broll", "scene": "steam rising from a coffee cup on a wooden table, open door with morning light", "motion": "gentle pan"}, {"start": 13, "end": 20, "type": "performance", "scene": "singing on a front porch, medium shot", "motion": "slow orbit"}]}}
```

The job\_ids above are examples. `3f9c2a1b7d4e` stands for a finished generate\_speech take.

## Timings, limits and troubleshooting

All jobs share one RTX 4060 Ti and run one at a time, so wait time = your job + everything queued ahead of it.

| Job | Typical time | Basis |
| --- | --- | --- |
| generate\_image (Klein, 1 MP) | about 45 s | measured |
| generate\_music (ACE-Step fast) | about 40 s per 30 s of audio | server estimate |
| generate\_song\_personal (LeVo 2 large) | about 3.5 min per minute of song | measured: 60 s song in 3.5 min |
| generate\_speech / dialogue line | seconds to about 1 min | measured |
| generate\_video, 5 s at 480p | about 4 min | measured: 231 s |
| generate\_video, 5 s at 720p | 3-5 min after the model loads | server estimate |
| create\_music\_video, 3 shots / 20 s at 480p | about 20 min | measured |
| create\_music\_video, 2 min at 720p | 1.5-3 h | server estimate |

**Limits.** Queue: 20 jobs (a pipeline's own steps don't count, since v5.51). Uploads and downloaded inputs: 500 MB each. Video clips: 2-10 s in one go (setting, up to 20), up to 60 s as joined clips. Music-video shots: 1-10 s, songs 5-600 s. Upscale: 4096 px longest side. Variations: 1-4 per call.

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Tool call times out after 60 s, even media\_check\_job | Foundry Router is loading Foundry-Chat (about 5 min); the call never reached media-gen | Wait for a normal chat reply, call media\_list\_jobs, then retry |
| "model not available" or a job fails at a model step | ComfyUI still starting (about 45 s after an app save) or a model missing | curl http://SERVER_IP:8190/health and check comfyui and workflows |
| health shows levo unreachable | media-levo container down | docker ps; start the media-gen app |
| Everything slow; Klein or Ideogram pictures take 10+ min; a job note says "Another process holds X GB of the graphics card" | something outside ComfyUI's main process holds VRAM (before v5.51: the Hunyuan3D-Part worker after an assembly) | `nvidia-smi` on the host shows which process; v5.51 asks the 3D part worker to let go by itself; `docker restart media-comfyui` frees it at once |
| Video job out of memory | other GPU users or leftover voice models | voice models are freed automatically; stop steam-headless during long renders |
| Video render crashes the X display (Xid 8) | steam-headless watchdog on the shared GPU | stop steam-headless while rendering video |
| New tools missing in chat | Foundry Router still has the old tool list | press test on Media\_Gen in Foundry Router, start a new chat |
| Files not in ComfyUI's asset panel | expected: outputs are moved to the library | use the /files links from media\_check\_job |

**Health check.** `curl -s http://SERVER_IP:8190/health` returns JSON with `comfyui`, `workflows`, `voice_nodes`, `3d_models`, `levo`, `prompt_llm` and `active_jobs`. HTTP 200 means ComfyUI and all workflows are ready.

### repaint_3d_model
Paint an existing `generate_3d_model` build again without rebuilding its shape. `model`: the build's job_id (or
`<job_id>#n` for one of its .glb files, e.g. glb_first_try), `library`, `texture_model`: "hybrid" (default; CPU,
seconds: UltraTex kept where the front drawing sees the surface, the build's Hi3D copy elsewhere, material set to
non-metal), "ultratex" (GPU, about 2-4 min: a fresh colour-only UltraTex paint from the front, side and back drawings
that match, blended with the Hi3D copy) or "drawings" (CPU, about a minute: the drawings projected onto the current
colours), `ultratex_variant` "int8"/"bf16", `seed`, `name`. Result: a new .glb
plus glb_before, review_png (16 views) and angles_png (10 angles). The original build is not changed.

