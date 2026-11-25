# Changelog

## 5.28.1 (2026-11-25)
Fixes from chat test round 3 (5.28.0). Rebuild media-mcp and the puppet image.
- **animate_3d_model, big poses**: the skin prediction works in straight-line distance, so the chest next to a raised arm's shoulder, or the hip beside a hanging hand, carried that arm's weight and bulged or tore when the arm moved. Each bone now keeps weight only on the surface it reaches along the mesh (geodesic distance from the bone; weight given to a much farther bone moves to the nearest one); small parts (joint caps, bolts: under 15 % of the model's size) move as one piece; the smoothing is a little stronger so the joints still bend softly. On a test body with a hanging arm raised overhead: torso movement mean 0.169 -> 0.013, hip side max 1.32 -> 0.09, the arm moving as before. The notes count each kind of change.
- **Comic sound effects** follow the same keep-out rule as bubbles: never over a bubble, burst or the caption (its corner first, then other corners and edges, smaller if needed, left out with a note when there's no room).
- **Comic title** shrinks to the page width instead of running off both edges.
- **Comic bubbles per panel**: up to 6 (was 5); more is refused with "split the talk ... and tell the user which lines moved". The tool text says the same.
- **media_status "newest version"**: ComfyUI's patch versions (0.46.1-0.46.3) are git tags without a GitHub release, so the check reads the tags (the releases list is the fallback) and takes the highest number.
- **animate_3d_model first estimate**: before anything is measured on a server, the estimate uses the times measured on the 4060 Ti in round 3 (a 5 s clip at 200 iterations: about 17-19 min), not a cautious guess. (Older timings were already ignored: they carry no speed_patch mark.)
- generate_image's description sends comics, panels and speech bubbles to create_comic.

## 5.28.0 (2026-11-25)
Fixes from chat test round 2 (5.27.2 on ComfyUI 0.42.0). Rebuild media-mcp and the puppet image.
- **animate_3d_model speed**: fitting a 5 s clip took 1.5-2.5 h, and 400 iterations ran past the limit. The time went to Puppeteer's own settings, patched in the puppet image (`puppet/patch_puppeteer.py`): autograd anomaly detection was left on (a debugging mode that slows every backward pass); the renderer used naive rasterisation (`bin_size=0`, every face tested at every pixel) and rasterised the same 50 meshes four times per iteration (colour, silhouette, depth, flow); the optical-flow files were read from disk on every iteration; CoTracker3 tracked every visible vertex (up to 15000) though the fit only uses 4000. Now: binned rasterisation sized to the mesh, one rasterisation per iteration shared by all four losses, flows read once, the depth model freed after use, at most 4000 tracked points (in chunks of 1000).
- **animate_3d_model estimate**: the queued reply, the tool text and media_status give the time from measured runs (`state/animate_timing.json`: rig, guide video, tracking, seconds per iteration and frame, Blender), not a fixed "15-40 minutes"; until the first run on this image it says it is a first estimate. Progress shows "iteration N of M, about X min left". The fitting limit scales with the estimate (up to 5 h), and a request that the measured speed says cannot finish is refused at queue time with the largest iteration count that fits.
- **STL / untextured models**: a model without a texture gets a plain grey material before Puppeteer reads it (an STL crashed on an empty material list).
- **After a cancel**: the puppet job waits until the step's processes have really exited (and let go of the GPU) before it reports cancelled, media-gen then waits for the card to be free before the next job (also after a cancelled UniRig job). A comic with no panel drawn tries once more after the card is free and otherwise fails with the reason, instead of reporting done with blank panels.
- **Comic bubbles**: bubbles are placed by a search for free space (the bubble, its oval and a shout's burst never overlap another), letter smaller when a panel is crowded, and tails stop before another bubble's words (no tail when there's no free path). The job's notes say when a panel was lettered smaller, or when it holds more talk than fits.
- **Skin weights**: before the fit, loose small pieces take the weights of the body next to them, and stray vertices that follow a different bone than all their neighbours take their neighbours' weights (the shard at the waist in the wave pose); then a light smoothing and at most 4 bones per vertex. Hands without finger bones still can't open.
- compare_mp4: the guide and the fitted motion side by side at 10 fps (it reported 61440 fps and was 41 MB).
- media_status: speech, dialogue, convert_voice, personal songs and SVG tracing are in the Ready line; the latest ComfyUI release is the highest release number (GitHub's "latest" flag pointed at an older one); animate_3d_model's line gives the measured time.
- create_music_video: the song is limited to about -1.4 dBFS (oversampled) before the AAC encode, so the true peak stays under -1 dBTP.
- create_short_film from a story idea: the writer is asked for dialogue (about 40 % of the shots), and asked again if it returns none; a story that asks for a silent film stays silent.
- transcribe_media: no speech is a finished job with an empty transcript and the reason, not a failure.
- Graph check: the last ComfyUI version change is kept and shown even after later checks (restart, console button).
- Tool text: animate_3d_model asks for a motion instead of inventing one; range and library refusals tell the model to tell the user and not work around the limit with another tool or library; the server instructions say the same and that an unlisted (private) library is "not available", never replaced by another.

## 5.27.2 (2026-11-24)
- Graph check: on a ComfyUI without the RelayVSR nodes (0.42), the two RelayVSR graphs show as "waiting for a newer ComfyUI" instead of red "won't run"; upscale_video keeps using SeedVR2. The Health dot stays green and media_status no longer calls them broken.
- Puppet image: animate_3d_model ran the card out of memory while tracking the model's points (CoTracker3 tracked every visible vertex in one pass, a 9 GB correlation volume). The image now patches Puppeteer to track them 1000 at a time (`PUPPET_TRACK_CHUNK`; the same tracks, checked against the one-pass result) and sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Only the puppet image needs rebuilding.

## 5.27.1 (2026-11-24)
Fixes from the first chat test of 5.27.
- **preview_3d_model / check_3d_model thumbnails**: the turntable viewer now gets the model through the page's own request handler instead of a file:// fetch, which headless Chromium refuses (the job sat until its timeout). A model the viewer cannot read now fails at once with the viewer's reason.
- **transcribe_media**: segments Whisper itself rates as probably not speech (high no-speech probability with a weak decode, or mostly unsure words) are dropped, so knocks, music and noise no longer come back as invented words; a file with only such sounds answers "no speech found" and says why.
- **convert_voice**: the converted line is levelled like generated speech (it came out near -34 LUFS).
- **create_comic**: a shout's jagged burst is kept inside its panel (it was placed by its oval and could be cut by the panel edge); bubbles also avoid covering the words of a shout's burst; one word longer than a line shrinks the lettering (or breaks as a last resort); a crowded panel letters all its bubbles smaller instead of stacking them on top of each other. A panel's talk given as "dialogue" (or "lines", with "speaker"/"line") is read as its bubbles instead of being dropped.
- **media_status**: the Ready line covers every tool with a model check (speech, dialogue, voice conversion, personal songs, paint, SVG, video upscale, dub, podcast, game assets, animate_3d_model), and a new "Also ready" line lists the tools that need no model files. Private tools are never listed there.
- Tool and server instructions: one version unless the user asks for options (`variations` default 1, each extra one a full GPU run); never report a job_id that no tool returned; register_voice only saves a new voice.

## 5.27.0 (2026-11-24)
- **animate_3d_model** (new): rig a 3D model and animate it from a motion prompt or a guide video with Puppeteer (Seed3D, NeurIPS 2025) in a new `media-puppet` container (Python 3.10, torch 2.1.1 + CUDA 11.8, pinned commit). Without a video, LTX image-to-video makes the guide from the model's render with a still camera. The rig service's Blender writes an animated .glb and .fbx whose bones reproduce Puppeteer's skinning exactly (checked each job), at most 4 influences per vertex. Personal libraries only (CoTracker3 and Video Depth Anything are CC-BY-NC). Health page: a Puppet card.
- **upscale_video**: engine "auto" / "seedvr2" / "relayvsr". RelayVSR (one step, much quicker) is used by itself once ComfyUI has its nodes (a newer ComfyUI than 0.42) and its 2x or 4x files are installed; targets between are reached by sizing each part first. Model catalog: the RelayVSR 2x and 4x pairs.
- **Graph check** (Health page, "Check the workflows"): every built-in graph is built with sample settings and checked against the running ComfyUI's node definitions without running anything (missing nodes, missing inputs, bad choices, ranges, link types; missing model files listed separately). Runs at start and whenever ComfyUI's version changes, so an update that breaks a graph shows before a job fails. Also in media_status, `GET /api/wfcheck`, `POST /api/wfcheck/run`.
- The rig service gains an "animate" job kind (Blender only).

## 5.26.0 (2026-11-23)
Batch 4 of the feature plan: pipelines built from the engines already here, and household libraries.
- **dub_video** (new): transcribe (faster-whisper), translate line by line with the prompt LLM (fitted to each line's time), speak with VoxCPM2 and lay the lines back at their moments (sped up by at most 1.3x when a line runs long; never overlapping). Voice: the speaker's own voice cloned from the video ONLY with speaker_consent=true, a registered voice, or a description. Background: the singer service's stem split removes the old voice and keeps the music and sound; without it the original is turned down to 12% under the new voice. Captions as .srt, or burned in (add_captions with the translated text). Up to 15 minutes.
- **create_podcast** (new): a two-host episode from a topic, text and/or up to 5 documents (txt, md, pdf, docx, html): the prompt LLM outlines it and writes a natural conversation per segment, generate_dialogue voices it, Stable Audio adds intro/outro music, levelled to -16 LUFS with mp3 chapters, a transcript and show notes. 1-30 minutes.
- **image_to_svg** (new): vtracer (MIT) presets for logos (colours flattened first), illustrations, photos, pixel art and line art; optional BiRefNet cut-out; a PNG preview drawn from the SVG.
- **paint_image** (new): inpaint (a mask picture or a region) and outpaint (expand any side up to 1024 px) with FLUX 3 Klein's masked repaint; the pixels outside the mask stay exactly the original. The console has a mask painter (brush, erase, clear) on the tool's form.
- **Household libraries**: a new library type beside commercial, personal and private. It works like personal (every model) as a separate shelf for the family, with its own files, voices and characters; private tools stay closed to it.
- Documents (txt, md, pdf, docx, html) are accepted as uploads and inputs; pypdf, python-docx and vtracer join the image.
- The console's "ready" note no longer reads "Ready: are installed" for tools that need no model files.
- convert_3d_model refuses FBX at once when the rig service isn't answering (instead of a failed job).

## 5.25.0 (2026-11-23)
Batch 3 of the feature plan: game assets.
- **generate_texture** (new): a seamless, tileable PBR material from a prompt. FLUX 3 Klein draws it; the offset-and-cut method (minimum-error cuts across the wrap) makes it tile; Klein repaints only the two cut lines (masked, differential diffusion, colour-matched, never touching the edges); then colour (de-lit), normal (OpenGL, green up, as Roblox expects), roughness, metalness, height and AO maps, a 3x3 tiled preview and a lit material ball (.glb + picture). A seam check reports how invisible the wrap is. Material families set roughness/metalness ("auto" reads the prompt).
- **generate_icon_set** (new): up to 24 matching icons in one style and seed (or copied from a style_image), cut out, fitted into equal cells and packed into 1024 px atlases, with a JSON map and a Luau ModuleScript that sets ImageRectOffset / ImageRectSize.
- **generate_sprite_sheet** (new): one character (given or drawn first) redrawn in 2-16 poses with Klein edit, cut out, scaled alike and stood on one baseline; grid, strip or Roblox ParticleEmitter flipbook (2x2/4x4); frame map and an animated GIF preview.
- **create_character_sheet** (new): the same character from up to 8 angles on a labelled sheet plus each view. Qwen-Image-Edit 2511 with the Multiple-Angles LoRA and the Lightning 4-step LoRA (all Apache-2.0, about 31 GB, one click in the console) when installed; FLUX 3 Klein edit otherwise. Its front view feeds generate_3d_model.
- **upscale_video** (new): SeedVR2 3B video restoration, 2x/4x or to 1080p/1440p/2160p, in parts that fit system RAM, each split into temporal chunks that fit the card; the original sound is laid back. Up to 120 s, 3840 px.
- New built-in graphs (FLUX 3 Klein masked repaint, Qwen multi-angle, SeedVR2 video) are built in code from ComfyUI 0.42's own templates and validated against its node definitions.
- Model catalog: Qwen-Image-Edit 2511 int8, Qwen 2.5 VL 7B fp8, Lightning and Multiple-Angles LoRAs (downloadable from the tool form or Models).
- Console: a "Game assets" group, upscale_video under video, image pickers for style_image and character, view chips.

## 5.24.1 (2026-11-23)
- Health page: a **Rig (UniRig + Blender)** card beside LeVo and the singer: answer time, busy job, whether the UniRig models are downloaded, the Blender version and the UniRig commit; "not configured" when RIG_URL is empty, and the error when the media-rig container doesn't answer. The Connect page's settings list RIG_URL too.

## 5.24.0 (2026-11-23)
Batch 2 of the feature plan: 3D models you can check, show, convert and animate.
- **check_3d_model** (new, CPU): triangles per mesh, parts, holes and non-manifold edges, size, textures, skeleton, bone influences and animations, with a Roblox verdict (20,000 triangles per mesh, 1024 px maps, 4 influences, height in studs), a 3D-print verdict (closed, consistent, manifold; printed size and volume with print_size_mm) and a thumbnail.
- **preview_3d_model** (new, CPU): a turntable MP4 and a three-quarter picture, drawn by headless Chromium with model-viewer on software WebGL, so the GPU stays free.
- **convert_3d_model** (new): STL (stood Z-up for slicers, with a scale), OBJ (zipped with material and textures), GLB, and FBX through Blender.
- **rig_3d_model** (new, GPU): UniRig predicts a skeleton and skin weights for any character, animal or object; Blender then limits each vertex to 4 bone influences, freezes transforms, puts the rig at the origin and writes a rigged FBX for Roblox Studio and a rigged GLB. Existing skeletons are replaced; a skeleton-fit check warns when the predicted skeleton doesn't sit inside the model.
- **New optional container `media-rig`** (`rig/`, foundry/rig:local): UniRig pinned to a commit, Blender's bpy 4.2, torch 2.5.1 + CUDA 12.4; one process per job, cancel stops it. RIG_URL / RIG_DIR on media-mcp turn it on; without them the rig and FBX options are refused and the other tools still work.
- 3D models are now valid inputs everywhere a model is expected (job_ids, uploads of .glb, .fbx, .obj and .stl, links). generate_3d_model's reply lists the next steps.
- media_status reports the 3D tools and the rig service (answering, UniRig and Blender versions, models downloaded).
- Console: the 3D group has the four tools, a 3D-model picker, format chips, thumbnails for 3D jobs, and the 3D viewer is served from the image (model-viewer 4.0.0, Apache-2.0) instead of a CDN, so it works offline. Non-GLB model files show as files instead of a viewer that can't open them.

## 5.23.0 (2026-11-23)
Batch 1 of the feature plan: reading media, finding earlier results, server status and completion notices. All CPU; no new models.
- **transcribe_media** (new tool): word-timed transcript of any audio or video with faster-whisper; txt with [mm:ss] paragraphs, srt, vtt and every word with its time. media_check_job shows the transcript, so a chat can read it directly.
- **media_info** (new tool): length, codecs, loudness, silence, black or frozen picture, scene cuts with times, a key frame per scene, a contact sheet, and optionally the text on screen (OCR). Key frames work as pictures in other tools.
- **search_library** and **list_assets** (new, answer at once): find earlier results by words, tool, kind, library, project or age and get their job_ids to reuse; browse a library's files with links every tool accepts.
- **media_status** (new, answers at once): installed and missing tools and options with download sizes, GPU and CPU lane load with a rough start time for a new job, a tool's usual run time from its recent runs, and the ComfyUI version (running, latest release, and 0.42.0 as the last validated).
- **Completion notices**: ntfy and/or a signed webhook when a long job finishes or fails (Connect > Notices when a job ends, or NOTIFY_NTFY_URL / NOTIFY_WEBHOOK_URL). Private-library jobs are reported without details unless allowed.
- The server instructions and the console's model instructions mention the new tools; the console has a "Read and find" group.
- The ComfyUI model lists are cached for 5 s, so status checks don't ask ComfyUI dozens of times.

## 5.22.6 (2026-11-23)
From a full end-to-end check: every public tool run on a test bench, every captured ComfyUI graph validated by ComfyUI 0.42.0's own validator (34 core graphs pass with no errors; the 11 voice-pack graphs need their node packs), and 99 console pages loaded with no errors.
- **Model readiness:** create_presenter_video now lists FLUX 3 Klein (its lip-sync step draws the host's keyframe), so a missing Klein is refused up front instead of failing mid-job. create_short_film and create_comic sound effects use the SFX default (Stable Audio Medium) when it is installed, falling back to Small, so they no longer need Stable Audio Small on a default install.
- **create_comic / create_short_film characters:** a list of {"name", "description", ...} entries, which chat models often send, is accepted alongside the documented forms.
- **generate_dialogue** gets the audio quality checks (on the whole scene), like generate_speech.
- **stitch_videos** refuses a crossfade with a clip that's too short when the call arrives, instead of failing after queueing.
- Docs: generate_3d_model's texture_size default.

## 5.22.5 (2026-11-23)
From the Router's re-test of 5.22.4:
- **Songs that stop singing:** a generate_music take sang about 4 s of 30 and its quality check still said "ok". Songs with lyrics now get a vocals check: speech recognition on the mix (CPU, no voice-activity filter) finds the sung lyric words and when they are sung. It warns when there is little sung time for a lot of lyrics, or when almost none of the words are heard, and says to listen or make another take. Otherwise it reports the share of words heard and the sung span. QUALITY_VOICE_CHECK=off turns it off along with the narration check.
- **Word checks and apostrophes:** the explainer's narration check split curly apostrophes ("it s", "nature s" not heard), which understated it. Scripts, lyrics and what was heard now go through one normaliser: curly and straight apostrophes alike, contractions written out ("it's" = "it is"), numbers spelled out. analyze_song's lyric share uses it too.
- **instrumental=true with lyrics:** the finished job's quality check now also says the lyrics were not used, not only the queue reply.
- **quality "high" not installed:** the refusal uses the standard wording ("ACE-Step 1.5 XL SFT ... is not installed on the media server: missing ... Nothing was queued.") and says where to install it.

## 5.22.4 (2026-11-23)
Fixes from the Router's full tool test on 5.22.2:
- **reformat_video smart fit** failed with "module 'cv2' has no attribute 'CascadeClassifier'". rapidocr pulls in opencv-python 5.x, which shadows the headless 4.x build, and OpenCV 5 moved the face detector out of the main build. The image now removes opencv-python and keeps only opencv-python-headless 4.x, and the build stops if the face detector is missing. Without one, smart fit now keeps the centre instead of failing.
- **create_parody_music_video** refusals told the model to use mode "cover", a setting this tool doesn't have. It now says to pass lyrics, or to use generate_parody_song mode "cover" and then create_music_video.
- **Music-video stills with misspelled lyrics painted in** ("GO! I'M STTLL RUNNING!"): quoted phrases are taken out of the scene, style and motion text, every still asks for no text, lettering, captions or signs, and the clips ask for no on-screen text. The parody video's automatic concept no longer pastes the shouted lyrics.
- **Explainer headlines cut mid-sentence** ("act as a blanket in"): text taken from narration now ends at a clause break when one fits, or drops a dangling small word and ends with an ellipsis.
- **analyze_song** has an optional `lyrics` input, and picks up the lyrics of a generate_music job by itself. The result then says how many of the real words were recognised, and warns under 60% that the line text and syllable counts are unreliable (the Router's test heard 7%: "And I'm still / still like / See").
- **generate_music** follows the lyrics when `instrumental` is left out: lyrics are sung, no lyrics is instrumental. With instrumental=true and lyrics, the reply says the lyrics were not used.

## 5.22.3 (2026-11-23)
From the pipeline audit:
- 3D for Roblox: `texture_size` defaults to 1024 in the game library (Roblox uses SurfaceAppearance PBR maps at up to 1024x1024; 2048 elsewhere). The tool text gives the Roblox limits (20,000 triangles per MeshPart, import the .glb with the 3D Importer), and media_check_job on a 3D job says the triangle budget, texture size, depth and how to import it.
- Game audio of 7 minutes or longer gets a note that Roblox only takes audio under 7 minutes and 20 MB.
- Server instructions for chat models: mention generate_3d_model; relay "not installed" answers instead of switching tools; pass WARNING lines on; Roblox file types.
- media_check_job's description lists graphics, videos and 3D models. The 3D picture step's estimate puts the total first ("about 11-26 minutes in all").

## 5.22.2 (2026-11-23)
- **Speech copies that didn't play:** a one-word line ("hello", 1.6 s) gave an MP3 and an OGG holding little more than their headers. Speech was the only path using two-pass loudnorm, which can return an almost empty file for a clip this short, and the 5.22.1 check compared each copy with that processed file, so an empty copy of an empty file passed. Now:
  - speech, and any clip under 3.5 s, is levelled with one measured gain (to the loudness target, never past -1.5 dBTP) instead of two-pass loudnorm; music keeps two-pass;
  - every processing step (silence trim, levelling) is checked by decoding its output, and a step that lost the sound is skipped;
  - every OGG/MP3 copy is decoded from start to end and must be at least 90% as long as its source. A processed file much shorter than the master is replaced by the master. A copy that still fails is left out of `files`, so a chat never gets a link that won't play.
- **3D: flat cut-outs.** From a flat, unshaded cartoon, TRELLIS.2 builds an even-thickness relief (depth 3-7% of the height). New option `shaded_render`: FLUX 3 Klein first redraws the picture as a shaded 3D-style render (three-quarter view, soft studio light, same design and colours). Works alone or with `change_picture`; the form's model check adds Klein when it is on. Every finished model records `depth_ratio`, and a model under 0.12 gets a warning that names the fix.
- The Klein refusal of the picture step uses the same "is not installed on the media server: missing … Nothing was queued." wording as the other tools.

## 5.22.1 (2026-11-22)
Fixes from testing through Foundry Router chat:
- **Sound effects / Stable Audio:** ComfyUI rejected the graph ("Required input is missing": temperature, top_k, min_p, top_p, repetition_penalty) because the prompt expander node was saved by an older ComfyUI. The workflow now carries them (ComfyUI 0.42's defaults), and every workflow is topped up with any missing TextGenerate sampling inputs when it loads, so a future ComfyUI change of this kind can't break a tool the same way.
- **Speech / game copies:** an MP3 of a one-word line came out as a 237-byte header with no sound, while the OGG and FLAC were fine. Every OGG/MP3 game copy (sound, speech lines and scenes, music, songs, kit exports) is now checked after encoding: it must not be a stub and must play for at least 80% of its source. A bad copy is redone at a fixed bitrate and 44.1 kHz, then from the FLAC master, and left out if it is still bad, so a chat never links silence.
- **3D with `change_picture`:** the changed picture asked for a plain white background, and FLUX 3 Klein tended to draw a floor or shadow under the subject, which survived the cut-out and became a slab under the model. The picture step now asks for the subject floating on a flat light grey background with no floor, ground, shadow, base, stand or platform.
- **3D refusal wording** matches the other tools: "3D model from a picture is not installed on the media server: missing … (N GB). Tell the user to install it in the media-gen console … Nothing was queued."
- Startup logs how long modules and the job list took to load.

## 5.22.0 (2026-11-22)
- **Fix (clean-up):** LoRAs named in private presets were shown as unused. Presets store them as `file.safetensors:strength` and the check compared the whole string with the file name. Those LoRAs could be deleted from the Clean up tab. Fixed; preset files are always "in use".
- Clean up no longer deletes: "Move to trash" moves files into the models folder's `.trash` (a rename on the same dataset; ComfyUI and the lists skip it). The Trash section restores files or deletes them for good (that frees the space). Your own checkpoints, diffusion models and LoRAs that no preset or job uses yet are listed apart from truly unused files, and "Select all" never includes them.
- Downloads: a finished download whose file was deleted since is marked "deleted since it was downloaded" with a **Download again** button (same link, same checksum).
- Private tools get the same model panel as the others: every file the chosen preset needs (model, low-noise partner, LoRAs, VAE, text encoder, the engine's support files such as T5 / ae / Anima's encoder / umt5 / Wan VAE, the LTX-2.5 files a fine-tune runs on, and the picture preset of create_private_video). Missing files download from the console's own download record or the catalog, a file in the trash says so, and a file with no source on record points to Models > Add models.
- Updates cover your own downloads too: Hugging Face files downloaded through the console are compared with the same repo and path (and update in place like the catalog files, automatically if that switch is on). Civitai files show "newer version on Civitai" with a link and **Get newer version**, which downloads it as a new file: presets keep using the old file until you change them, so nothing switches under you.
- The catalog knows the Chroma, Anima and Wan support files (T5-XXL fp8, ae, qwen_3_06b_base, umt5-xxl fp8, Wan 2.1 VAE).

## 5.21.1 (2026-11-22)
- Create forms: a required field left empty is named with a hint (for Library: the libraries to pick from), outlined, opened if it sits under More options, and scrolled to. Was a bare "Library is required" at the bottom.
- Queue job with model files missing for the chosen settings lists them with "Install now" (downloads with progress at the top of the form) and "Check again", instead of sending a job that would fail.
- Every job is checked against the model catalog when it is queued, from chat, the console or a retry: a tool whose files are missing is refused with the engine, the missing files and their size, and a pointer to the console's download button. Chat models get that instead of ComfyUI's error. Skipped when ComfyUI can't list its models (starting up); `MODEL_CHECK=off` turns it off.

## 5.21.0 (2026-11-22)
- Every tool form that needs model files shows what it needs for the options picked (engine, model, quality, transparent background, lip-sync...), whether they are installed, and a "Download the missing files" button. Progress shows right there, per file (percent, size, speed, checking), and the panel turns to "Ready" when done. Optional extras (LTX-2.3 for lip-sync, music beds) have their own button. Replaces the 3D form's own check.
- New `requirements.py`: a catalog of the 46 files the built-in workflows load, each with its Hugging Face repo and path (taken from the model lists in ComfyUI's own templates), and which engine sets each tool and option uses. Voice models are not listed: their node packs fetch them on first use.
- Model updates (Models, Updates tab): every catalog file that is installed is compared with the same file in the same repo (size and sha256 from Hugging Face's file list, once a day and on "Check now"). "Update" downloads the newer copy beside the old file and swaps it in only after its checksum matches; ComfyUI's memory is freed afterwards when the queue is idle. "Verify with checksums" hashes files whose checksum isn't known yet. An optional switch installs updates by themselves while the GPU queue is idle (off by default). Only a newer copy of the same file counts as an update: a new model line with a new file name is never swapped in.
- `generate_3d_model` has an optional first step, `change_picture`: an instruction such as "exactly one tail, standing straight, arms slightly away from the body". FLUX 3 Klein edits the picture to it (same design, colours and style, plain white background, square), then the 3D model is built from the edited picture. The 3D models only see the picture, so this is the way to fix extra limbs, crossed legs or a busy background. Both steps run as child jobs; the result keeps the models and the edited picture (`picture_png`). The form's model check adds FLUX 3 Klein when the box is filled.
- Model clean-up (Models, Clean up tab): every installed model file with what uses it: a built-in tool (from the catalog, including the 3D files), a private preset, a private engine's support file (T5, ae, umt5, Wan VAE, Anima encoder), or any job's settings (with the newest date). Files nothing uses, and unfinished downloads with nothing to continue, can be ticked (Select all, Shift-click) and deleted; the server checks again before deleting and refuses files that are in use. Node pack folders (voices and the like) are listed but left alone.
- Downloads remember where each file came from (`state/model_sources.json`), follow renamed Hugging Face repos, and take the size and checksum from the catalog.

## 5.20.2 (2026-11-22)
- Code review fixes: `media_check_job` on a 3D job says the result is gone when the game GLB was deleted (it only checked sound, picture and video files), and no longer suggests passing a 3D job into another tool (none takes a GLB).
- Unused imports and placeholder-less f-strings removed (no change in behaviour).

## 5.20.1 (2026-11-22)
(Numbered 5.20.1 because a different package named 5.20.0 was already on the server; this one is the first release with these changes.)

- New tool `generate_3d_model`: one picture in, GLB files out. BiRefNet cuts the subject out, TRELLIS.2 (or Pixal3D) builds the coarse shape (512, then 1024), two solid remeshes clean it, and Hi3D 1.0 refines it in passes (512, 1024, optionally 1536) into a detailed mesh. The game version is decimated to a triangle budget (default 20000), UV-unwrapped, given colour, metal and roughness from TRELLIS.2's texture stage, and a normal map and ambient occlusion baked from the Hi3D mesh. Files: `<name>.glb` (game version) and `<name>_detail.glb`.
- Based on PixelArtistry's "Image to Hi3D" workflow and ComfyUI's own TRELLIS.2 / Pixal3D template. Everything but Hi3D is core ComfyUI (0.42 or newer); Hi3D uses AeroX's custom nodes (no extra Python packages).
- The 3D form in the console says which model files and nodes are missing and downloads the files in one click. Health shows a "3D models" line.
- GLB files open in a 3D viewer in the console (Files and job pages) and are served as `model/gltf-binary`.
- Model manager: `background_removal` and `geometry_estimation` are known folders. Hi3D checkpoints are kept out of the private picture model lists.
- Numeric choices in console forms (such as 1024 / 2048 / 4096) are sent as numbers.
- `media_check_job`: a file that was deleted on the Files page is no longer reported as a download link. A job stays "done" after its files are deleted, and its old links answered "not found"; a chat model handed them on anyway. The report now lists what is still there with links, names what was deleted, and when the main result is gone tells the model to say so and make a new one. The "pass this job_id to another tool" line is left out when nothing of the job is left.
- `/files/...` sends the real file type (audio/ogg, audio/flac, video/mp4, text/vtt and the rest). The container has no system type table, so several types went out as `application/octet-stream`: a browser downloaded the file instead of playing it.
- Tool texts fit a chat program that waits for a queued job and shows its files itself (Foundry Router from v0.181.136): a reply that already carries a `STATUS: done` report is the result, and links are not repeated when the reply says the files are already shown.

## 5.19.3 (2026-11-11)
- Wan 2.2: each 14B model is loaded at 8 bit. ComfyUI's `--bf16-unet` widened a plain 8-bit file to 16 bit (about 28 GB per model, over 60 GB for the high and low pair), which ran the host out of RAM and killed ComfyUI mid-job ("Connection refused"). Scaled 8-bit and GGUF files are left alone. Set `WAN_WEIGHT_DTYPE=default` to turn this off.

## 5.19.2 (2026-11-11)
- Suggested presets: the line under each one names the LoRAs it found with their strengths (it always said "1 LoRA"), and plain notes are grey; only "Still needs" is highlighted.

## 5.19.1 (2026-11-11)
- Models, Downloads: every finished or stopped download has a Remove button. Removing a stopped one deletes the part that was downloaded; "Clear list" does the same for all of them. Finished files stay installed.
- Civitai links for Wan and Krea 2 models default to `diffusion_models` (Civitai files them as checkpoints).
- Preset suggestions cover Krea 2 both ways: the stock model with the Krea 2 LoRAs found in `loras`, and a merged model on its own with the settings from its page.

## 5.19.0 (2026-11-11)
- Console: one way to select many things in every list. Tick boxes on Uploads, Voices, Characters and reference pictures (Files and Jobs already had them), "Select all", Shift-click for a range, a click on a row's empty space, Ctrl/Cmd+A for all and Esc to clear. The actions sit in a bar that stays in view while scrolling.
- Uploads: search by name, filter by pictures / video / audio / not in use, delete or copy the references of the selection in one go. Files in use by a job cannot be ticked.
- Files: "Select all" and Shift-click on the result cards; Jobs: Shift-click and the same keys.

## 5.18.0 (2026-11-11)
- Wan 2.2 (14B) is a second engine for `private_video`, video presets and `create_private_video`. The graph is ComfyUI's own two-model one: the high-noise model does the first part of the steps and hands over to its low-noise partner (found by name). Image to video from a start picture, or text to video with a t2v pair; 16 fps, 480p by default, no sound.
- One Wan clip is up to 5 s (81 frames); longer videos are chained from the last frame like LTX ones, in clips of about 4.5 s. Silent clips are not treated as a fault for this engine.
- "Suggest from installed models" offers a Wan preset with fast settings (6 steps, CFG 1, shift 5) for merged lightning models and standard ones (20 steps, CFG 3.5, shift 8) otherwise, and says which support file is missing.
- The prompt LLM writes Wan prompts as motion, camera and light (no sound), and a rewrite that comes back as anything but plain text is ignored.

## 5.17.0 (2026-11-11)
- Krea 2 is a fourth engine for `private_image` and picture presets (`engine: "krea"`): the stock Krea 2 Turbo graph (8 steps, CFG 1, euler / simple, its qwen3vl text encoder and the Qwen-Image VAE) with a LoRA chain and reference pictures. "Suggest from installed models" offers a preset for it.
- The model downloader accepts civitai.red links as well as civitai.com.

## 5.16.1 (2026-11-11)
- Private tools: the adults-only check is now one narrow question asked on its own (`adult_check`), instead of a "refuse" exit built into the prompt writer and the clip planner. A planner that was allowed to say no used that exit on ideas that state adult ages. A flag from the LLM only counts when it quotes words that are in the idea, and the stop message shows those words. Stated ages under 18 and plain words for a child are caught without the LLM, at submit time, in all four private tools.
- A start picture given to `create_private_video` is looked at by the vision LLM; the job stops if someone in it looks under 18.
- A clip planner that declines falls back to the prompt as written, with a warning, instead of stopping the job.

## 5.16.0 (2026-11-11)
- Longer video. `generate_video`, `private_video` and `create_private_video` take `duration_seconds` up to 60 (`VIDEO_LONG_MAX_SECONDS`). Anything above one clip's limit is rendered as several clips, each starting on the last frame of the one before, and joined into one video. The prompt LLM writes one prompt per clip so the action carries on instead of starting over; the hand-over frame is the sharpest of the last few frames; each clip is checked (black, frozen, silent) and rendered again once if it fails; the sound of two clips crossfades at the join. Lip-sync clips stay single.
- The single-clip limit is a setting: `VIDEO_MAX_SECONDS` (default 10, 5-20). A clip longer than 10 s gets proportionally more of `JOB_TIMEOUT_SECONDS`.
- Colours: pictures and rendered graphics were turned into video with ffmpeg's default BT.601 matrix and left untagged, which players show as BT.709 (pure green read back as 0,215,0; red as 255,23,0). They are now converted with BT.709 and tagged, in `make_graphic`, `edit_video` clips and overlays, tutorial steps and brand-kit logos and cards. Measured error after the change: 2 levels or less.
- Sound of finished videos (`edit_video`, every pipeline that ends in it, `reformat_video`) is levelled in two passes with one gain for the whole programme instead of ffmpeg's one-pass mode, and encoded at 256k AAC.
- Pictures generated for a 1080p frame (explainer scenes, comic panels) are made at 2 megapixels instead of 1 (`PIPELINE_IMAGE_MEGAPIXELS`). Narration and dialogue inside finished videos use VoxCPM's higher-quality setting (`PIPELINE_SPEECH_QUALITY`).
- Brand-kit pass: `medium` preset at CRF 17 instead of `veryfast` at CRF 18, and the video's colour tags are kept.
- Quality check: dark title cards are no longer reported as black picture.

## 5.15.1 (2026-11-11)
- The private picture forms and "Suggest from installed models" no longer list the video and audio models that share ComfyUI's checkpoints folder (LTX, Stable Audio, ACE-Step), or the LoRAs that belong to the built-in engines. Naming such a file outright still works.

## 5.15.0 (2026-11-11)
- Two pipelines for private libraries, built like the other "create" tools: `create_private_image` and `create_private_video`. Give an idea and a preset; the server does the rest.
- `create_private_image`: the prompt LLM writes the prompt in the preset's style (tags or sentences), the server renders several candidates, grades each one (prompt match, anatomy, quality, plus a sharpness and blank-frame check), renders a second round with a revised prompt when the best scores under `PRIVATE_MIN_SCORE` (default 6.5), and refines the winner at a higher resolution. Saves the picture, a sheet of the candidates and the prompt used.
- `create_private_video`: makes an opening picture with the picture pipeline (or takes one you give), animates it with the video preset, checks the clip for black, frozen or silent output, and renders one retake when it finds any.
- Everyone depicted must be an adult: an adults-only negative prompt is always added by the private tools, the prompt writer refuses ideas that describe anyone under 18, and a candidate the grader flags as looking under 18 is deleted.
- With chat access on, MCP clients are offered the two pipelines; the single-render tools stay in the console.
- A pipeline's steps no longer show up as "latest job" in `media_check_job` or in `media_list_jobs`.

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
