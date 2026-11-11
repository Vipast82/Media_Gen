# media-gen roadmap: one-stop media shop (researched 2026-11-08)

Goal: one MCP for music videos, parody music videos, tutorials, explainer/information videos, YouTube Shorts and Instagram Reels, infographics, images with readable text, short films, and funny/parody pieces with voice cloning.

## Where the stack was when this plan was written (v5.4)
Songs (ACE-Step 1.5, LeVo 2), music beds and SFX (Stable Audio 3.0), speech and dialogue with voice cloning (VoxCPM, Breeze), images and edits (FLUX 3 Klein, Krea 2), background removal and upscaling, video clips with audio (LTX-2.3 t2v / i2v / image+audio performance), music videos, stitching, and parody/cover vocals (SoulX-Singer with the word check, smooth mode, auto-tune).

Missing for the new goals: a timeline editor/assembler, captions, a text and graphics engine, vertical reformatting and export presets, a script-to-video pipeline, longer talking-presenter video, multi-shot story video, speech-to-speech voice conversion, and quality checks for text in images.

## The key design rule for readable text
**AI makes the pictures; a layout engine writes the words.** Even the best open models still garble small or dense text (FLUX 3 Klein: short signs fine, small/dense text unreliable; MOSS-Image: hit-or-miss even with layout boxes). So:
- Titles, captions, labels, numbers, lower thirds, chart text and thumbnails are drawn as real text from HTML/SVG templates (headless Chromium, already in the stack via Playwright) over AI art. Pixel-perfect every time, any font, brand colours.
- In-scene text (a sign, a poster in the shot, a comic speech bubble) uses the models built for it: Ming-Image 0.1 Design (MIT, 6B: UI, infographics, posters, real alpha), Krea 2 BBOX (layout boxes, comics, speech bubbles, headline placement; license not stated, check), FLUX 3 Klein for short signage.
- **Text check layer** (like the parody word check): OCR reads the generated image; if the wanted text isn't there, retry with a new seed, and if it still fails, fall back to a template overlay.

## New tools, by phase

### Phase 1: the editing core (unlocks Shorts, Reels, tutorials, lyric videos). DONE in v5.5.0 (make_graphic with animate=true covers animate_graphic).
| Tool | What it does | Built on |
|---|---|---|
| `edit_video` | One timeline: clips with trims, image stills with pan/zoom, text and graphic layers, several audio tracks with music ducking under speech, transitions, speed, fades. Every other pipeline assembles through it. | ffmpeg (+ templates for text) |
| `add_captions` | Word-level captions burned in, Shorts-style (karaoke highlight, pop-in, emoji-free by default), plus .srt/.vtt files. Lyric videos come free: the parody analysis already knows every line's timing. | Parakeet / Whisper word timestamps (Parakeet is already in the singer container) |
| `make_graphic` | Title cards, lower thirds, quote cards, thumbnails, infographic stills, meme frames, from HTML templates with a brand kit (fonts, colours, logo). Transparent PNG option. | Playwright + HTML/CSS |
| `animate_graphic` | Animated text and infographics: counters, bar/line/pie charts that build, timelines, step lists, kinetic typography. | HTML/CSS/JS animations captured frame by frame (MIT tools only; Revideo is MIT if a scene language is wanted) |
| `reformat_video` + export presets | 16:9 to 9:16 / 1:1 / 4:5 with face-aware crop or blurred-fill background, platform safe zones, loudness normalised (YouTube about -14 LUFS), YouTube / Shorts / Reels presets. | ffmpeg + a face detector |
| `check_text` | OCR an image or frame and compare it with the intended text (used by make_graphic and the image tools). | small OCR model |

### Phase 2: script-to-video (explainers, tutorials, information videos, infographic videos). create_explainer_video and create_tutorial_video DONE in v5.6.0 (plus parallel graphics rendering); Ming-Image Design and Krea 2 BBOX still waiting on their ComfyUI workflows.
| Tool | What it does |
|---|---|
| `create_explainer_video` | Topic or script, then the LLM writes a scene plan; each scene is a voiceover line (cloned voice), a visual (AI image, animated chart, text card, b-roll clip or uploaded screenshot), and timing taken from the voiceover. Then captions, music bed with ducking, and export as 16:9 and 9:16 together. |
| `create_tutorial_video` | Upload a screen recording or screenshots plus steps; voiceover per step, zoom-and-pan to the area being explained, callout boxes and arrows, step titles, captions. Also "slides/notes to narrated video". |
| Ming-Image 0.1 Design | Infographic, poster and UI art with text built in (MIT). Template when ComfyUI ships it (in progress per comfyui-wiki). |
| Krea 2 BBOX | Comics, panels and speech bubbles with layout control, for funny comic-style shorts. |

### Libraries and console pass (asked 2026-11-09). DONE in v5.8.0: libraries with a commercial/personal type
created, edited and deleted in the console (tool schemas follow; resync Router after a change), saved characters, and
an ease-of-use pass over the whole console (library picker, grouped Create menu, pipeline steps tucked away).

### Phase 3: story video (short films, bigger music videos). create_short_film and create_presenter_video DONE in v5.8.0 on LTX-2.3, with saved characters as the character bible. LTX-2.5 came later in v5.10.
| Tool | What it does |
|---|---|
| LTX-2.5 upgrade | Open weights (Aug 2026), up to 20 s per generation with Extend, native multi-shot with consistent characters, portrait up to 1080x1920, synced audio, LTX license free under $10M revenue. Vendor says distilled/fp8 runs on as little as 12 GB; measure on the 4060 Ti. |
| `create_short_film` | Script, then a character bible (each character's reference images, voice and look), a shot list, keyframes (Klein edit, up to 10 refs, keeps faces/outfits), shots (LTX-2.5 multi-shot), dialogue in cloned voices, SFX and score, then edit_video. Re-anchor each shot on a fresh keyframe (chaining drifts after 2-3 hops). |
| `create_presenter_video` | A talking host from a photo and a voiceover, for long segments: InfiniteTalk (Apache 2.0, Wan 2.1 14B, 480/720p, about 1 minute image-to-video, unlimited video-to-video dubbing, multi-person). Best on a 2080 Ti in a second ComfyUI, which competes with the LLM; LTX-2.3 performance mode covers short clips today. |

### Phase 4: parody and comedy kit. DONE in v5.7.0: create_parody_music_video, convert_voice (Chatterbox VC, needs the ComfyUI pack installed), create_comic (page + voiced motion comic). Memes and photo-to-clip are covered by make_graphic meme and generate_video i2v. Krea 2 BBOX comics still waiting on its workflow.
| Tool | What it does |
|---|---|
| `convert_voice` (speech) | Say a line yourself, get it back in a registered voice, keeping your timing and delivery. Candidate: Chatterbox VC (MIT). SoulX SVC already covers singing. Seed-VC is archived and GPL-3.0, so skip it. |
| Parody music video | Chain the existing tools: generate_parody_song, then create_music_video, then add_captions in lyric mode. One call. |
| Meme / comic / skit templates | make_graphic meme frames, Krea 2 BBOX comic strips, photo-to-clip "comes to life" shots (LTX i2v), reaction cuts, sound-effect hits. |
| Consent rule | Cloned voices and likenesses only of people who agreed (yourself, household, friends who said yes, original characters). The LTX license also bans impersonating people without consent and asks for AI labels on public output. |

### Cross-cutting
- **Projects and brand kits:** DONE in v5.11.0 (projects group jobs and files; brand kits set colours, fonts, captions, logo, intro/outro).
- **Quality layers:** DONE in v5.11.0 for loudness, peaks, black/frozen picture, silence, OCR text read-back and a key-frame contact sheet; the word check (parody songs) was already there. Caption accuracy vs script is still open.
- **Router chat attachments:** media-gen side DONE in v5.11.0 (JSON upload); the Foundry Router change is the prompt in docs/foundry-router-attachments.md. Router side done 2026-11-11.
- **Hardware:** one job at a time on the 4060 Ti; Phase 1 tools are CPU-bound and can run beside a GPU job.

## Not worth adding now
- MiniMax H3 / Pika H3 Flex / P-H3-Image: license excludes the US (and 210 GB base).
- Qwen-Image 2.1 and its LoRAs: research/non-commercial license.
- Wan 2.6+ / Wan 3.0: hosted only; Wan 2.2 is the newest open Wan.
- Remotion: free for individuals and teams up to 3, but automated rendering ties into its license and telemetry; the HTML/ffmpeg route avoids that.

## Sources
- Image/video landscape: kombitz.com weekly roundups (Oct 24, Oct 31, Nov 7 2026); animfinalv2.com "ComfyUI's October builds"
- MOSS-Image test: mindstudio.ai/blog/moss-image-5b-tested-realism-text
- FLUX 3 Klein text test: mindstudio.ai/blog/flux-3-klein-image-tests
- Ming-Image 0.1 Design: comfyui-wiki.com/en/models/ming-image/ming-image-0.1-design
- Krea 2 BBOX: huggingface.co/jimmycarter/krea2-turbo-bbox
- LTX-2.5: ltx.io/llm-info
- InfiniteTalk: github.com/MeiGen-AI/InfiniteTalk
- Revideo: github.com/redotvideo/revideo; Remotion license FAQ: remotion.dev/docs/license/faq
- Seed-VC: github.com/Plachtaa/seed-vc

## LTX-2.5 on a 16 GB card (tested 2026-11-10 on an RTX 4060 Ti: 430 s for 5 s at 720p; the default engine since v5.10.0)
- Official ComfyUI files (Lightricks/LTX-2.5, gated; ComfyUI templates video_ltx2_5_t2v / _i2v / _flf2v): distilled
  transformer comfy-int8-convrot 21.5 GB (diffusion_models), Gemma 4 12B with-proj int8-convrot 15.4 GB
  (text_encoders), video VAE 1.47 GB + audio VAE 0.36 GB (vae), spatial upscaler x2 1.0 GB (latent_upscale_models).
  NVFP4 is Blackwell-only. No GGUF needed. The console's Models page can fetch them ("Models for a ComfyUI template").
- Measured: 13 GB VRAM, about 16 GB of ComfyUI's own RAM plus reclaimable file cache.
- Still open: LTX-2.5 lip-sync (needs an official image+audio graph), 10-20 s shots with Extend, native multi-shot.
