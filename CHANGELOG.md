# Changelog

## 5.29.0 (2026-12-04)
Everything from the December research review that can be built without new models or a ComfyUI upgrade, plus
vehicles for the racing game. Includes 5.28.22. Rebuild media-mcp **and** the rig image (media-rig). No new models.
- **`build_vehicle` (new tool)**: a generated car (or kart, truck, buggy) becomes a Roblox-ready vehicle in the rig
  service's Blender (about a minute, no GPU):
  - The body is lined up (front = the drawing's front view), scaled to `length` studs and stood on the ground.
  - The axles come from the side profile of the outer side panels, sampled over every triangle. Two cases are
    covered: the wheels' ground contacts (a body generated with wheels; the radius comes from a circle fit on the
    wheel's lower outline) and the raised wheel arches (a body generated without wheels, e.g. after
    `fix_views={"all": "remove the four wheels; leave empty wheel arches"}`). `front_axle`, `rear_axle`,
    `wheel_radius` and `wheel_width` override; when nothing is found, the wheels are guessed and the notes say so.
  - A clean arch is cut for each wheel (Blender exact boolean; this also removes fused wheels). The new faces take
    the darkest colour of the body's own texture, so the body keeps one material.
  - Four procedural wheels are added (tyre, sidewall, rim with `spokes`, hub; a 4-colour atlas; `rim_color`,
    `tyre_color`): Body, Wheel_FL, Wheel_FR, Wheel_RL, Wheel_RR, each wheel with its pivot at the hub and its axle
    across the car.
  - Options: `symmetrize` ("left" / "right") copies one half of the body onto the other side; `flip` turns the car
    end for end.
  - Gives .glb + .fbx, **CarSetup.lua** and a JSON report. CarSetup.lua is a Roblox Script for the imported Model.
    It builds a prismatic + spring suspension, servo steering on the front knuckles, hinge motors on physical
    cylinder wheels (the meshes welded on as visuals, no collision with the body) and a VehicleSeat if none, and
    drives the car from the seat. It is tuned by Model attributes: MaxSpeed, Torque, SteerAngle, Drive
    AWD/RWD/FWD, SuspensionTravel, SpringStiffness, Friction, InvertDrive, InvertSteer.
  - Checked in Blender on two test cars, one with fused wheels and one with empty arches: axles within 1 % and
    radius within 3 % of the true values. The Luau script has **not been run in Studio yet**.
- **Stray pieces removed (`drop_strays`, default on)**: small pieces floating apart from the game model (under 3 %
  of the surface and more than 2 % of its size away) are deleted from the game .glb's triangle list. The notes say
  how many; the detailed .glb keeps them.
- **MCP**:
  - `media_check_job(wait_seconds=0-60)`: the server waits for the job instead of the client polling.
  - A second check of an unchanged running job within 30 s gets a "STOP: ... check again after HH:MM" line.
  - A job id that isn't one is answered with "not a job id from this server; never make one up".
  - Results that name job ids carry `structuredContent` (job_id, status, progress, files with URL and MIME type,
    error, warning, notes; `{"jobs": [...]}` for several) for clients on protocol 2025-06-18 or later. Older clients
    (Foundry Router's SDK 1.9) get the same text as before.
  - Optional `MCP_TOKEN` (bearer, or X-API-Key) on /mcp, /sse and /messages; unset = open as before. `SERVE_SSE=0`
    turns off the legacy SSE transport.
- **Webhook**: `X-MediaGen-Timestamp` and `X-MediaGen-Signature-V2` (HMAC-SHA256 of "<timestamp>.<body>") for
  replay-safe receivers; the original `X-MediaGen-Signature` is unchanged.
- Hi3D licence line corrected: its outputs are free to use and sell. The scale licence and the "Powered by Hi3D 1.0"
  notice apply to products that ship Hi3D itself.

## 5.28.22 (2026-12-04)
Fixes from the second Animal Uprising comparison (Gus's second face, the oil cauldron's hollow wall) and the
quad-remesh request. Rebuild media-mcp **and** the rig image (media-rig). No new models; no ComfyUI change.
- **Colours painted from the drawings (`paint_views`, default on for sheets and views)**: the texture model blends
  every view into every surface (Pixal3D's multi-view conditioning averages the views without a visibility test), so
  Gus got a faint second face on the back of his head, his face frowned where the sheet smiles, and the mirror's
  wooden back came out grey. After the game model is baked, each framed drawing is now projected onto the surfaces
  it can see: the model's silhouette from that side is fitted to the drawing's outline (scale and offset), a drawing
  whose outline doesn't match (under 0.80 overlap: a mirrored or wrong view) is left out, a texel takes a drawing's
  colour only when that view sees it (depth test, facing, away from the outline's edge), the most head-on drawing
  wins (cos^4 weights), and surfaces no drawing sees (top of the head, underside, the undrawn side) keep the model's
  own colours with a soft border. CPU only, about 5-10 s per model; every other map (normal, AO, metal/rough) is
  kept. The notes give each view's outline match and how much of the surface was painted.
  `paint_views=false` turns it off. New module texproject.py.
- **`fix_views={"all": "..."}`**: one change for every view (e.g. "remove the stone wall around it; keep only the
  cauldron on its stand" for a device drawn built into a wall, which otherwise comes out as a hollow shell).
  fix_views (per view) is new in this release too: FLUX 3 Klein redraws the named views so they agree, then the
  model is built from all of them; the redrawn views are kept as <view>_fixed_png.
- **Quad remesh (`convert_3d_model(remesh="quad")`)**: Blender QuadriFlow rebuilds the model as an all-quad mesh
  with even edge flow (after fusing it into one closed surface and fitting the result back onto the original's
  surface), new UVs, and the original's colours and surface detail baked on as a colour map and a normal map
  (Cycles, selected-to-active). `remesh_triangles` (default 10000, about 5000 quads), `bake_size` (512-4096, default
  1024). The remeshed GLB is always returned, plus any FBX / OBJ / STL asked for. A skeleton is removed (rig the
  remeshed model again). About 30 s for a 20k-triangle model on the rig service's CPU.
- rig service: the convert kind takes `remesh`, `target_faces`, `bake_size`; baked maps are saved and packed so the
  FBX embeds them too.

## 5.28.21 (2026-12-04)
Fixes from the first Animal Uprising comparison (King, wolf, mirror, Gus, warhammer, oil cauldron, gate). Rebuild
media-mcp only.
- **Gate (walls sheet)**: OCR had "read" the tier-2 gate's Z braces as text ('IZSI', a box over the whole gate), which
  masked the gate out, so the label took the next row's drawing. Only confident lines of ordinary text height now
  count as text. A sheet's rows caption their drawings on the same side, so a clearly captioned row never takes a
  drawing from the other side (the next row's), and drawings that touch across a row are cut at the label's column
  sooner. All three tiers now read right (wall panel / gate closed / gate open each).
- **A name that matches several objects** ("gate closed" on every tier) is refused with the numbered matches and
  their rows instead of quietly taking one; listings show the row when a sheet has several.
- **Warhammer**: a single drawing named by a section title ("FULL TANK WARHAMMER") takes the drawing nearest the label
  (the hammer under the title), not the biggest one nearby (the Barbarian's back view above it).
- **`skip_views=["back"]` / `["side"]`** for sheets: leave a drawing out when the drawings disagree (the wolf's back
  view sweeps the tail to one side while the side view has it straight back, which gave two tails; the cauldron's
  side view is drawn tipped, which broke the shape into shards).
- **Loose pieces**: the notes count small pieces floating apart from the model (the stray chunk by the wolf's paw),
  and a model that comes out in many large loose pieces gets a warning that suggests skip_views.
- Checked on the 16 sample sheets (no other reading changed) and the five sheets from the comparison.

## 5.28.20 (2026-12-04)
R15 skeleton option for rig_3d_model. Rebuild media-mcp and the rig image (media-rig).
- **`rig_3d_model(skeleton="r15")`**: for humanoids, when the user or the chat asks for R15 / Roblox's standard
  animations. UniRig still finds the skeleton; Blender then reads it as a humanoid (the lowest leaf bone on each side
  and where their paths meet are the legs, the path from there to the highest leaf is the spine and head, the
  spine's side branches that reach furthest out are the arms; knee, ankle, elbow and wrist picked along each limb by
  length, a collarbone recognised) and builds Roblox's standard R15 skeleton in its place: Root > HumanoidRootNode >
  LowerTorso > UpperTorso > Head, upper/lower arms and hands, upper/lower legs and feet, with the hips (LowerTorso and
  Root) at the origin and the Head bone up to the top of the model.
- **Weights that follow the surface**: each body-part bone claims the ring of surface around it, and every vertex
  takes the parts nearest along the mesh (welded, so UV seams don't cut it), blended over a short distance at each
  joint, at most 4 per vertex. A limb only reaches as far as its own thickness, so a tail lying against a thigh or a
  big cheek next to a shoulder goes to the torso or head it grows from; hands keep what they hold (a staff, a fan).
  If that can't reach every body part, UniRig's own weights summed per body part are used, and the notes say which.
- **15 body-part meshes**: the model is cut into LowerTorso_Geo, UpperTorso_Geo, Head_Geo, ... each face to the part
  that moves most of it; every part keeps the shared weights, so the seams bend together. FBX and GLB as before.
- A skeleton that isn't a humanoid is refused with the reason (no pair of legs, an "arm" that reaches the ground like
  a four-legged animal's front leg, shoulders not above the hips); the rig job now passes Blender's own reason on
  instead of "exit 2". `skeleton="auto"` (default) is the UniRig rig as before.
- Tested on the three UniRig rigs from the server (BS-KING, the Baroness, the fox mascot): all mapped, every body part
  weighted, tails, hats, ears and a held fan on the right parts (checked on plots of the parts and of a posed rig),
  re-imported from the FBX and GLB with 17 bones and 15 skinned meshes; a four-legged skeleton is refused.

## 5.28.19 (2026-12-04)
Direct3D-V3 refiner for 3D models: the back and sides of a sheet model are refined from their own drawings. Rebuild
media-mcp, and install the ComfyUI add-ons once (comfyui/addons/README.md). New model files: about 6.2 GB
(Direct3D-V3 INT8 stages 512 and 1024, 2.8 GB; Meta's DINOv3 ViT-H+ encoder, 3.4 GB, gated) plus 1.4 GB for detail 1536.
- **generate_3d_model `refiner`**: `auto` (default), `hi3d` or `direct3d`. Hi3D 1.0 only sees the front picture.
  Direct3D-V3 (DreamTech, MIT; MostAadTech's INT8 weights) takes the front drawing and the back and side drawings of
  a sheet or views: each surface patch follows the view that faces it, so the back (cape, tail) and sides are
  refined from the drawings instead of being guessed. `auto` uses it for sheets and views when it is installed;
  otherwise Hi3D, with a note saying what Direct3D-V3 still needs. `direct3d` works on a single picture too.
- The Direct3D-V3 graph: Pixal3D multi-view (or TRELLIS.2 / Pixal3D) coarse shape, two solid remeshes, then
  Direct3D-V3 Refine Mesh (Multiview) at 512 then 1024 (or 1536), 15 steps, guidance 4, with the cut-out masks (no
  second background removal), then media-gen's MediaGenFitMeshBounds puts the mesh back in the coarse mesh's frame
  for the texture bake and the game version (unchanged).
- **Hi3D fallback**: if a Direct3D-V3 run fails in ComfyUI (out of memory, a node error), the same job refines the
  model again with Hi3D and the notes say why. An explicit `refiner="direct3d"` fails instead.
- **ComfyUI add-ons** (`comfyui/addons/install.sh`, run once in the ComfyUI container): visualbruno's
  ComfyUI-Direct3D-V3 at a tested commit; its two CUDA extensions built for this ComfyUI (Python 3.12, torch 2.14,
  CUDA 13.0, on Debian bookworm); a flash-attn stand-in on PyTorch's own varlen attention (flash-attn has no build
  for torch 2.14 / CUDA 13; checked against plain attention to 4e-7); the node pack's Python packages with torch and
  numpy held; and ComfyUI-MediaGen (the fit node).
- The 3D form lists the Direct3D-V3 files: as required with `refiner="direct3d"`, as optional for a sheet with
  `auto`. They download into `models/direct3d_v3/Direct3D-V3-INT8/` like any other file; the DINOv3 encoder needs
  Meta's licence accepted on Hugging Face and a token under Models > Tokens. /health has a `3d_refiner_direct3d`
  line; the graph check lists the Direct3D-V3 graph as "optional, add-on nodes not installed" until the add-ons are in.
- Tested: the graphs (sheet with 2 and 4 views, single pictures, Hi3D) pass ComfyUI 0.42.0's validator with the real
  node packs loaded; the refine and fit nodes run with a stand-in pipeline; the bench covers auto with and without
  Direct3D-V3, the refusal, the multi-view graph, the fallback and the forced failure. Not run on a GPU here.

## 5.28.18 (2026-12-04)
Uploads without scripts: one identity per file, named and searchable, for people and MCP agents alike. Rebuild
media-mcp only.
- **One file, one reference.** The same bytes always get the same `upload:<hash>_<name>` reference, whichever way they
  arrive (console, upload page, Router attachment, multipart or JSON). Uploading again is harmless and returns the
  same reference; a later upload from a folder improves the stored name.
- **Folder uploads.** The console's Uploads page and the /upload page take a whole folder (button or drag and drop);
  the reference keeps the folder name (`bs_king_concept_v2_production`), non-media files are skipped quietly.
- **Uploads are searchable.** Every uploaded picture is read once in the background (OCR), and `search_library` finds
  uploads by name or by the words printed on them ("King Coon boss" finds the BS-KING sheet). Pictures uploaded before
  5.28.18 are read once after start-up. The Uploads page shows each file's path and the words found on it.
- **MCP instructions** tell agents how to get a file in without pasting it: chat front ends attach it (the Router
  uploads attachments), and an agent with a shell sends `curl -F file=@<path> <server>/upload` (with
  `;filename=<folder>/<name>` to keep the folder name), then uses the reference. `tools/upload_concepts.py` still works
  but is no longer needed.
- The framed views a sheet model makes are kept apart from the uploads list.

## 5.28.17 (2026-12-04)
3D models from concept sheets. Rebuild media-mcp only; the first job downloads Pixal3D's multi-view model (5.6 GB,
MIT) from the console's Models page or the tool form.
- **generate_3d_model takes a concept or turnaround sheet** (`sheet=`) or separate views (`views={"front", "left",
  "back", "right"}`). The drawings labelled FRONT, SIDE (or LEFT / RIGHT) and BACK are found by their labels (the
  server's OCR), cut out on their own panel's background, framed alike (one scale, each centred on its own box) and
  given to ComfyUI 0.42's Pixal3D multi-view conditioning, so the sides and back come from the drawings instead of
  being guessed. Hi3D still refines the shape from the front view; texture, game version and Roblox limits are as
  before. The views used are saved as `views_png`; the notes say which drawings were used.
- **Side views**: which way the SIDE drawing faces decides whether it is the character's left or right side (auto,
  or `side_view="faces_left" / "faces_right"`); the note says which was used.
- **Sheets with several objects** (prop sets, stations, wall tiers, a hero's accessory views): a character sheet uses
  its main turnaround when it is much bigger than the rest and lists the others; otherwise the tool refuses at once
  with a numbered list. `object=` picks one by number or title, `object="all"` queues one job per object, and the
  label of a single drawing without views (a module such as "STONE WALL BLOCK", an accessory such as "TANK VALVE HELM")
  builds that one picture with the one-picture pipeline.
- Labels above or below drawings, "WALL PANEL (FRONT)", "SIDE VIEW" read as "SIDEVIEW", panel header bars and drawings
  touching across a row are handled. Tested on 15 of the Animal Uprising sheets: every character, NPC, enemy, boss,
  the castle, lantern, chompy trap and the four hall stations read correctly; the walls sheet's lower tiers still mix
  rows (pick its objects by number).
- `tools/upload_concepts.py`: uploads every concept sheet under a folder (standard-library Python) and lists their
  `upload:` references; `--queue` also queues one model per sheet.
- Graph check: a multi-view case; the multi-view graphs pass ComfyUI 0.42.0's own validator.

## 5.28.16 (2026-11-29)
Fixes from chat test round 17 (5.28.15). Round 17 passed comic take 2 (no twice-drawn character), both films' lines
(every word heard, -20 dB each), the narrator film's off-screen handling (no Narrator reference picture, the fox never
mouths the narration), and Victor watched both films with no lip problems. Rebuild media-mcp only.
- **A scene's unnamed figure** ("a black shape dives in from above"): before the panel is drawn, the local LLM is
  asked which cast member not named in the scene it is; the words are replaced by that name (note: "\"a black shape\"
  in the scene was taken to be the Bat"), so the figure is drawn as the bat and the cast check expects it. The
  redraw's rewrite gets the other cast too and is told an unnamed figure is never a named character; a rewrite that
  drops the figure without naming one of them is turned down (round 17: it became the owl diving, so the owl was
  drawn twice and the bat not at all).
- **"the Bat is missing from the picture"** when a cast member of the panel (named in the scene, a speaker, or the
  unnamed figure) isn't drawn.
- **An extra copy under the lettering**: the page reports every bubble's box; an extra whose box is fully under the
  bubbles gets "the extra Bat the picture model drew is hidden under a bubble" instead of "drawn more than once". The
  placement also prefers to cover an extra that couldn't be painted out.
- **Tails, after every bubble is placed**: each tail is routed, then any that crosses a face, ends under a bubble or
  nearer someone else, is half hidden or very long, or whose bubble sits on another character's body nearer that
  character's head, moves its bubble (next to its speaker first, then anywhere in the panel), and every tail is routed
  again after each move, up to three passes. If bad tails are left, the panel is lettered a little smaller once or
  twice when that fixes more of them. Shouts count their own burst as part of the bubble when measuring how much of a
  tail shows.
- **A bubble whose speaker wasn't found** points into empty picture, at least a head-box width from every character
  found (round 17: the owl's "WINGS!" ended on the fox's ear). Notes for any that can't, and for a bubble left on
  another character's body. Replay of round 17's two pages with their real head boxes and panel shapes: 28 of 28 tails
  end at their own speaker (or clear of everyone when the speaker wasn't found), none hidden, none under a bubble,
  none crossing a face. Two bubbles in take 1's crowded panels ("Then let us listen carefully!" and "Squeak! Free
  cards!") found no free room off another character's body and get the new note.
- **sound.txt** records each clip's voice check, the off-screen lines' clips included: "off (the line plays); checked
  first: voice-like 0.0 s", and the retake with which take was kept.
- **Films**: an on-screen speaker keeps its mouth free and faces the camera for its line ("holds a map in its teeth and
  walks away" becomes "holds a map in its paws and faces the camera", with a note); "over-shoulder" framing in a shot
  with one character becomes "close-up from behind the Fox" (or a medium close-up when that character speaks). When
  media-gen writes the script, each dialogue shot is made long enough for its line and the other shots shorter, to
  keep the length asked for. A film more than 10% over its asked length says why: "40 s, 10 s over the 30 s asked: the
  spoken lines are longer than their shots".
- **create_comic and lists**: a list given where text is expected (a scene, a description, a bubble's text) is joined;
  a list of speakers takes the first; a panel's characters given as one string is split. Anything else that isn't
  text is refused naming the parameter.
- **transcribe_media** drops a word that overlaps the next word and repeats it ("the The", "it It" from the second
  listen spanning the pause before a sentence).

## 5.28.15 (2026-11-28)
Fixes from chat test round 16 (5.28.14). Round 16 passed the voice lines (every word, lead-in, levels -20 dB each), no
talking without a line (Victor watched: no lip-sync problems or gibberish), the tail notes, and both comics' clean-ups.
Rebuild media-mcp only.
- **The fallbacks for a twice-drawn character didn't take effect**: a third drawing with the same count of extras was
  taken as better (an equal count compared with fewer words or balloons), so it replaced the panel with the same
  problem and no note said so. Now it must have fewer extras; otherwise the note says "a third drawing had it too".
  The crop needs every kept head whole inside it (a crop line would have cut the kept bat's head), and the log says
  which fallback ran or why it was skipped. Notes read "the extra Bat cropped off at the panel's edge" or "drawn a
  third time to get rid of the extra Bat". Bench (stand-ins for the picture model and checks): central extra -> third
  drawing kept; edge extra -> cropped; nothing helps -> both reasons in the note.
- **Tails that cross a face, end under another bubble or nearer someone else move their bubble** next to the speaker
  (above, beside or below its head, wherever it fits clear of other bubbles and faces) and are routed again; a long
  tail, or one mostly behind other bubbles, moves only for a clearly better route. The notes stay for any that still
  do. Replay of round 16's take 1 with its real head boxes: 16 of 16 tails end at their own speaker, none hidden or
  crossing a face (the solitaire whisper, "I wrote the rule down!" and "Then let us listen carefully!" were the three
  in the round).
- **Lines spoken off screen** (a narrator, or a character the shot doesn't show): the clip is made like a shot without
  a line (no lip-sync to the line, mouths closed, and the voice check with one retake), with a note. A narrator, or a
  character never in a shot, gets no reference picture.

## 5.28.14 (2026-11-28)
Fixes from chat test round 15 (5.28.13) and Victor's look at film 2. Round 15 passed transcribe_media's second listen
(round 14's three lines found), the wordless rule, film 2's lines and length, the film sound, and both fox comics'
clean-ups. Rebuild media-mcp only.
- **Lips moving with no sound** (42696c23a5e0 shot 4, Victor): the video model made the badger talk in a shot with no
  line; its babble was muted, so his mouth moved in silence before his real line in shot 5. Shots without a line now
  tell the video model that nobody talks and mouths stay closed, and each such clip is checked for voice-like sound
  right after it is made: over 0.6 s, the clip is made once more on another seed with the closed-mouth wording first,
  and the take with less of it is kept, with a note.
- **Paint-outs that drew the character again** (3 of 8 panels): the area is first filled with the scene around it
  (smeared in), then repainted at 0.8 strength with a background-only prompt and a mask grown past the figure, so the
  fill has no fur or wing to continue. When that fails, an extra at an edge is cropped off (if no main head goes and
  65 % of each side stays), else the panel is drawn a third time with one of each character. Notes say which.
- **Tails**: crossing any other character's face costs three times what it did and their bodies are avoided where
  there is another way; a tail whose tip ends under another bubble is avoided. The page measures what shows of each tail
  (not under another bubble or its own burst): under half, or its tip covered, gives "tails mostly hidden" with the
  panel and bubble, and "tails that cross another character's face" names any that do.
- **Voice lines**: 0.15 s is kept before the first sound plus a soft 0.1 s lead-in ("Jackpot!" began at "pot"); a take
  whose first or last word (4 letters or more) is missing or heard wrong is made again; every line is levelled to a
  -20 dB mean with its peak under -1.5 dB (a deadpan line sat 15 dB under an excited one).

## 5.28.13 (2026-11-28)
Fixes from chat test round 14 (5.28.12). Round 14 passed fox take 2 and the bookshop (rows rule, paint-out reasons,
bell to sfx), the owl's shout tail and the film's sound records. Rebuild media-mcp only.
- **The film's lines were there** (e3e1aa1077ba; Victor heard all three, scratchy but understandable). Each line file
  transcribes as its script without the voice filter ("Oh! What is this?", "The treasure is that way!", "The whole
  world!"); the voice filter (Silero VAD) didn't take the high, squeaky voice for speech, so transcribe_media said
  "No speech found". transcribe_media now listens a second time without the filter (files up to 20 min) and keeps
  what Whisper rates as speech: on the three lines joined, "(nothing)" before, all three lines after.
- **Rough voices**: "squeaky", "shrill", "scratchy", "raspy", "croaky", "gravelly", "breathless", "hoarse" are left out
  of voice descriptions and deliveries sent to the voice engine; "hushed" becomes "softly".
- **The read-back counts a take it hears nothing in as missing every word** (it used to pass), and a take with under
  half its words heard is made again; the better take is kept, and a note says when a line still can't be made out.
- **Pale patches where words were blended** (fox baa648d956ad: moon-like blobs in panel 4, a grey patch in panel 2,
  which the balloon-shape finder skipped as round, cream-coloured shapes): every area where words were found is
  checked for a patch much brighter than its surroundings, which is repainted from the scene with a background-only
  prompt. Bench on the real panels: the two blobs and a smaller one in panel 4 and the patch in panel 2 found; plain
  ground not.
- **Paint-outs**: the first try's box is larger (22 %), and after a paint-out the vision model is asked whether the
  filled area shows an animal, person, creature or face (round 14: a grey seal-like creature); if so it is filled
  again with a background-only prompt, or the paint-out is turned down with that reason.
- **Tails** end further into the speaker's head box (28 % of its short side, at most its middle), and a tail mostly
  hidden behind other bubbles or its own burst is named in a note.
- **Films**: a story or tone asking for no words ("wordless", "silent", "no dialogue") gets no spoken lines, with a
  note, and those words are kept out of the score's prompt; the shots are scaled to fill the length asked for
  (round 14: 24 s of shots for 30 s).

## 5.28.12 (2026-11-28)
Fixes from chat test round 13 (5.28.11). Round 13 passed the explainer (narration = script, 82 of 82 words, no
"Air."), the bookshop (rows, all tails joined and reaching their speaker) and the film's sound records. Rebuild
media-mcp only.
- **Blank balloons after the paint-out** (345b2ac20b9d panel 4): words in a drawn balloon were blended into the
  balloon, which left the shape (one empty, one with blurred letters); the outline check missed them because the
  outlines were blurred too. Now a pale surface under drawn words gets its outline and tail in the repaint mask; words
  inside a balloon shape aren't blended; and balloon_shapes() finds balloon shapes left over (pale, rounded, not a
  card or sign, not a full disc, not touching the picture's edge, inside the areas first masked) and repaints them
  whole. Bench on the real panel 4: both shapes found, none found on the other 13 panels from rounds 12-13 within
  their word areas; none left after the whole-balloon repaint.
- **Twice-drawn characters**: the paint-out tries twice (the second with a bigger box and more room kept around the
  main heads), cleans words a paint-out drew, and the note always says why an extra stayed ("the cast check still
  counted Bat x2 after the paint-out", "painting it out also took the Fox away", "the cast check didn't answer", ...).
  The log names the heads kept and the extra boxes.
- **Tails**: a shout's tail is always longer than its jagged burst (the owl's "...What was that?" was beside the owl
  and its short tail was hidden under the burst), and that length is part of choosing the aim; tails end a little
  inside the speaker's head box instead of at its edge (a loose box left "THIEF!" at a second bat's ear). Every tail's
  end against its speaker's box is logged, and a note names tails that end short. Replay of round 11's fox page: 16 of
  16 tails end in their own speaker's box.
- **A take that leaves out scripted words is made again** once on another seed, and the better one kept (round 13:
  the film's line01 never said "Look!"; the read-back didn't cut it, the take didn't have it). The notes say so, and
  name scripted words still not heard. Bench (espeak takes through the real read-back): line 1 without "Look!" was
  made again and the full take kept.
- **Film mix**: the sound effects dip about 8 dB under every spoken line. The finished film's transcript also checks
  that each scripted line is heard; one that isn't gets the effects and music lowered further under it and the film is
  mixed again once, with a note if the recogniser still can't pick it out. (Victor: round 13's last line is audible in
  the film; the recogniser lost it under the tin lid and the score.)
- **Effect prompts**: breathing, panting, wheezing, snoring, sniffing, coughing are dropped like laughs.

## 5.28.11 (2026-11-27)
Fixes from chat test round 12 (5.28.10). Round 12 passed the film (no babble, -14.0 LUFS; Victor: no gibberish, music
under it, lip sync right), both fox comics and the explainer's music. Rebuild media-mcp only.
- **The explainer's narration said "Air." three times** (1d4e70d8de93): measured on the job's own line files, lines
  3 and 4 begin with "air." and line 2 with a short sound before "First, fuel."; line 1 is clean. Lines 2-4 clone line
  1's take, which was trimmed tight after "...Fuel, Heat, and Air.", and the voice engine carries on from the end of
  its reference. Now: (1) a take used as a voice reference gets half a second of silence after it (narration and
  comic/film character voices); (2) every voice line is read back with speech recognition and words that aren't in
  its script are taken out: before the first scripted word or after the last, cut at the pause (found in the sound
  itself, since recogniser timings at a file's start are loose); after a sentence end inside the line, silenced; a
  short sound then a pause before a line whose remainder still says the whole script is cut. Bench on the round 12
  lines: lines 2-4 cleaned, line 1 untouched; the joined narration transcribes as the script, with VAD on and off.
  Applies to explainers, tutorials, presenters, motion comics and films. The notes say what was taken out, or "voice
  lines read back: no words outside the script (N of M line(s) checked)".
- **The voice check counts both directions**: words heard that the script doesn't have make it a warning ("adds N
  word(s) the script doesn't have: ..."); a lone small word the recogniser slips in (a, the, and, uh) doesn't count.
- **Tall narrow comic panels** (bd86378c9211: rows [3] on a portrait page, three 1:4 columns; the speaking badger cut
  to a sliver): rows that would make panels thinner than 1:2 or wider than 3.2:1 are replaced with the default layout
  (portrait, 3 panels: rows [1, 2]), noted. The panel picture's crop is aimed at the speakers' heads instead of the
  picture's centre (at the first speaker when they are further apart than the panel shows), and a speaker the crop
  still leaves out is named in a note.
- **Comic tails**: a tail's base sits on its bubble's own outline (on tall thin bubbles it stuck out past the oval and
  looked like a separate triangle), and a tail always reaches its speaker however far (it was capped at 0.9 of the
  panel's short side: round 12's "Seize the winged pickpocket!" ended by the bat).
- **Drawn words left on panel pictures**: the last-resort fill now goes by how tall the words are where the page
  shows them (16 px or more), not by a share of the picture height (the tall panel showed its picture 2100 px high,
  so 1 % words still read as letters).
- **Voices in film sound notes**: parts of a sound note that are a voice (laugh, chuckle, sigh, gasp, ...) or name a
  character are dropped from the effect prompt (round 12 shot 7: "soft chuckle from Barnaby" was made and its voice
  cut out of both takes); the writer's rule says so too.
- **A thing as a comic speaker**: a bubble from a bell, a phone, a door and the like with a short sound line
  ("TING-A-LING!") becomes the panel's sound effect instead of a character with guessed looks, noted.
- **Explainers, tutorials, presenters and motion comics** have a "sound: music instrumental, checked: ..." note like
  the film's, and a note when the music couldn't be made.

## 5.28.10 (2026-11-27)
Victor's check of the round 11 film's sound (fb9310d5bfdb, made on 5.28.8). Rebuild media-mcp only.
- **What that film's sound was**: the spoken lines and the sound effects were right and on cue; the clips' own sound measured clean. The gibberish was the score: 25 of its 38 s were sung, voice-like babble, so there was no real music either. 5.28.9 already makes every score instrumental and checks it; this release makes sure every shot's sound is asked for, made and accounted for.
- **Every shot gets a sound**: the film writer must give each shot a sound note (natural sound of the place, never music or voices). A shot with none gets the place's ambience from its scene ("natural ambience of the place: ..."), so there are no silent gaps between effects.
- **sound.txt in the _parts folder**: for each shot the line, the sound note, the exact effect prompt sent, whether it was made, its voice check and takes, and what happened to the clip's own sound; and the score's prompt and check. One note sums it up ("sound: N spoken line(s), X of Y sound effects, instrumental score, checked: no singing ...").
- **A film without music says so**: if the score can't be made, the notes say the film has no music.
- **The transcript check ignores the recogniser's guesses**: a word heard outside the lines only counts where the speech detector also hears voice-like sound (babble does; Whisper's invented "You" over music doesn't), so a clean shot isn't muted for nothing. A shot muted because of the transcript is named as such in the notes and sound.txt (it used to be called babble).

## 5.28.9 (2026-11-27)
Fixes from chat test round 11 (5.28.8) and Victor's report of gibberish in the film. Rebuild media-mcp only.
- **Voices in the film's music**: the score of the round 11 film (fb9310d5bfdb) had voice-like singing for 25 of its 38 s (the speech detector on the job's own files; the clips and the sound effects measured clean, so 5.28.8's fixes held). The score prompt "cinematic film score, ..., emotional, no vocals" went through the prompt expander, and an encoder reads "no vocals" as vocals. All background music and film scores (producer.gen_music: films, explainers, tutorials, motion comics) now use a literal instrumental prompt (the words about vocals removed, instruments named, the expander off) and are checked with the speech detector: more than 1.5 s of voice makes a second take on a new seed; if that one has it too, the vocals are split off with the singer service (Mel-Band RoFormer) and only the instrumental is kept, or without the singer service the music is kept 8 dB quieter; noted.
- **The finished film is transcribed** before it's delivered: words outside the scripted lines' time windows mute the video model's own sound in those shots and the film is mixed again once; words still heard are named in a note with their shots.
- **Film loudness**: with the limiter after it, the levelling step may go up to 0 dBTP (its -1.5 ceiling made linear mode give up gain: round 11 measured -15.1 LUFS for -14), and one more pass runs if the result is still more than 0.7 LU low.
- **Crowded comic panels** (replayed on round 11's fox page with its real head boxes and lines): tails always reach their own speaker, running behind other bubbles where the way is blocked, with the route that crosses the fewest bubbles and doesn't end near someone else's head; tails drawn behind all bubbles. When a panel has no room off the faces, covering a face now counts far more than being near the speaker, the lettering may shrink to 0.4 first, and the keep-off-earlier-tails rule is dropped before a face is covered. Replay: 16 of 16 tails reach their speaker (round 11: 5 wrong); the two shouts in the two most crowded panels still touch the edge of a face (round 11: one covered the owl's whole head).
- **Extra copies painted out around the main characters**: the main characters' heads are kept out of the paint-out mask instead of skipping the paint-out (round 11 panel 2's big extra-bat box reached the hedgehog's head); a box over most of the same character's main head is left, and the note says why. A cast member the panel's scene names joins that panel's cast (round 11 panel 4: "the bat's silhouette" in a panel cast without the bat became two bats).
- **Comic estimate** refit on round 11 (about 6 min a busy panel, 2.5 a plain one, 1 per character reference).
- Panel pictures: a thin paper-coloured strip on one edge is cropped, and a drawn frame line inside a cropped band goes with it; the last-resort word fill only covers words big enough to read on the page (round 11's dark smudges were small leftovers).

## 5.28.8 (2026-11-26)
Fixes from chat test round 10 (5.28.7) and Victor's report of babble in the film. Rebuild media-mcp only.
- **Babble in films came from the sound effects**: the film's shots without a line were already near-silent (-59 to -65 dBFS, the 5.28.6 prompt worked); the voice-like babble was in every Stable Audio sound effect (2.5-3 s of voice in each of round 10's five, measured with the speech detector on the job's own files), and the effects run under the dubbed lines too. The effect notes ("rustling leaves and upbeat pizzicato music", "comedic running sound") went through Stable Audio's prompt expander, which writes voices into them. Now films and motion comics make their effects with producer.gen_sfx(): a literal Foley prompt (the music and voice parts of the note dropped, the expander off, "no voices, no speech, no singing, no music"), trimmed to the shot plus 0.6 s (they ran 9-10 s into the next shots), and checked with the speech detector; an effect with voice in it is made again on a new seed, and if that one has it too, its voice-like parts are cut out (noted). Each shot's measurement is logged.
- **Comics without characters** (the real cause of rounds 9-10's blind pages): the chat model sent characters={} and named only the speakers, so no panel had a cast: the picture prompt named nobody (round 10: dogs and raccoons), and the picture check had nothing to look for (its "no answer"). The cast is now taken from the speakers and the panel cast lists when they aren't in characters (case doesn't matter; "Fox" -> "a fox", "Finnick the fox" in a scene -> "a fox"), with a note in the queued reply and the job.
- **Character references for comics**: a reference portrait is made for each character without a picture (as films do), and every panel is drawn from them, so the cast keeps its look panel to panel (noted; character_refs=false turns it off). The estimate counts them.
- **The picture-check status tests what comics send**: a panel-size picture with a system prompt and a JSON answer through the same request code, and it says so when the last comic's checks failed ("but the last comic got no answer for N of M panels at HH:MM UTC (reason)"). A timeout's reason is named. A panel with no cast isn't counted as a missed check.

## 5.28.7 (2026-11-26)
Fixes from chat test round 9 (5.28.6). Rebuild media-mcp only.
- **The final sound no longer fails on the server's ffmpeg** (high, new in 5.28.6): the true-peak limit (aresample then alimiter after the loudness levelling) can't agree a channel layout on ffmpeg 5.1, the version in the container (Debian bookworm); a 30 s film failed at its last step after 73 min. The chain now pins the sample format, rate and layout on both sides of the limiter, and the music video's limiter the same way. If the limit fails anyway the levelled sound is kept without it, and if levelling fails the sound as mixed; the job's notes say which (a long job never fails at its last step for this). Bench: ffmpeg 5.1.9 from bookworm: stereo, mono and 5.1 mixes -14.1 LUFS, true peak -2.0 dBFS; the whole bench regression run on 5.1 (films, edits, explainers, presenters, motion comics, music videos).
- **The comic picture check said nothing when it got no answer**: round 9's three comics have no head positions at all (the vision model didn't answer), so their bubbles were placed blind: tails to the panel's sides, faces not kept clear, no duplicate or extra-figure check, and no note. Now the check is asked twice (15 s apart), and a page lettered without it says so in its notes, with the reason. The health page ("picture_check") and media_status show whether the vision model answers pictures (a small test picture, at most every 10 minutes). The placement with head positions is unchanged (round 8's two-speaker pages were right with it).
- **Figures outside the cast**: the cast check also lists people or animals that aren't in the cast or the scene (round 9: a figure in a hoodie by the fire). They count like a twice-drawn character: one redraw ("nobody else is in the picture"), then painted out where the check boxed them, with a note.
- Panels with cards ask for playing cards with suit symbols (round 9 drew envelopes).
- **A comic with no title gets one**: the local LLM titles it from the script (noted); title="" still means no title.
- The queued reply notes a panel with fewer spoken lines than the others ("panel 1 has 1 spoken line(s) where the other panels have 2").

## 5.28.6 (2026-11-26)
Fixes from chat test round 8 (5.28.5), and the short film's babble. Rebuild media-mcp only.
- **No babble in silent film shots**: the video model makes its own sound with each clip, and with a character on screen it often babbles speech-like gibberish; shots without a line kept that sound as ambience (round 8's film). Their clip prompt now asks for the scene's ambient sound only ("nobody speaks, no voices..."), and each such clip is checked with the speech detector (Silero VAD, which reacts to a voice with or without real words): more than 0.6 s of voice mutes that clip's own sound (music and sound effects stay) and the notes name the shots. Bench: espeak babble 3.4 s and English 4.0 s caught, babble under wind caught; wind, water and fire crackle 0 s.
- **True-peak limit on every levelled video** (films, edits, comics with motion): after the two-pass loudness levelling, a 4x oversampled limiter at -2 dBFS, so the AAC file stays under -1 dBTP (round 8's film: +0.5 dBFS). Bench: -14.1 LUFS, true peak -2.0 dBFS.
- **Tails in crowded panels**: with three or four characters the head positions are checked once more: each head is cut out, the crops go on one labelled sheet, and the vision model names who each is; a head it names as someone else moves to that name, one it can't place is dropped (round 8 mixed up the owl and the hedgehog). Every bubble now gets a tail, at least a short one: nine aims at the head are tried and the one with a clear path that gets closest wins; tails aren't cut short by a length cap and avoid crossing another character's head. Bubbles are placed with their tail's path in mind, later bubbles keep off earlier tails, and faces stay off-limits (with room for a tail, then touching, and only then the spot that covers the least of a face) while the lettering shrinks to about half size. A bubble without a found speaker gets a short tail instead of none. Sound effects keep off faces too. Bench: fox script (6+3+3+4 bubbles, four characters, owl/hedgehog mixed up in every other panel) and bookshop script, two seeds each: 44 of 44 tails reach their own speaker, none missing, no bubble or sound effect over a face; the round 7 two-speaker bench still 0 wrong.
- **Duplicates that survive the redraw**: a scene that names a character more than once ("the bat dives ... the bat over the fire") is rewritten by the local LLM before drawing so each character is in one place doing one thing (noted); the redraw gets the same rewrite for the doubled character. The cast check now also boxes extra copies, and an extra copy still there after the redraw is painted out with the background (never where the box reaches a main character's head), then checked again ("the extra Bat was painted out after the redraw"). The picture graph has no working negative prompt (cfg 1.0), so none is added. Bench: the fox bat panels and the bookshop ladder panels, two seeds each.
- **Panel pictures fill their panel**: the prompt asks for a full-bleed picture, and a picture drawn with blank bands on opposite edges (a square scene on paper inside a tall picture, round 8's post office panel 3) is cropped to the scene. A flat sky or ground on one edge is left alone.
- **Comic estimate**: a range for the whole comic, 1.5-2 minutes a panel and up to about 5 for a panel with signs, books, papers or three or more characters; the job's progress says when a panel is being drawn again or a copy painted out.

## 5.28.5 (2026-11-26)
Fixes from chat test round 7 (5.28.4). Rebuild media-mcp only.
- **Speech-bubble tails point at the speaker the picture actually shows**: the panel's cast check (local vision LLM) now also returns where each character's head is. Each bubble is placed in the free spot nearest its speaker's head (above it if there's room, in reading order where possible) and its tail runs from the bubble's edge towards that head from any side, stopping just short of it. Before, the tails followed the bubble order (first left, second right) while the picture model put the characters elsewhere (round 7: every line swapped in the bookshop comic). The cast in the panel prompt is also listed in speaking order (first speaker on the left, second on the right), so the default sides match where the prompt asks for the speakers. A speaker the check can't find keeps the default side, with a note ("panel 2: couldn't find the badger in the picture; its bubble points to the panel's side"). Bubbles keep off the faces (with room left for a tail) when there's space, lettered a little smaller if that finds it. Bench: bookshop and post-office scripts, four layouts each, every tail reaches its own speaker.
- **Characters drawn twice are redrawn**: a panel whose cast check finds a duplicate is drawn once more on a new seed with a stricter count ("draw the fox and the owl only once each: no second, smaller or background copy, none in a fire, a reflection or a picture"), cleaned of drawn words the same way, and checked again; the picture with fewer extra characters is kept. The notes say "drawn again and the new one is right", or name what remains "even after a redraw". Before, a redraw that still had one duplicate, or that had drawn words, was thrown away.
- **Drawn signs the final check missed**: panels are now read at full size, at half size (big sign letters the detector misses at full size; on a grey canvas so the detector doesn't scale it back up) and with local contrast raised (chalky letters on dark, grainy wood). Big two-letter lettering ("BE") counts as words. Bench: a sign board with "BE" / "NOMER & MAERTS" in six sizes and contrasts: "BE" found in 6 of 6 (was 2).
- **No flat patches**: a third repaint with a larger mask runs before the last resort, and the last resort no longer fills a flat colour box: the area is filled in from its edges (OpenCV inpaint) with the surroundings' grain added. Bench on a textured wall: the step at the patch edge 3.4 -> 0.5 grey levels.
- **Film estimate**: from the five most recent films (by finish time), and the range follows how far they spread, so it narrows as films are measured (a 30 s film after round 7: about 45-85 min, then 45-65 min after a few more). Films are stored with their finish time.
- Comic queued estimate: about 1-2 minutes per panel.

## 5.28.4 (2026-11-25)
Fixes from chat test round 6 (5.28.3). Rebuild media-mcp only.
- **ComfyUI going away mid-job**: every ComfyUI step (and every upload to it) now waits when ComfyUI stops answering (connection refused, reset, or "lost this job" after a restart): the job shows "ComfyUI went away and is restarting; waiting for it", polls for up to 15 minutes (`COMFY_DOWN_WAIT`), and submits the step again once ComfyUI is back (up to 2 times). A cancel ends the wait. The finished job's notes say ComfyUI went away and the job carried on. Before, two quick tries failed the job (a 48-minute film was lost).
- **Short films continue after a failure**: a film whose run failed is picked up again by the console's Retry, or by the same request sent again within two days (same story/script/shots, length, resolution, characters...): the plan, voices, keyframes and finished clips are reused, and the notes say so. The failure message says to send the request again to continue. Resumed runs aren't used for timing.
- **Film estimate from the job history too**: films finished before the timing file existed count as measured, so the queued reply and media_status agree.
- **Each character once**: the cast is written as a count with a place each ("Exactly three characters, one of each and never twice: the fox (...) on the left; the owl (...) in the middle; the bat (...) on the right. Each keeps only its own look ..."). When the local LLM can see pictures, each panel's cast is counted; a character drawn twice gets one redraw on a new seed, and the notes say if it remains.
- **Signs that survived the repaint**: the repaint mask now takes the whole surface the words sit on, light or dark (a chalkboard, a sign board), found by its colour around the words, and the repaint prompt asks for a blank board. If words remain, a second repaint with a bigger mask runs, and words still legible after that are covered with the plain colour of the surface around them.

## 5.28.3 (2026-11-25)
Fixes from chat test round 5 (5.28.2). Rebuild media-mcp (the puppet image is the same as 5.28.2's; rebuild it too if 5.28.2 isn't installed yet).
- **Drawn words and balloons in busy scenes** (a post office full of letters): the panel prompt now asks for blank, unmarked papers, letters, envelopes, parcels, signs and screens, not only "no words". A panel the check flags is drawn up to three times (the normal prompt, a stricter one, the stricter one on a new seed); if the best of them still has drawn words or balloons, only those areas are painted over (the paint_image masked repaint: each word's box grown, plus the pale balloon or sign it sits on), then checked again. Drawn balloons are also found by shape (a flat white rounded region with a thin dark outline, nothing inside, in the upper part of the picture), so an empty balloon counts too; clouds without an outline, eye whites, teeth and white props don't. The notes say when areas were painted over, and name a panel that still has some.
- **Each character once**: the panel prompt says each named character appears exactly once (a hedgehog was drawn twice).
- **Short-film estimate**: from a reference model of the measured chat-test films (about 7 min per shot plus about 52 s per second of film at 720p, half at 480p, plus time per spoken line), scaled by the films measured on this server (`state/film_timing.json`); the queued reply says which. A film with no speech gets no voice time. media_status has a short-film line. A job that resumed after a restart isn't used for timing (films or animate).

## 5.28.2 (2026-11-25)
Fixes from chat test round 4 (5.28.1). Rebuild media-mcp and the puppet image.
- **Comic panels with drawn bubbles and words**: the panel picture prompt said "comic book panel" and asked to keep room "so speech bubbles can go there", and the prompt enhancer turned that into drawn bubbles and dialogue. Panel prompts now describe a single wordless illustration (no lettering, balloons, boxes, signs or cards with words; open background at the top) with the enhancer off for comic panels. Each panel picture is then read with the same OCR as check_text; a picture with drawn words is drawn once more with a stricter wordless prompt, the cleaner one is kept, and the notes name any panel that still has words. (Empty drawn balloons with no words can't be found by OCR; the new prompt is what prevents them.)
- **Wave pose, chest and plate**: two more skin rules before the fit. A limb bone's weight fades when a point is behind its joint (along the bone) or out to the side more than about twice the limb's own thickness, going to the parent bone; so the chest beside a raised arm no longer follows it. Separate parts that don't bend at a joint (chest plate, pads, caps) move as one piece with the bone most of them follow, keeping only that bone and its chain to the root (no arm weight on a chest plate). A part bends when a bone and its child both carry it and the child's share lies beyond the joint (an arm or leg modelled apart keeps bending). Test bodies (hanging arm raised overhead, and a T-pose arm raised): torso beside the shoulder moved 0.262 -> 0.067, a chest plate sheared 5.2x -> no shear and stays put, shoulder-area stretch lower, elbow bend unchanged.
- Film keyframes keep the prompt enhancer (only comic panels turn it off) and also get the wordless prompt and the drawn-text check.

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
