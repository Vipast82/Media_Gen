# Media_Gen showcase

Everything on this page was made by Media_Gen on one 16 GB card (RTX 4060 Ti), with no cloud service. The results are as
they came out of the job, only resized or compressed for the web, and longer songs are cut to 28 seconds. The time is the
job's own run time on that card. The people and characters are invented.

Click a moving preview to open the full clip with sound.

[Pictures](#pictures) · [Editing pictures](#editing-pictures) · [3D models](#3d-models) · [Video](#video) · [Music, sound and voices](#music-sound-and-voices) · [Game assets](#game-assets)

## Pictures

`generate_image`, from one sentence each.

| | |
|---|---|
| <img src="demos/images/concert-poster.jpg" width="420" alt="Art deco poster of a saxophone player under a full moon, titled Blue Note Night"> | <img src="demos/images/bakery-sign.jpg" width="420" alt="Bakery at dusk with a painted sign reading Morning Glory Bakery and a chalkboard reading Fresh bread 7am"> |
| *"A vintage art deco concert poster: a saxophone player in a dark suit … the title 'BLUE NOTE NIGHT' in gold letters at the top"*<br>FLUX 3 Klein, 2 min 56 s | *"A cosy bakery storefront at dusk with a hand-painted wooden sign that reads "Morning Glory Bakery" … and a chalkboard"*<br>FLUX 3 Klein, 59 s |
| <img src="demos/images/potter-hands.jpg" width="420" alt="An elderly man's hands shaping clay on a potter's wheel"> | <img src="demos/images/portrait-greenhouse.jpg" width="420" alt="A woman with silver braided hair and round glasses laughing in a greenhouse"> |
| *"Close photo of an invented elderly man's hands shaping clay on a potter's wheel, workshop light, detailed fingers"*<br>FLUX 3 Klein, 1 min 35 s | *"Photo of an invented woman in her sixties with silver braided hair and round glasses, laughing in a sunlit greenhouse"*<br>Qwen-Image 2.1, 54 s |

<img src="demos/images/pine-valley.jpg" width="860" alt="Misty pine valley at sunrise with a winding river">

*"Wide landscape photo of a misty pine valley at sunrise with a winding river, dramatic light rays"* · FLUX 3 Klein, 1 min 1 s

## Editing pictures

**`edit_image`**: *"Change the mug to glossy cobalt blue, keep everything else the same"* (2 min 46 s)

<img src="demos/images/edit-mug-black-to-blue.jpg" width="700" alt="The same photo of a mug, black before and cobalt blue after">

**`relight_image`**: the original, golden hour (1 min 4 s) and candlelight (51 s). The candlelight run also drew a candle into the cart; the
preset has been changed since.

<img src="demos/images/relight-toy-cart.jpg" width="860" alt="A wooden toy cart in studio light, golden hour light and candlelight">

## 3D models

`generate_3d_model` turns one picture into a textured, game-ready GLB of about 19,000 triangles.

| Picture in | Model out |
|---|---|
| <img src="demos/images/fox-knight-source.jpg" width="380" alt="Concept picture of a fox knight in steel armour"> | <img src="demos/3d/fox-knight.webp" width="380" alt="The fox knight as a turning 3D model"> |
| `generate_image`, 3 min 39 s | TRELLIS.2 with Hi3D detail, 1 h 8 min |
| <img src="demos/images/brass-lantern-source.jpg" width="380" alt="Concept picture of a brass ship lantern"> | <img src="demos/3d/brass-lantern.webp" width="380" alt="The brass lantern as a turning 3D model"> |
| `generate_image`, 2 min 45 s | TRELLIS.2 with Hi3D detail, 1 h 4 min |

More models, in a low-poly game style. "3D view" opens the shape (no colours) in GitHub's own viewer:

| | | |
|---|---|---|
| <img src="demos/3d/crow-detective.webp" width="270" alt="Turning model of a crow in a trench coat and deerstalker hat"> | <img src="demos/3d/bunny.webp" width="270" alt="Turning model of a young rabbit in a green top with a carrot on it"> | <img src="demos/3d/alpha-wolf.webp" width="270" alt="Turning model of a wolf with a red cape and a gold whistle"> |
| Crow detective, 17 min<br>[GLB](demos/3d/crow-detective.glb) · [3D view](demos/3d/crow-detective.stl) | Bunny, 24 min<br>[GLB](demos/3d/bunny.glb) | Alpha wolf, 9 min |
| <img src="demos/3d/frog.webp" width="270" alt="Turning model of a green frog with blue swim goggles"> | <img src="demos/3d/toy-cart.webp" width="270" alt="Turning model of a wooden toy cart"> | <img src="demos/3d/bear-king-walk.webp" width="270" alt="A bear king in a red cape walking"> |
| Frog, 14 min | Toy cart built in separate parts, so the wheels roll and the handle folds (`create_3d_assembly`), 9 min | Bear king, rigged with idle, walk, run, attack, hit and death clips (`rig_3d_model`), 25 s<br>[Walking GLB](demos/3d/bear-king-walk.glb) |

The automatic rig is a start, not a finished one: the bear's right paw and belt bend out of shape as it walks.

## Video

| | |
|---|---|
| <a href="demos/video/pickup-truck.mp4"><img src="demos/video/pickup-truck.webp" width="420" alt="A red vintage pickup truck driving past a cornfield at sunset"></a> | <a href="demos/video/rainy-city.mp4"><img src="demos/video/rainy-city.webp" width="420" alt="A rainy neon-lit city street at night with people under umbrellas"></a> |
| **Text to video, 48 fps with sound.** *"A red vintage pickup truck drives slowly along a gravel road beside a cornfield at sunset …"*<br>LTX-2.5, 5 s of video in 9 min 44 s | **Text to video, 48 fps with sound.** *"A slow dolly shot along a rainy neon-lit city street at night, reflections on the wet road …"*<br>LTX-2.5, 5 s in 23 min 28 s |
| <a href="demos/video/dog-frisbee.mp4"><img src="demos/video/dog-frisbee.webp" width="420" alt="A golden retriever running through a meadow and catching a red frisbee"></a> | <a href="demos/video/lighthouse-three-shots.mp4"><img src="demos/video/lighthouse-three-shots.webp" width="420" alt="Three shots of a lighthouse keeper in a yellow coat at night"></a> |
| **Standard quality.** *"A golden retriever runs toward the camera across a sunny meadow and jumps to catch a red frisbee …"*<br>LTX-2.5, 5 s in 3 min 35 s | **Three shots in one clip**, with cuts, the same character and one spoken line<br>LTX-2.5, 10 s in 6 min 38 s |
| <a href="demos/video/short-film-lost-robot.mp4"><img src="demos/video/short-film-lost-robot.webp" width="420" alt="A lighthouse keeper finds a small robot on the shore and dries it off"></a> | <a href="demos/video/presenter-woodworker.mp4"><img src="demos/video/presenter-woodworker.webp" width="420" alt="A woodworker speaking to the camera with captions"></a> |
| **`create_short_film`** from two lines of story: shots, voice, captions, music and the edit<br>21 s in 1 h 4 min | **`create_presenter_video`** from a script: a voice made from a description, lip-sync and captions<br>7 s in 12 min 42 s |
| <a href="demos/video/dubbed-to-spanish.mp4"><img src="demos/video/dubbed-to-spanish.webp" width="420" alt="The same woodworker, dubbed into Spanish"></a> | <a href="demos/video/street-dance.mp4"><img src="demos/video/street-dance.webp" width="200" alt="A man in a grey T-shirt dancing in a studio"></a> |
| **`dub_video`**: a presenter clip translated into Spanish in the same voice, lips matched again<br>7 s in 13 min 5 s | **`generate_dance_video`**: one full-body picture of an invented person, made to dance to music<br>10 s in 17 min 8 s |

## Music, sound and voices

GitHub cannot play audio files on a page, so each of these is a short clip with the sound on it. Open one and press play.

| Listen | Made with | Asked for | Time |
|---|---|---|---|
| [Folk instrumental](demos/audio/folk-instrumental.mp4) | `generate_music`, ACE-Step 1.5 XL Turbo | upbeat acoustic folk instrumental with fiddle, banjo and stomping percussion | 1 min 3 s |
| [Indie pop song](demos/audio/indie-pop-song.mp4) | `generate_music`, MiniMax Music 3 | bright indie pop song, female vocal, jangly guitars, with lyrics | 3 min |
| [Folk song](demos/audio/folk-song.mp4) | `generate_music`, MiniMax Music 3 | warm acoustic folk song, male vocal, fingerpicked guitar, gentle harmonica, with lyrics | 5 min 53 s |
| [Sound effects](demos/audio/sound-effects.mp4) | `generate_sfx`, Stable Audio 3.0 | a coin pickup chime, a creaking door, breaking glass, thunder and rain | about 1 min each |
| [Two designed voices](demos/audio/designed-voices.mp4) | `generate_speech`, VoxCPM2 | "a crisp, confident female news anchor", then "a warm, gravelly elderly man with a slow country drawl" | about 1 min each |
| [Dialogue](demos/audio/dialogue.mp4) | `generate_dialogue`, VoxCPM2 | three lines between two characters, each voice made from a description | 50 s |

## Game assets

**`create_character_sheet`**: one picture in, matching views from every side out.

<img src="demos/images/character-sheet-knight.jpg" width="860" alt="A plush bird knight from the front, front right, right and back">

<img src="demos/images/character-sheet-professor.jpg" width="860" alt="A pickle professor from the front, front right, right and back">

**`generate_texture`**: *"weathered oak floor planks, worn varnish, fine grain, a few knots"*. Colour, normal, roughness and height maps
of one seamless material (5 min 46 s).

<img src="demos/images/texture-oak-maps.jpg" width="860" alt="Colour, normal, roughness and height maps of oak planks">

## About these files

All of this is AI-made. Each model has its own licence, and some do not allow commercial use, so check the licence of the
model named beside a result before you reuse it. The [README](../README.md) lists every tool and how to set the server up.
