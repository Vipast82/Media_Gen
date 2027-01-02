# Changelog

## 5.75.0 (2027-01-02)
Deploy: `bash deploy.sh mcp`. Nothing else changed. Two fixes to `generate_3d_model`, from the jobs of 2026-12-28 to 2027-01-02 on the server.

**Out of GPU memory.** Seven builds did not fit the card when the shape was decoded at 1024 voxels (`VaeDecodeShapeTrellis`). Six of them were on their way to Direct3D-V3: the job took that for a fault of
the refiner, ran the same shape again for Hi3D, failed with the same numbers and gave up. The seventh had no refiner, tried twice at 1024 and then came out at 512 voxels.

- Such a shape is now made at 512 voxels at once, with the refiner it was meant for. That also saves the second try, which took 2 to 8 minutes and could not succeed.
- When Hi3D has to step in and runs out of memory, it gets the smaller shape too. Notes of earlier steps (the clay picture) are kept.
- The job says so: less fine detail. Running out of memory anywhere else is handled as before.

**False warnings on objects.** `expected_legs=0` was read as a creature without legs, so 14 of 14 props (trees, signs, chests, flowers, coins) were said to lack a head, a face and two eyes.

- With no legs asked for and no head in the drawing, the check looks at an object: no head, face or eyes, and no question about a second face. A snake or a ghost has a head in its drawing and is checked as before.
- Feet of a chest or posts of a gate are no longer "4 legs where 0 are expected", and no longer start a second build.
- "With an arm" on a sign and the "crown" of a tree are not parts of a body. More coins, rocks or stones than the front drawing shows are not a fault. A part that is missing, or there twice, still is.
- Flat boards with a face painted on both sides are still reported.

**What ran:** the tests, with those jobs' descriptions, counts and error texts. **Not run:** a build on the server. A shape of 512 voxels has been finished there without a refiner (`e85e15371ab7`), not yet with
Direct3D-V3 or Hi3D.

## 5.74.0 (2027-01-01)
Deploy: `bash deploy.sh mcp levo singer rig puppet`. `bash deploy.sh mcp` alone brings everything but the fix to the four helper services, whose builds can take long when Docker's
build cache is empty. The slicer and ComfyUI are unchanged. The server image installs its Python packages again, so its build takes longer than usual.
From a review of the whole project.

**Private libraries and safety:**

- A private library keeps its PIN after it is removed from the list: jobs and files that were kept stay hidden, and only a private library can get that name again.
- ComfyUI forgets the prompt and inputs of a private step also when the step fails or is cancelled.
- An upload or ComfyUI input that a private job or a step of a longer job uses can't be deleted under it.
- An empty selection in the trash empties nothing. It used to mean all of it.
- The file with the notice address and token can be read by the server only.

**Reliability:**

- Every Python package of the server image has a fixed version (`requirements.lock`). A rebuild used to take whatever was newest that day.
- Song, singer, rig and puppet services: an error while a job is being started no longer leaves the service "busy" until its next restart.
- A job that was running at a restart is taken up again five times at most.
- `deploy.sh` saves settings, voices and the job list first (`backups/`, without keys, the five newest stay), asks when jobs are running (`--wait`, `--now`), and keeps the image that ran
  before: `bash deploy.sh back` starts it again.
- 3D assemblies: a loose disc that the segmentation cut into halves is no longer left out of its wheel.
- Playthrough review finds short freezes in small 60 fps recordings.
- GitHub runs the tests on every pull request.

**Chat and console:**

- Settings, Tools for chat: switch off groups of tools that a chat does not need. All of them take about 56,000 tokens of a model's memory; 3D models and 3D printing together are about 19,500 of those.
  Everything is on as delivered. The console keeps all tools. Chat programs see a change when they connect again.
- The three 3D print forms have short texts for people, and the finer settings are under More options.
- Settings, Clean-up: finished jobs can leave the job list after a number of days (off as delivered; files, projects and private libraries stay).
- "Work here" buttons are read out with the same words they show.

**What ran:** the tests away from the server (105 of 107 files pass; the other two need PyTorch or pictures that are not in the repository), among them the real web server with locked and unlocked browsers, the four helper services' request handling, `deploy.sh` with a stand-in for Docker, and every console page in a
browser at two sizes (no accessibility findings, no script errors). Two tests that had failed for a long time (`check_5630_3d.py`, `check_glasses.py`) used test models with cracks in them; they are repaired.
**Not run:** the image builds, a deploy, and anything on the server.

## 5.73.0 (2026-12-30)
Deploy: `bash deploy.sh mcp`. The slicer is unchanged. The image installs its Python packages again (vtracer 1.1.0), so this build takes longer than usual.

**Picture to SVG** (`image_to_svg`):

- vtracer 0.6.15 to 1.1.0. Files are a third to a half of the size at the same look.
- The `logo` preset picks its colours in a new way. It used median cut, which goes by the number of pixels: a small orange sun came out cream, an orange fox brown, and small text fell apart. Now the
  even areas name the colours, thin text and lines get theirs, and a soft edge goes to one of the two shapes beside it. `illustration` with a number of colours does the same.
- Flat pictures and line drawings are enlarged up to 4 times before tracing. The SVG keeps the size of the picture it came from, also when that is over 2048 px.
- New preset `strokes`: a line drawing as single lines with a width, for pen plotters and engraving.
- See-through parts count as paper in `line_art`; they came out black.
- The job says when a picture is shaded (use `illustration`) or small (small text can be rough).

**What ran:** the tracing code on a PC, pictures looked at. Closeness to the original (PSNR, dB; higher is closer) and size, 5.72.4 to 5.73.0: flat logo 24.8 to 32.1 dB, 30 to 9 KB; line drawing 23.6 to
28.6 dB, 13 to 4 KB; fox in 8 colours 23.4 to 25.9 dB, 129 to 381 KB (it has its colours now); fox as `illustration` 28.3 to 28.0 dB, 1,887 to 820 KB; bakery in 8 colours 20.5 to 22.2 dB, 1,583 to 456 KB;
poster in 8 colours 22.8 to 21.5 dB, 1,665 to 454 KB (the grain is gone, fine lines too). **Known limits:** text a few pixels high in a small or heavily compressed JPEG stays rough. **Not run:** any of this on
the server.

## 5.72.4 (2026-12-30)
Deploy: `bash deploy.sh mcp`. The slicer is unchanged. From the fifth blank fox coloured on the server, with 5.72.3 (job 381b7f6278f6, 8 min 40 s): good enough to print, scarf in one colour, nothing
brown under the chin, the name clean.

- The colour plan has a field for the hair and one for clothes: the hair had been left out again and came out with white flecks. Ears are asked about front and back, eyes as white and pupils.
- No colour codes in what the picture editor is told: it wrote "#5C5A2A" on the base.
- On a model painted by plan the inspection is told that the shape is the user's own: it called sculpted hair a melted blob.
- What the check found on each painted picture is kept with the job (print3d.figure.sheets).

**Not run:** any of this with the real models; a real print.

## 5.72.3 (2026-12-30)
Deploy: `bash deploy.sh mcp`. The slicer is unchanged. From the fourth blank fox coloured on the server, with 5.72.2 (job 23735806a454, 7 min 58 s), the first that is good enough to print.

**What it showed:** tail, eyes, base and name right. The check of the painted picture had it painted three times and took the best, but was never asked about the scarf, which is white in front and
orange behind; told that the ear tips are brown, the editor made whole ears brown. A deep shadow under the chin was still read as brown (55 mm2). The inspection took white hair for a hole.

- Dark as painted and white without the model's own shadow: that is white.
- The colour plan always lists clothes and hair, one colour each, so the check asks about them. A repaint is told that only that part has the colour.
- The inspection knows the plan by part: a part in its planned colour is no hole or patch.
- The ground inside an R or an O has the ground's colour.

**What ran:** the rule for deep shadows on six saved painted pictures on a PC: brown under the chin 55 to 0 mm2, pupils unchanged. **Not run:** the new wording of the plan, the repaint and the
inspection with the real models; a real print.

## 5.72.2 (2026-12-29)
Deploy: `bash deploy.sh mcp`. The slicer is unchanged. From the third blank fox coloured on the server, with 5.72.1 (job c315fed93a2c, 6 min 29 s).

**What it showed:** eyes, nose, olive base, name and the choices in fewer colours are right. But the editor painted the tail the wrong way round (white with an orange tip), and white in shadow
under the chin was read as dark brown, a band of 100 mm2. The inspection found neither.

- The shadows of the plain model are known, so the painted picture is read with and without them. White in shadow is white.
- The colour plan names 4 to 12 parts with one colour each. The vision model is asked which colour each has on the painted picture, without being told the plan, and what differs is painted again
  (three tries at most, the best is used). What still differs is said in the notes.

**What ran:** the painted pictures of all three jobs on the same fox on a PC, up to the print colours. The band under the chin went from 100 to 1 mm2, pupils and nose are unchanged. Left: a brown spot
of 25 mm2 under one side of the jaw on one of them, a white patch of 22 mm2 low on the tail on another, black among the brown of the paws. **Not run:** the comparison of the painted picture with the
plan by the real vision model; this version on the server; a real print.


## 5.72.1 (2026-12-29)
Deploy: `bash deploy.sh mcp`. The slicer is unchanged. From the second blank fox coloured on the server with 5.72.0 (job 659ffe826802, 9 min 46 s of work, about 1.5 min of it the comparison).

**What it showed:** letters, fur and tail tip right, the comparison complete (2 h 10 min and 51 g in one colour, 6 h 10 min and 113 g in four, 13 h 26 min and 128 g mixed). But the nose and both
pupils were white and the olive base yellow. The editor had painted them right; two later steps spoiled them.

- A model painted by plan keeps its planned colours: each goes straight to its nearest filament or mix. They had been sorted like a sculpture's shaded colours, where olive passes for dark yellow.
- What an inspection calls a stain is no longer painted over on such a model: "black smudges on the paws" had cost it the pupils and the nose.
- A colour named plainly in the plan (olive green, dark brown) is the one of our own list, not whatever number the prompt LLM gives. A planned colour that is nearly gone at the end is a warning.
- In fewer colours, parts that stood out from each other go on doing so: two colours had put eyes, pupils, name and base all in black.
- The views from above and below count less still, so the front decides about the nose.

**What ran:** the painted sheet of that job on the same fox on a PC, up to the print colours: pupils 22.8 and 22.2 mm2, nose 51 mm2 black, base olive all round, 13 patches under 3 mm2. Left: black
blotches among the dark brown of the paws, a brown mark of 8 mm2 under the chin, a ragged border in the hair. **Not run:** this version on the server; a real print.

## 5.72.0 (2026-12-29)
Deploy: `bash deploy.sh mcp`. The slicer is unchanged. Contains 5.71.1.

- **Time and filament by number of colours.** Every sliced print is also sliced in 1, 2, 3 and 4 plain colours. The notes, `print3d.options` and a table on the job's page give for each the time,
  the grams of every filament and the waste for filament changes, beside the print as designed (mixed colours included). Each has its own .3mf and picture, so one can simply be picked.
- The filaments kept are those that change the look least. Without mixed colours the layers go back from 0.12 to 0.2 mm. A number of colours that no loaded filament suits is named, not sliced.
- `compare=false` on the three print tools goes without. It takes a few minutes more for a figure; after 15 minutes no further slice is started.
- The guide for chat programs says to show this table and ask which one the user wants, and to warn that mixed colours take longest.

**What ran:** a crow of 80 mm with the real Snapmaker Orca 2.4.1 away from the server. **Not run:** this version on the server; a real print, to compare the times.

## 5.71.1 (2026-12-29)
Deploy: `bash deploy.sh mcp`. The slicer is unchanged. From the first blank model coloured on the server (the bare .stl of the test fox, job 05ba9ac80bde, 6 min 14 s).

**What it showed:** colouring and mixing work from start to end (three mixes, sliced at 0.12 mm: 15 h 9 min), but the editor had written COKNE over the raised RUSTY, the white tail tip came out
olive, the thighs red beside orange, and the top of the base had splashes.

**What ran for this version:** the saved painted sheet of that job was laid on the same fox again on a PC with the new code, up to the finished print colours. RUSTY is whole and white, the tail
tip white, the fur one orange without white in it, 1.5 mm2 of the base top off colour (708 before the last fix), 12 patches under 3 mm2. Left: the top of the nose is white, the ear backs are
two-tone, a 20 mm2 brown patch in the hair; the editor had painted those so. Not run: the colour plan with the real prompt LLM, a new sheet from the editor, slicing this version's file, a real print.

- The colours are fixed before anything is painted: the prompt LLM looks at the plain model and lists them with a plan by part; without it the colour names in the user's words are used. What
  comes back is sorted into those colours, hue before brightness: cream is the white that was asked for, a redder orange is still the orange.
- Each painted view is moved back into its place first (the editor had shifted them by up to 5 pixels, 1 mm), and neighbours on the surface have to agree: a shadow under
  the chin gives way to the white round it, a pupil does not.
- Every side votes on a place; the views from above and below count a third, because the editor guesses more there.
- Raised letters are coloured by their shape, not by the picture; a flat top gets one colour when most of it has it, and a flat side loses its specks (stripes and signs stay).
- The last look no longer asks for another spelling of lettering that is part of the user's own model (it had proposed COKE).
- An orange that is asked for by name is mixed from yellow and red (#E96720); the shaded orange of the picture had led to one with white in it.

## 5.71.0 (2026-12-29)
Deploy: `bash deploy.sh mcp slicer`. The slicer service has to be rebuilt too; until it is, colours are not mixed and the notes say so.

**What has run (not on the server):** cubes and a painted figure with mixed colours sliced with the real Snapmaker Orca 2.4.1, the filament changes read back from the G-code of
the cubes; the colour chart (12 mixes, 2 h 3 min, 21 g); a crow in a coat with three mixes, looked at from ten sides and in the console (axe-core: nothing found).
**Not run yet:** any print of a mixed colour, colouring a model with the real picture editor (a stand-in was used), a design by the prompt LLM that uses mixes.

- **Mixed colours** (Snapmaker calls it Full Spectrum): thin layers of two or three filaments take turns and the eye blends them on upright sides. White, black, yellow and red
  also give orange, olive green, browns, greys and pinks. `mix` is `"auto"`, `"on"` or `"off"`. A mix is filament 5 and up in the .3mf. How one will look is worked out from the photos
  of Snapmaker's 68 swatches (off by 9 on average on a scale where 10 is easily seen; a plain average of the colours is off by 33) and stays a forecast.
- **It costs time:** layers are 0.12 mm instead of 0.2. The crow at 80 mm takes 15 h 11 min with mixes and 6 h 41 min without.
- **`kind="color_chart"`** prints a small numbered plate with every filament and every mix, to see them with one's own spools.
- **All filaments one owns** can be remembered (`set_3d_print_filaments` with `owned=true`, or Settings, 3D printing). Each print then picks the best four, keeps what is loaded when that is
  about as good, and says what to put in which slot. **suggest_3d_print_colors** (new) says what a set can make and which four suit an object or a model.
- **`edit_3d_print` with `paint`** colours a model that has no colours: drawn from six sides on one sheet, coloured by the picture editor, laid back onto the model. A sheet that lost
  the model's outline is made again, three times at most.
- A model with colours that is opened with edit_3d_print is now printed in the loaded filaments (and mixes), not in four colours taken from the model.

## 5.70.2 (2026-12-29)
Deploy: `bash deploy.sh mcp`. The slicer is unchanged. From the first three test prints made on the server with 5.70.1; all three finished and were looked at.

**What has run:** the sign and the plate were built again from given designs and sliced with the real Snapmaker Orca 2.4.1; the fox's sculpture from the server was
painted again and looked at; the console was used in a browser (axe-core: one label finding, fixed). **Not run yet:** the three jobs again on the server.

- **Sign "OPEN" with a gear (376bd244332d, 17 min 25 s):** the word, the width of 150 mm and the slicing were right, but the gear hung 0.5 mm in front of the board on
  one letter and covered part of it, and the check of the pieces called that "one piece". Now any shape can be put on a side like lettering (`on`, `face`, `offset`) and
  is joined to it; a part placed by numbers that misses the surface beside it by up to 1.2 mm is moved against it; a part joined by next to nothing is a fault; words
  that a later part covers are a fault too, and both are put side by side when that is all it takes. Letters pushed over the edge of their side come back onto it.
- A gear alone and without an axle hole is drawn with blunt teeth and a hole: the pointed teeth of a working gear read as a sun.
- The inspection asks once, with all 16 sides in view, whether something is really missing. "OPEN is not visible" had been said of the sign's side.
- **Plate from a drawing (b62172f12116, 9 min 15 s):** all six sizes were exact, but "in black" put black on filament 1, where white is loaded. A colour that is
  loaded now keeps its own slot, the .3mf lists all loaded spools, and one that is not loaded is named with the slot to put it in. The drawing's captions ("TOP VIEW")
  were taken for words that must be on the plate; they are left out. Four of the 20 pictures had no answer: such a sheet is asked again, then picture by picture.
- "In two colours" failed when four filaments were loaded; now the colours that are used count.
- **Console: a print opens in 3D.** Its page shows the model to turn, in the filaments' colours with their slots and the size in mm, with supports and in pieces
  where there are any. Any .3mf, .stl or .obj can be viewed (`/api/view3d`). A model with a picture beside it opened as the picture; it opens as the model.
- **Fox with RUSTY on its base (8f09720066d4, 1 h 3 min):** a good fox, the right slots, readable words, but one eye was all black and the back of its head had a black
  patch. Both were in the sculpture's own colours: shade is painted into them, and the grey of the shaded eye (109) was nearer to black than to white. A filament now
  counts in its darker shades too, except for thin dark lines such as a mouth. A patch in a wrong colour that the inspection names is given the colour round it when a
  second inspection finds less to say then. Still open: smeared colours that match no filament (orange under the cheeks), and bumps in the sculpture itself.
- Faults that are measured go back to the language model at once, not only sizes that are off.

## 5.70.1 (2026-12-29)
Deploy: `bash deploy.sh mcp`. The slicer is unchanged.

- **Tell the chat which filaments are loaded.** "I have red, white, black and yellow" is enough: the new tool `set_3d_print_filaments` remembers it for every later
  print and every chat, until something else is said. Kinds work the same way ("black PETG", "dissolvable support"), and one spool can be swapped by its slot. It
  writes the setting that the Settings page shows. The guide for chat programs says to use it and not to ask again.
- A list written as a sentence ("red, white, black, and yellow") is understood wherever filaments are named, on the Settings page too.

**Not run:** a real chat program calling the new tool on the server. Chat programs may have to reload the tool list once to see it.

## 5.70.0 (2026-12-29)
Deploy: `bash deploy.sh mcp slicer`, then in the console Settings, Addresses of the other services: Slicer = `http://slicer:8196`. Contains all of 5.69.0, which
was never deployed (two packages had that number: use neither), and the pending fixes of `generate_3d_model`.

**What has run (not on the server).** Sliced with the real Snapmaker Orca 2.4.1: a menu stand with a QR code (35 min), the fit test (26 min), a jar with a
screw lid (1 h 29 min, no supports), a Gridfinity bin with three compartments (1 h 3 min), a photo as a lithophane (no supports), and a 500 x 330 mm sign in four
pieces with 16 pins (14 h 24 min together). Their pictures were looked at.
**Not run yet:** as under 5.69.0: the real language model, both containers' builds, a figure from a new picture, a print on a real U1. The two fixes of
`generate_3d_model` have not run in a whole build.

**Added to 3D printing** (docs/3d-printing.md)
- **A complete inspection before a print is handed over.** The vision model goes through 16 sides and four close-ups for holes that should not be there, broken,
  missing or floating parts, wrong colours and words; each fault is confirmed on its own picture. Designs are repaired and inspected again, a sculpture with
  a serious fault is made once more (another 20-60 minutes). The first note is the verdict: READY TO PRINT, NOT READY TO PRINT with the reasons, or NOT FULLY CHECKED.
- **Narrow holes right through a sculpture** are measured on the solid and closed (the crow detective of the showcase had 33 fine ones).
- **Larger than the printer**: cut into pieces with pin holes, a file for each piece and one for the pins, up to 800 mm.
- **QR codes** (read back as a check), **photos as reliefs or lithophanes**, **screw threads** for jars and caps, **gears**, **Gridfinity** bins and plates.
- `orient="best"`: laid on the side that needs the fewest supports. Without it the notes say when that would save a lot.
- **Thin ears, tails and straps** of a new figure are made 1.2 mm thick or more, so that they do not snap off.
- `kind="fit_test"` and the setting **Room between fitting parts**: finds out how much room parts need on this printer; every nut, thread and pin uses it.

**Fixed in 3D printing**
- A wide print in several colours (over 160 x 134 mm) could touch the prime tower, and the slicer refused it. It stands clear of it now, or is cut.
- Raised details of a photo and pin holes no longer switch supports on.

**Fixed in `generate_3d_model`**
- A drawing that stands beside its label keeps its top. On BS-BISONCHIEF's sheet the lawn chair was cut off flat; also BS-ALPHA and BS-CAPO. Compared on
  31 real sheets with a different text reader than the server's. A retry keeps the old cut-outs, so these need a new job from the sheet.
- A ringed tail that runs into a skirt gets its rings, and rings on one side only are painted all round. Compared on 25 real models: only the newest
  BS-BARONESS changes, and her shape stays.

**What 5.68.3 did on the server** (16 views each): BS-BARONESS is her best so far, with tail rings on one side; BS-MATRIARCH has the right curlers and tail and no
white balls, but both ear tips are split (open); BS-BISONCHIEF has four legs, a straight head and clear eyes, a smeared chair seat and a bell to one side.

## 5.69.0 (2026-12-29)
Deploy: `bash deploy.sh mcp slicer`, then in the console Settings, Addresses of the other services: Slicer = `http://slicer:8196`. New: things to
3D print in up to four filament colours, made for the Snapmaker U1. How it works and its limits: docs/3d-printing.md. Contains 5.68.3.

**What has run (not on the server).** The slicer service itself, with the real Snapmaker Orca 2.4.1, on files these tools wrote:
- a 60 mm name tag with white letters let into blue: 11 min, 4.6 g, 4 filament changes;
- a 120 mm desk sign with two lines of raised letters in three colours: 1 h 38 min, 41 g, 128 changes;
- the crow detective from the showcase, 110 mm high in four colours on a base that says CASE CLOSED: 12 h 51 min, 216 g (84 g of it the prime
  tower), 986 changes. Its pictures from ten sides were looked at: right colours, readable words; two similar browns leave a patch on the cap.

- a wall hook and the crow again with a dissolvable support in slot 4: PVA only in the supports, every hanging place with a support under it (read back
  from the G-code). The crow 13 h with supports wholly of PVA, 11 h 25 min with only the skin of PVA.

**Not run yet:** the design step, the reading of drawings and the look at the print with the real language model, a figure made from a new picture, the
containers' builds, and a print on a real U1.

**Added**
- `create_3d_print`: from words, a picture or both. Signs, tags, stands and logos are built from exact parts; characters and objects are drawn in
  plain colours, built with generate_3d_model and made solid. Words are always the font's own letters.
- `edit_3d_print`: changes an earlier print (its design is kept) or any .3mf, .stl, .glb or .obj: holes, bases, words, colours, size.
- `check_3d_print`: size, loose pieces, thin walls, overhangs, how it stands, and a test slice with time and filament.
- **Four filaments, not four colours.** One can be a support that dissolves (PVA, BVOH) or snaps off; each can be another plastic. "3 colours and
  dissolvable support" in the request is enough.
- **Supports are chosen, then checked in the sliced file**, and made again when something is left hanging. A picture shows them.
- **Sizes**: overall sizes, sizes in words, inches and fractions, and drawings with sizes on them. Each one is measured on the result.
- **The vision model looks** at the design and at the finished print; the notes say which model and what it saw.
- Print settings: quality, strength, infill, walls, pattern, brim, ironing, fuzzy skin, copies on one plate. New shapes: screw holes, turned forms, bent bars, repeats.
- `get_3d_print_guide`: tells a chat program what to ask and what makes a print work.
- `slicer`: a new, optional container without a graphics card or an open port. `deploy.sh slicer` starts it beside the app when the app's YAML
  does not list it.
- Settings, 3D printing: the filaments that are loaded, by colour and kind, and the usual plastic.
- Never sent to the printer: the job returns a project to open, look at and start by hand.

## 5.68.3 (2026-12-28)
Deploy: `bash deploy.sh mcp`. Fixes how a character sheet is read, and `generate_3d_model`. Contains 5.68.0 to 5.68.2.

**What 5.68.2 did on the server** (three builds looked at from 16 views):
- BS-KING: better. One sloping tail with a dark ring, clean cape, clear eyes. The tail still pokes through the cape at the hem.
- BS-MATRIARCH: curlers, two ears and one tail; a white ball behind each ear that is on none of her drawings.
- BS-BISONCHIEF: worse. Five legs and a turned head: 5.68.2's new check refused a good correction of his head.

**Why the Matriarch and the Baroness kept coming out wrong.** Their sheets were read wrongly. Asked for by the name printed on her
sheet, the Matriarch was built from the front drawing alone, and the side of her head was made up. The Baroness was built from
her attack poses, which start right under the FRONT, SIDE and BACK labels. **A retry keeps the old cut-outs: both need a new job
from the sheet.**

**What has run.** The sheet reading on 31 real sheets with another text reader than the server's: without `object`, only the
Baroness changes, and she gets her real three views. Asked for by the printed name, 29 of 31 give three views (11 before; the other
two print no name that could be read).
**Not run yet:** any whole build, and the head check with the real vision model.

**Changed**
- **The name or subtitle printed over a turnaround picks all its views**, not the one drawing under it. A pose's or part's own caption
  still picks that drawing.
- **FRONT, SIDE and BACK labels with drawings on both sides** take the side whose drawings are equally tall.
- **The check for what a head correction took away** gives no examples any more (the vision model repeated "hair curlers" for a
  bison), and each thing must be seen in the first picture and be missing in the second, asked one picture at a time.
- **A head turned to the viewer is corrected even when something small on it is lost**, and the notes say what.

**Open:** as under 5.68.2. A second body that fits the picture badly is refused for one with a wrong number of legs; the job says
"fail" then, and neither should be used.

## 5.68.2 (2026-12-28)
Deploy: `bash deploy.sh mcp`. Fixes `generate_3d_model`, from the six test builds on 5.68.1 looked at from 16 views. Contains 5.68.1.

**What 5.68.1 did on the server.** BS-BARONESS (one ringed tail, one rolling pin, clear eyes) and EN-MOLE have what they should.
EL-RHINO has one tail, one bow and two ears, but the ears are bent and a small knob is left above the tail. The others:
- BS-KING: clean cape and eyes; the tail is a fat ball on a square stump with one broad ring.
- BS-MATRIARCH: body, tail, ears and eyes right; most of her hair curlers are gone.
- BS-BISONCHIEF: horns, head, legs and tail right; one eye still unclear, a dark patch on the blanket.

**What has run.** The tail and blanket repairs on copies of those models: the King gets a sloping tail with two broad dark rings, the
Bison Chief's patch is gone and the white of his right eye is whole, the Baroness's eyes come a little closer to the drawing, and
nothing else changes.
**Not run yet:** any whole build. The change for the Matriarch acts only on a new build and is tested with stand-ins.

**Changed**
- **A drawn tail starts on the body, not on a cape's hem.** The King's started on the hem and folded back on itself, which lost a
  quarter of it.
- **Its rings are read across the whole drawn tail**, not from small spots along its middle.
- **A head correction that takes away what the head wears is not used.** It is tried once more with those things named; when they go
  again, the first picture stays.
- **Two surfaces on the same piece of the colour map.** The unwrap can fold a surface over another, and then both show one paint. The
  one a drawing sees is repainted from that drawing, and the notes say where to look. (`glb_hi3d` keeps the patch.)
- **No holes in the white of an eye**: the far corner of a slanted triangle was taken for hidden and kept its old paint.

**Open:** as under 5.68.1. Also the King's tail pokes through the cape at the hem and lacks the thin dark tip, a crown piece low on
the back of his head (the side drawing tilts the lid), the Rhino's ears and knob, and the Bison Chief's smeared
blanket top; his eyes are drawn narrow and stay coarse on a 1024 map. The unwrap itself
still folds: the repair comes after it.

## 5.68.1 (2026-12-27)
Deploy: `bash deploy.sh mcp`. Fixes `generate_3d_model`, from six test builds on 5.67.2 looked at from 16 views. The installer for
new machines (5.68.0) is a separate change and is not needed for this one.

**What 5.67.2 did on the server.** EN-MOLE is right (it still ends as "needs review" for its front outline). The others:
- BS-KING: clean eyes, but still a stub for a tail, and rings painted on his cape, which 5.67.2 itself caused.
- BS-BARONESS: one tail, one rolling pin, clean eyes; the tail has no rings.
- BS-BISONCHIEF: two horns, straight head, four legs, one tail; smeared eyes.
- EL-RHINO: straight head, one bow, no double eye; a second small tail under the real one.
- BS-MATRIARCH: worse than on 5.66.3. A white ball on each hip, a white patch at the back, a third ear, half-shut eyes.

**What has run.** The tail and eye steps on copies of those models: the King gets one long ringed tail, the Baroness her rings, the
Bison Chief two clear eyes, and the others do not change.
**Not run yet:** any whole build. The changes for the Rhino and the Matriarch only act on a new build, so they are tested with
stand-ins only. The King also needs one, because his cape is already painted. Rebuild: BS-KING, BS-MATRIARCH, BS-BARONESS,
BS-BISONCHIEF, EL-RHINO, and EN-MOLE to see that it stays right.

**Changed**
- **A tail finds room in a full colour map.** When the full strip does not fit, narrower ones are tried. When none fits, the notes
  say so.
- **Rings go only on a tail**: on a part that covers at least 40% of the drawn one from the side.
- **A tail is no longer cut just past its tip.** The Baroness's was, at half its length, so its rings were never painted.
- **Slightly smaller eyes count**: one of the Bison Chief's was just under the limit, and then neither is repainted.
- **A four-legged animal's tail takes its shape from the side drawing alone**, as an upright character's has since 5.66.2. The back
  drawing still paints and checks the model.
- **A head correction that adds an eye, ear or horn is not used.** The Matriarch's side picture had one ear, and correcting it drew
  the second one. The vision model counts them in both pictures; without an answer the correction is used, as before.
- **A short tail is asked for behind the rump, off the hip.** It was drawn half on the near hip.
- "Eyes behind dark lenses" is no longer said of a character whose description names no eyewear.

**Open:** as under 5.67.2. Also dark marks on the King's shoulder trim, the Matriarch's eyes (white on pale cheeks, so they are not
found in the drawing), the Bison Chief's bell to one side, the Rhino's missing collar front and pink bow ends, and a false "its
tail must be visible" on the Bison Chief's back view.

## 5.68.0 (2026-12-28)
A new install in one step, on Linux and on Windows with Docker Desktop: `install.sh`, `install.bat`, `compose.yaml` and the guide
`docs/INSTALL.md`. **A server that already runs Media_Gen does not need this version**: no tool changes.

**What has run.** `install.sh` from nothing to a finished start, on a test machine with Docker and **no graphics card**: the console
came up, ComfyUI 0.49.0 with PyTorch 2.14.1 came up with all 14 node packs loaded, and of the 61 built-in graphs 58 fit it, most
still lacking their model files. The other three: two VoxCPM2 graphs ask for a graphics card, and one needs LATO.2, which is off by
default. An install that failed halfway through PyTorch went on at the next start. `install.bat -Check` and the `.env` functions
ran on Windows 11 with PowerShell 5.1 and Docker Desktop.
**Not run:** a whole install on Windows, anything on a graphics card in the new setup, the separate environments of the two 3D
part-splitting packs (the test machine could not download them), and the optional parts. On the test machine PyTorch came from
PyPI and the browser that draws text graphics was left out, because their usual addresses were blocked there.

**Why a new install did not work before**
- ComfyUI's first start failed: Docker makes the folders for the models and inputs inside ComfyUI's folder, and `git clone` refuses a
  folder that is not empty.
- Four node packs had only ever been installed by hand: ComfyUI-VoxCPM2 (the default voice, so nearly every finished video),
  ComfyUI-Breeze-TTS-2, ComfyUI_Fill-ChatterBox and ComfyUI-Hi3D (3D models). The add-on installer now puts them in, at the commits
  the server runs. Copies that are already there are left alone.
- A first start interrupted during the PyTorch download was taken for finished, and another PyTorch came in with the requirements.
- A checkout on Windows gave `entrypoint.sh` Windows line endings, which stop the container.
- The LeVo image was built for RTX 40 cards only.

**Added**
- `install.sh` and `install.bat` check the card, driver, memory and disk, write `.env`, build, start and wait. Again = update.
  Optional parts by name (`levo singer rig puppet`), `--lan` / `-Lan`, `--check` / `-Check`.
- `compose.yaml`: everything on this computer only unless asked; models and ComfyUI in Docker volumes, results in `outputs`.
- The ComfyUI container installs the node packs itself when `MEDIA_GEN_ADDONS=auto` (only in `compose.yaml`), and tries three times
  when one fails.
- `deploy.sh` uses `compose.yaml` when the TrueNAS app's file is not there and the folder has a `.env`.

## 5.67.2 (2026-12-27)
Deploy: `bash deploy.sh mcp`. Fixes `generate_3d_model`: smeared eyes and the Baroness's rings. Contains 5.67.0 and 5.67.1, so
those need not be deployed first.

**What has run.** Both steps on copies of the finished models from the server's 5.66.3 builds, looked at from the front, both
three-quarter views and both sides. BS-BARONESS, BS-BISONCHIEF and EN-MOLE get one clear eye on each side; BS-KING, BS-CAPO and
EN-WOODPECKER do not change; no paint lands anywhere else. The Baroness's tail gets two wide dark rings and a light tip.
**Not run yet:** a whole build, on 5.67.1 or 5.67.2. Rebuild first: BS-KING, BS-MATRIARCH, BS-BARONESS, EN-MOLE, BS-BISONCHIEF,
EL-RHINO.

**Changed**
- **The right spots are taken for eyes.** The step took the likeliest pair in the drawing: two spots at the Bison Chief's chair,
  the pale stripes of the Baroness's mask. Every pair is now laid on the model, and the one whose surroundings match best in
  colour is used. Narrow eyes, and heads with something beside them (a curler net), are found too.
- **Black button eyes** with a highlight are eyes; the Mole's were taken for sunglasses and skipped.
- **A head that sits lower or larger than drawn** is found (the Mole's eyes were 180 pixels lower on the model).
- **Both eyes are repainted, or neither.** One old, ragged eye used to stay beside a new one.
- **Eyes on the sides of a head** are left as painted. From the front, half of such an eye lands on the skin before it; that is
  probably where the Rhino's second eye came from.
- **Faint bands no longer count as rings**, and painted rings take the drawing's light and dark fur.
- When the eyes were not repainted, the job's notes say why.

**Open:** as under 5.67.1. Also a thin dark trace of the old eye on the Bison Chief, a lighter ring of skin round the Mole's eyes,
slightly broken corners on the Baroness's mouth, and her crumpled bow. A Rhino built earlier keeps its second eye. The limits
were set on seven models.

## 5.67.1 (2026-12-27)
Deploy: `bash deploy.sh mcp`. Fixes `generate_3d_model`, from the test builds on 5.66.3 looked at from all 16 views. Contains 5.67.0.

**What 5.66.3 did on the server:** seven of eight test builds were finished and looked at. BS-BISONCHIEF (head straight, two
horns), EN-WOODPECKER (crest centred), EL-RHINO (no red, one bow) and BS-CAPO (one tail, one sack) have the parts they should;
all four still end as "needs review". Two are still wrong: BS-KING's tail is a stub without rings, and BS-MATRIARCH has an
orange paddle for a tail, which the check passed.

EN-MOLE has four legs and one tail, with narrow smeared eyes, and also ends as "needs review". BS-BARONESS was still building.

**What has run.** The tail step was run on the King's real model from that build: one ringed tail, 41% of his size, joined to
the lower back, no stub to be seen, both legs kept. On Capo's it changes nothing.
**Not run yet:** a whole build on 5.67.1, and the new question about short tails with the real vision model. Rebuild first:
BS-KING, BS-MATRIARCH.

**Changed**
- **The King's stub.** On the server his stub was long enough (18% of his size, the drawn tail 45%) to be taken for a tail
  without a fault, so nothing was done. A stub that ends well short of the drawn tail is now covered whether or not it counts
  as a tail. 5.66.3 had been tried on a copy with rounded coordinates, where the stub was not found as a tail.
- **The second build of a four-legged animal** keeps the side drawing as its main one and takes another seed. The
  Matriarch's first build had four ears; the second was led by her front drawing, which hides the tail.
- **The check looks at a short tail's shape**: "small, round, white" against what grows out of the rump, one more question for
  four-legged animals with such a tail. A wrong one is reported as "needs review"; it does not start another build.
- When a tail is not as drawn and is left alone, the job's notes say why. Before, only the server's log did.

**Open:** as under 5.66.1; also smeared eyes (Bison Chief, Rhino, Mole), stray colours on the Woodpecker's tail feathers, dark marks
on the King's shoulder trim, faint rings and an extra strap on Capo's back.

## 5.67.0 (2026-12-27)
Deploy: `bash deploy.sh mcp`, once. After that, settings change on the console's new **Settings** page, without a restart.

**What has run.** On a test machine, not on the server: a real Foundry-Router (0.181.410) with a stand-in model server behind
it, and Media_Gen beside it. The page listed the personas, tested writing and pictures, saved, and kept the values over a
restart; changing a persona's model in Foundry-Router changed who answered the next request with nothing done in Media_Gen.
The new test changes every setting live and compares each module with what a restart gives.
**Not run yet:** anything on the server, a real job through Foundry-Router, and a real model behind it.

**Added**
- **Settings page** (System, Settings): the language model, engines, checks and retries, lengths, loudness, queue, memory,
  uploads, clean-up, the other services' addresses, and access. A saved value is used at once (a running job takes it from its
  next step), wins over the app's YAML, and stays after a restart. "Undo" goes back to the YAML. Kept in
  `state/settings.json`, readable by the server only.
- **Foundry-Router as the language model.** Enter `http://<router>:11435` and a client key made there (Access, Clients &
  keys); its personas are listed to pick from. The model behind a persona is changed in Foundry-Router only. The page warns
  when a persona may use cloud models, because prompts and pictures of private libraries go there too.
- **A second model for pictures** (`PROMPT_LLM_VISION_MODEL`), for when the one that writes cannot see. Blank: the same one.
- A Test button (one short answer, one picture) that works before saving. Health shows which model last answered.

**Changed**
- One function talks to the language model; four copies of it are gone. An error that arrives inside a normal reply
  (Foundry-Router's late errors) counts as an error, and a step waits while the router has no model to offer.
- "Defaults for new jobs" moved from Health to Settings.
- A general job time limit raised on the page now also raises the heavy tools' own limits.

**Safety**
- A saved key goes only to the address it was given for. A new address starts without one.
- Changing where prompts go or a service's address needs the private PIN when one is set. Service addresses do not change while a job runs.
- Password, token and host names ask for the current password, count as sign-in attempts, and refuse a change that would lock this browser out.
- Secrets are never shown again or logged.

**Still needs a restart:** a new version, ports, mounted folders, ComfyUI's version and start options, and which graphics card
a container gets. The page lists them with the reason.

## 5.66.3 (2026-12-27)
Deploy: `bash deploy.sh mcp`. Fixes `generate_3d_model`, from the eight test builds on 5.66.2 looked at from all 16 views.

**What 5.66.2 did on the server:** EL-RHINO, BS-BARONESS, BS-CAPO and EN-MOLE have the shape they should, and the check can
say pass again (EN-MOLE). Still wrong: BS-KING (his tail a stub), BS-MATRIARCH (a long pointed tail), BS-BISONCHIEF (head
turned; the check passed it), EN-WOODPECKER (crest beside the hat). Also seen: red paint on the Rhino's rump, no clear rings
on the Baroness's tail.

**What has run.** The tail and paint steps were run on the real models of the King, the Rhino and the Baroness from those
builds, copied from the server with a smaller colour map. The three corrections of the clean picture were run on the server
with the picture model, on the pictures of the Bison Chief, the Matriarch and the Woodpecker, and did what they ask for.
**Not run yet:** a whole build on 5.66.3. Rebuild first: BS-KING, BS-MATRIARCH, BS-BISONCHIEF, EN-WOODPECKER, EL-RHINO, BS-BARONESS.

**Changed**
- **A tail that is only a stub** (the King's ended 14% of his size short of the drawn one, fused to the notch in his cape) is
  covered by the drawn tail, from the rump out, with the drawing's rings. Nothing is taken out of the model. Only for an
  upright character whose description names the tail, and only when the stub ends up inside the new one.
- **Rings on a ringed tail.** When the description names rings, the side drawing shows them and the model's tail has none,
  they are painted on; the tail keeps its shape, and a bow on it stays.
- **Patches of a colour no drawing shows there** (three red ones on the Rhino's grey rump) are painted over. Only small ones
  inside one plain surface, and never where some drawing shows that colour.
- **The head of a four-legged animal** is always straightened in the clean side picture; the vision model did not see the
  turned one. The prompt now names what must go (the far eye, ear and horn).
- **Short tails.** The clean picture of an animal whose description says it has a small or short tail, and of any rabbit, gets
  that tail in place of the one it was drawn with.
- **Crests.** The correction now takes the crest away and draws it anew above the head; "move it" had drawn a mark on the
  Woodpecker's forehead and left the crest where it was.
- A corrected picture that is no longer the same picture (outline under 0.72) is not used.

A four-legged character takes one more picture edit, a short-tailed one two.

**Open:** as under 5.66.1. The dents under the Rhino's red patches are in the shape and stay.

## 5.66.2 (2026-12-25)
Deploy: `bash deploy.sh mcp`. Fixes `generate_3d_model`, from ten test builds on 5.66.1 looked at from all 16 views.

**What 5.66.1 did on the server:** BS-CAPO, EN-MOLE, GEAR-X-PALADIN-SHIELD and EN-FROG are right. BS-BISONCHIEF has two horns
and EL-RHINO one bow. Still wrong: BS-KING (short tail, slits in the cape), BS-BARONESS (a second lump under the tail, no
rings, the rolling pin built twice), BS-MATRIARCH (a second pair of ears), the heads of BS-BISONCHIEF and EL-RHINO (turned),
the Bison Chief's chair (two pieces), EN-WOODPECKER's crest (beside the hat). The model check said needs_review ten times.

Deployed 2026-12-26; what it did on the server is under 5.66.3.

**Changed**
- **One drawing for the tail of an upright character.** The side picture draws it raised, the back picture hanging, and both
  were built. The side picture now shapes the model with the front one; the back picture only paints and checks it. What only
  the back shows (a bow, a buckle) is painted, not shaped. Birds are built as before.
- **Heads in strict profile.** The side pictures of the Bison Chief, the Rhino and the Matriarch had the head turned to the
  viewer. The prompt now asks for a strict profile, the picture is checked, and a turned head is straightened in that same
  picture before anything is built from it. The tail of a four-legged animal must be in that picture too (the Matriarch's
  was not).
- **Crests, mohawks and the like** named in the description are asked for on the middle line of the head, checked, and moved
  there if needed.
- **Held items from the side.** The Baroness's pin was beside her in front and ahead of her chest from the side. The side
  prompt now says which side of the body the item is on, and the picture is drawn once more when it is ahead of the chest.
- **Items on an animal's back** are asked for in the front picture (the Bison Chief's chair was not in it).
- **"Added" parts** are asked about twice, and a part the character should have is never one: Capo's and the Matriarch's own
  tails were called added. A small one that stays is a note; a second body part is still a failed check.
- **The model check** asks about each remark once more (6 at most) and passes a model whose remarks are small or not there.
  New questions: is a held item two grown together, is a four-legged animal's head turned, how many ears (also from behind).
  The first two give needs_review and no second build, and so do too many ears unless `expected_parts` names the ears. A remark about the arms
  of an animal without arms is dropped, and views that disagree about an item nobody asked for no longer count.

A character takes up to about 12 more vision questions, and one more picture edit for each thing that is corrected.

**Open:** as under 5.66.1.

## 5.66.1 (2026-12-25)
Deploy: `bash deploy.sh mcp`. Fixes `generate_3d_model`, from a review of the first 14 models built on 5.66.0 (1 pass, 6
small flaws, 7 redo).

**What 5.66.0 did on the server:** birds are birds again (EN-WOODPECKER, BS-WEDGIE), no rig marks (EN-FROG), four legs on
EN-MOLE and EN-WBOAR, NPC-RANDY faces forward. Upright characters lost their tail, and the Paladin Shield's rim is torn.

Deployed 2026-12-25; what it did on the server is under 5.66.2.

**Changed**
- **Tails on upright characters.** The side and back prompts ask for the tail when `expected_parts` or the description has
  one, and what the front hides is taken from the sheet. Both pictures are checked for the tail and drawn once more without
  it. A tail that only the back shows is no longer a conflict with the front (the back pictures of the Baroness, Capo and the
  King now all shape the model). A second build keeps the side picture.
- **The back of a four-legged animal** is checked for being a side view: its outline against the side picture's (Bison
  Chief 0.82, Matriarch 0.79, the Rhino's real back view 0.49; 0.70 is the limit), then its own question about where the
  head points. Wrong twice: left out. **The front is never left out for the back**, a second build keeps it, and the two
  builds are compared from the front as well as the side.
- **The model check** asks for tails, horns, ears and wings one at a time, in the views that show them; an expected part that
  cannot be found is a fail. Front paws on a four-legged animal count as legs (EN-MOLE was right and failed), but a second
  pair besides four legs is still a fault. One item seen from both sides is asked about again before it counts as two. A
  count of something `expected_parts` does not name gives needs_review and no second build.
- **One held item, one hand.** The prompt says what each hand does and that the other is empty; the clean picture's held
  items are counted, and it is drawn once more when the count is wrong.
- **Parts nobody drew** (the Matriarch's puff, Randy's heel spur): each clean picture is compared with the drawings, and
  drawn once more if something was added. What is left is reported.
- **Crouched, sitting, kneeling and lying characters** keep that pose in the prompts and the checks.
- **Round rims.** The Paladin Shield's rim was already cut away in the framed drawings: its lit part has the panel's own
  grey. A round drawing with gaps in its outline is now kept as a whole disc, on a background its rim stands out from.

A character takes a few more vision questions, and one more picture for each one that has to be drawn again.

**Open:** goggle straps and buckles that only the back shows are painted, not shaped (EN-FROG), lettering (BS-WEDGIE), paint
running onto neighbouring parts, doubled prop parts (Regulator's Reach, Twin-Valve Crossbow), rims that are not round
(Warhammer), the second buckle on Randy's back, the wrong lens tint on EN-BEAR and EN-GECKO.

## 5.66.0 (2026-12-24)
Deploy: `bash deploy.sh mcp`. Fixes `generate_3d_model`, from a review of 46 models built on 5.65.1 (9 pass, 19 small
flaw, 18 redo).

Deployed 2026-12-24; what it did on the server is under 5.66.1.

**Changed**
- **The reference picture is drawn from the cut-out views, not the whole sheet.** The rig plan's joints were drawn onto
  EN-FROG and the wings panel's colour key onto EN-HAWK, and both were built that way.
- **Winged characters on the parts route.** `wings`, `expected_parts` and `other_ground_contacts` reach it (they were
  dropped without a note). Wings in the description or in `expected_parts` make the body a bird even when the vision
  model says "biped"; the prompt rules out arms and hands unless arms were asked for; the picture is checked for arms
  and drawn once more if it has them. `wings="as_drawn"` keeps folded wings folded.
- **A drawing that disagrees with its partner no longer shapes the model** on the parts route (new
  `shape_views=["agree"]`; the side drawing still counts, which "auto" would leave out for upright characters). If the
  leg count is still wrong after the model's own retry, it is built once more from the clean picture alone, which adds
  a build's time to those jobs.
- **The tail step cannot take a leg.** On four legs or more a part that reaches the ground is never the tail while the
  leg count is right; on two, the legs are counted without it (a dropped tail does lie on the ground). The legs are
  counted before and after on a copy, and the original stays if one is gone. Birds keep their feather tail.
- **"The lens step did not run" and "the tail step did not run"** are said only when the step threw. The lens note was
  on all 46 jobs. The wrong lens tint on EN-BEAR and EN-GECKO has another cause, still unknown.
- **`verdict` (pass, needs_review, fail) and `failed_checks`** on every finished 3D job, in the structured result, the
  text reply and `/api/jobs`. `status` stays "done". No answer from the vision model is needs_review, not pass.
- **A character picked with `object=`** takes the character route when `expected_legs` or the description says it is one.
- A drawing left out by the checks gives needs_review (Nature Shield's grips are only on its back drawing).
- The reference prompt no longer asks for open hands on a character that holds something (likely why the Baroness's
  rolling pin and Capo's sack stayed behind; not proven).
- `tools/package.sh` builds again: its key check matched its own line.

**Open:** thin rings breaking up (Paladin Shield, Warhammer), doubled prop parts (Regulator's Reach, Twin-Valve
Crossbow), paint running onto neighbouring parts (Bunny, Elite Rhino, Weasel).

## 5.65.2 (2026-12-23)
Deploy: `bash deploy.sh mcp`.

**What 5.65.1 did on the server**

| Test | Result |
|---|---|
| Music-only dance with the new default (LTX reference dance, copied by Wan Animate 2), 10 s | **He dances**: the reference's moves, move for move, with his face and clothes. Motion 6.57 (every Wan Dancer run: 0.69-1.59). 35.5 minutes, 17.5 of them LTX making the reference. |
| The same with SCAIL-2 (three chunks) | Dances (motion 8.7), every pose matches its reference through all three chunks, no jump or colour shift at the joins. 30.1 minutes: the copy itself 11.6 minutes against 17.3 for Wan Animate 2. |
| `find_beats` | The file holds all 112 beats; 9 s, beside a running GPU job. |
| `split_image_layers`, 4 layers of a concert poster at best quality | 15 min 23 s. The title and the art deco frame came off cleanly as one layer; the player, moon and rooftops stayed together on another; one layer is plain black and one is empty. |
| Unloading every model before sampling (5.65.1) | **No gain.** Wan Animate 2: 499 s and 467 s for a 77-frame window, 454 s without it. SCAIL-2: 335 s for an 81-frame chunk both ways. After freeing 9 GB the model still got 7.6 GB: ComfyUI keeps the rest for the sampling itself. |

**Changed**
- **The reference dance is made at 480p at the standard level.** It is only read for its motion, at 480x832 and
  16 fps; at the server's best level and 720p LTX spent 17 minutes on it, most of it in refine passes run wholly off
  the card. Also for the dance shots of `create_clone_music_video`. Not yet run.
- **`copier="auto"` is SCAIL-2 where its files are installed**, else Wan Animate 2 (`copier="animate2"` still picks
  it). Two comparisons on this card with the same photo and clip: 5 s in 5.9 minutes against 8.7, and 10 s in 11.6
  against 17.3.
- **Unloading before sampling is off** unless `FREE_BEFORE_SAMPLING=1`. It did what it was built to do and that did
  not make anything faster; my reading of the log in 5.65.1 was wrong.
- `split_image_layers` counts a layer under 1% as empty and says when the model found fewer parts than were asked
  for (the poster's fourth layer held 0.3% and passed as "0% of the picture").

## 5.65.1 (2026-12-23)
Deploy: `bash deploy.sh mcp`. Nothing in ComfyUI or the singer service changes.

**What 5.65.0 did on the server** (every new path ran)

| Path | Result |
|---|---|
| `find_beats` | 150 BPM, 4 beats in a bar, 112 beats in a 45 s song, in 5 s. The file lost its beat list (fixed below). |
| `isolate_voice`, speech mixed with storm noise at equal level | The voice file matches the clean speech: correlation 0.985, SI-SDR 15.0 dB (the mix: 0.706 and 0 dB). The rest file matches the noise as closely and holds no speech. 6.7 s of sound in under a minute on the CPU. |
| `isolate_voice`, the storm scene | Looked empty: the clip holds one spoken line. Transcripts: "There you are" in the source and in the voice file, no speech in the rest file. |
| `remove_video_background` | 168 frames at 832x480 in 66 s, hair strands kept; 151 frames at 1280x704 on green in 40 s. |
| `split_image_layers`, 3 layers of the cart | 4 min 33 s with the first load of 20 GB. The PNGs have transparency. Layer 1 is the white background, layer 3 a clean cart body, layer 2 the handle with a smeared guess at what was behind the cart. |
| `copier="scail2"` against Wan Animate 2, same photo and 5 s clip | SCAIL-2: 5 min 53 s, one chunk, and it follows the clip more closely (motion 1.01 against the clip's 1.22; Wan Animate 2: 0.66 in 8 min 41 s). Chunks after the first have not run yet. |
| Wan Dancer, careful plan, high energy | 65 minutes for 5 s, and the man lifts his forearms. Motion 0.69: less than the quick plan. |
| Wan Dancer, quick plan, max energy (music drive 1.6) | 16 minutes; a sway (motion 1.2). |

**Speed**
- **A model larger than the card now gets the card.** ComfyUI's log for Wan Dancer: "loaded partially; 5148 MB usable,
  4946 MB loaded, 12546 MB offloaded". The 18 GB model was loaded while the text encoder (6.4 GB), CLIP vision and
  the VAE were still on the card; a model that cannot fit whole is given what is free at that moment. The encoders
  left afterwards and 8.6 GB sat unused through the sampling, at 135-150 s a step. Other models in the same log get
  12.3-12.9 GB. Every model is now unloaded right before sampling for Wan Dancer, Wan Animate 2, SCAIL-2 and Wan
  S2V (`FREE_BEFORE_SAMPLING=0` turns it off; `FREE_BEFORE_SAMPLING_MODELS` names more). **Not yet measured.**
- `find_beats` and `isolate_voice` run in the lane beside the GPU queue, as captions and edits do: both are CPU work,
  and a 5-second beat job waited behind an hour of dance videos.

**Dance**
- **A music-only dance copies a reference dance by default** (LTX makes the dance, the copier puts it onto the
  person). Wan Dancer has now been run five times here, on both plans and up to the strongest music drive, and has
  never produced more than a sway; it stays as `engine="dancer"`.
- The careful plan is no longer chosen at the best quality level, and its estimate is three times the quick one.
- `copier="auto"` stays Wan Animate 2 until SCAIL-2's chunk-to-chunk continuation has run.

**Fixed**
- **`find_beats` lost its beat list.** The file held the job's details and the number of beats, not the beats: the
  details file of a result is `<its name>.json`, which for a JSON result is the result itself, and it was written
  second. One file now holds both.
- **`isolate_voice` did not say how much voice it found.** The result now says where the voice track holds sound
  ("for 3.8 s of 10.0 s (4.8-7.8 s, 9.0-9.8 s)") and warns when that is under a second or a tenth of the recording.
- **Jobs of the new tools read "queued" while they ran** (find_beats, isolate_voice, split_image_layers) and had no
  run time, so they could never get a learned time estimate. Each now marks itself as started.
- The Models page asks for the files the dance defaults use (Wan Animate 2, not Wan Dancer).

**New**
- **Cuts on the beat in `create_clone_music_video`** (`beat_cuts`, default true). When the shot plan is first made
  the song's beat grid is read, and each cut between two shots moves to the nearest downbeat within 0.6 s. A cut
  placed by where the singing starts or stops moves at most a quarter second, to any beat. No shot becomes shorter
  than 2.4 s, the first start and the last end stay, and without the singer service the plan is as before. The
  result says how many cuts moved. Not yet run on the server.

## 5.65.0 (2026-12-23)
Deploy: `bash deploy.sh mcp singer`. The singer image is rebuilt (two small packages are added; PyTorch stays as it
is), which takes a while; `bash deploy.sh mcp` alone gives everything below except `find_beats` and `isolate_voice`,
which then say that the singer service needs the rebuild. Nothing in ComfyUI changes.

The gap fills from the research of 2026-12-23. **None of the five new paths has run on the server yet**; each is
built from node inputs read from the running ComfyUI 0.49.0 (`/object_info`) or from the packages' own source, and
checked without a GPU as far as that goes.

**Checked on the server first (5.64.0)**
- `relight_image`: golden hour from the left on the wooden cart: the light and the shadow moved, the cart did not
  (Qwen, 64 s for two takes). The candle preset on FLUX 3 Klein lit the scene and also **put a lit candle into the
  cart**. Fixed here: the instruction now says the light's source is outside the picture and nothing is added.
- `generate_video(multi_shot=...)`: three shots in one 10 s clip, cuts at 3.8 s and 7.1 s, the same woman in the
  same coat in all three (6 min 38 s). The first shot showed the stairs outside the tower instead of inside.
- `generate_texture(maps="learned")` (Comfy Tatami) ran first time: oak planks, 5 min 46 s including the first load
  of its 30 GB, against 34 s for derived maps. Learned maps read the boards as flat with grooves between them;
  derived maps turn every dark stain into a pit (height and occlusion follow the colour). The learned normal map
  holds the grooves and little of the fine grain, and the height map has a bright bump at each knot.
- The dance tests were refused with "the photo looks like it shows someone under 18". The photo was never looked
  at: the vision model was down, and the check blocks when it cannot look. Fixed here (the wording, not the block).

**New tools**
- **`remove_video_background`**: the subject of a clip on a transparent background (WebM with alpha, or ProRes
  4444), on a plain colour for a chroma key, or as the black-and-white matte alone; the matte is always delivered
  too. BiRefNet, the cut-out model already installed, on every frame, in pieces of 48 frames, with the matte
  smoothed over three frames against flicker. Up to 2 minutes, worked at up to 1280 px. Nothing to download. The
  research's first choice (SAM 3.1 + MatAnyone 2) needs a custom node pack and is not built.
- **`split_image_layers`**: one picture into 2-8 transparent layers that stack back into it (Qwen-Image-Layered,
  Apache-2.0; ComfyUI's own template with core nodes: 20 steps at 640 px, or 50 steps / 1024 px on request). 21 GB to
  download (the Models page offers it). The result is checked: a layer that came back empty, or layers without
  transparency, is said in the job's warning.
- **`find_beats`**: every beat and downbeat of a song, the tempo and the beats in a bar (Beat This! 1.1.0, MIT), as
  JSON, plus an mp3 of the song with a click on each beat to check the grid by ear. In the singer service, on the
  CPU. Other pipelines can ask for the grid (`gapfill.beat_grid`, `gapfill.snap_to`); none uses it yet.
- **`isolate_voice`**: a recording (or a video's sound) split into the voice and the rest at 48 kHz (Inworld Voice
  Isolator 1.5, Apache-2.0): the main speaker, everyone who speaks, or sung voices in stereo. In the singer service,
  on the CPU, so the GPU stays free; its 524 MB download at the first use.

**Dance**
- **SCAIL-2 as a second copier**: `generate_dance_video(copier="scail2")`. It follows the dance clip frame by frame
  with a SAM 3.1 mask of the dancer (which the model needs even for one person), in chunks of 81 frames that each
  continue from the last 5 frames of the one before; 6 distilled steps, or 40 full steps with `plan="careful"`. With
  music only it copies an LTX reference dance, as Wan Animate 2 does. `copier="auto"` stays Wan Animate 2 until the
  two have been compared on this card. 19 GB to download (SAM 3.1 and the shared Wan files are installed already).
- A photo that could not be checked is refused as before, and the refusal now says so ("the photo could not be
  checked (the vision model is not answering)") instead of claiming it looks under 18.

**Smaller**
- Time estimates keep runs apart by copier, cut-out output, layer count and what is kept of a voice.
- The singer service lets a tool ask for a longer limit than the judges' 20 minutes (to 2 hours).
- The console lists the four new tools under pictures, video and songs.

Not built from the research: speaker diarisation, AudioSR and Seed-VC (each needs its own environment), and the
beat grid inside the music-video cutters.

## 5.64.0 (2026-12-23)
Deploy: `bash deploy.sh mcp`. Nothing in ComfyUI changes. The console was run in Chrome before release; the four
generation changes below are built from sources read on 2026-12-23 and **have not run on the server yet**.

Verified on the server first: 5.63.6's fix. The best-level truck video took 527 s and 584 s with RAM short (13-19 GB
free), against 784-894 s before; ComfyUI's log shows its cache being cleared and 24 small results kept, and the first
pass is no longer sampled twice.

**Console**
- **A new look.** Work has a temperature: waiting is cold steel, running is molten, finished has cooled to patina,
  failed is slag. Surfaces are darker cast iron with a lit top edge and a fine grain; the running job is the one hot
  thing on the page (glow, a heat-coloured bar with a bright tip, a larger clock). Status pills, table rows, buttons,
  fields and the menu follow. All colour tokens kept their names; motion is off when the browser asks for less.
- **Dashboard: results first.** The four number tiles and the half-width service table became one line (counts on the
  left, a dot per service on the right; a service with a problem is listed below with what it said). Latest results
  fill the width as a gallery of larger pictures.
- **Quick create.** One line on the dashboard: Picture, Video, Music or Sound, a description, the library, Make it.
  It uses the tool's defaults at the quality set above; "All options" opens the full form. The page does not redraw
  while you type there.
- **A sound player** in place of the browser's own bar (which looked different in every browser and did not fit a
  card): play and pause, a slider, the time; one sound at a time, and it stops when you leave the page. In Files,
  Uploads and Voices. Sound cards are now the same height as picture cards.
- **Choices say what they are.** A help text that lists its options ("klein" (...), "krea" (...)) is shown as a list,
  one line per choice, with the chosen one lit. A bare list of the values the control already shows is dropped.
- Checked in Chrome on 18 pages at desktop width and 4 at 390 px: axe-core reports no violations; quick create, the
  player and the option lists were driven by script.

**Generation** (not yet run on the server)
- **Dance videos (Wan Dancer): energy now reaches the pass that decides the dance.** Three live runs on 2026-12-22
  barely moved at any energy. Read at the source (ComfyUI's template and node code, the model's own scripts): the
  dance is planned by the global pass, and the amplitude words went to the local pass only, which fills in between
  the plan's keyframes and cannot add movement. Energy now also sets how hard the music drives the plan
  (`audio_inject_scale` 0.8 / 1.0 / 1.3 / 1.6), and the local prompt uses the wording of the model's own captions.
  New `plan`: "careful" plans the dance in 25 steps at CFG 5 without the speed-up LoRA (at CFG 1 the negative prompt
  that says "static" was not applied); "quick" is the 6-step plan as before; "auto" is careful at the best level.
  This is a diagnosis from reading, not a confirmed fix: it needs a run. SCAIL-2 (motion transfer, native in ComfyUI
  0.49) is the next step if the plan still does not move.
- **generate_video `multi_shot`**: 2 to 4 shots in one LTX-2.5 clip, with the same characters, light and voices across
  the cuts. LTX-2.5 does this from the prompt alone (model card and Lightricks' prompting guide): one paragraph, each
  cut said in words. The tool builds that paragraph, turns the prompt rewriter off (the guide's own enhancer asks for
  "a single continuous take") and skips the DFR passes (frame doubling would blend the cuts).
- **relight_image**: the same picture under another light (eleven named lights or your own words, an optional
  direction), on the edit models already installed, worded the way Qwen-Image-Edit's relight LoRA is prompted, with
  everything but the light told to stay. No new files.
- **generate_texture `maps`**: "learned" uses Comfy Tatami (Apache-2.0): base colour with the baked light removed,
  normal, height, roughness and ambient occlusion from one deterministic step per map, no text encoder. "auto"
  (default) uses it once its files are installed (Models page, "Comfy Tatami", about 30 GB) and the derived maps
  until then; a Tatami failure falls back to the derived maps and says so. The graph is ComfyUI's own template; the
  node inputs were read from the running server. Tatami's normal map is DirectX and is turned to OpenGL; it predicts
  no metalness, which stays the material's rule. VRAM on a 16 GB card is not published anywhere.
- Time estimates tell a careful dance plan from a quick one.

**Researched, not built**: SCAIL-2 as a second dance engine (files and node settings are in the research notes);
video matting (SAM 3.1 mask, then MatAnyone 2, which is non-commercial; BEN3 as the prompt-free option); Qwen-Image-
Layered; five small audio tools (Beat This! for downbeats, Inworld Voice Isolator for speech clean-up, Nemotron 3
Diarization, AudioSR, Seed-VC 44.1 kHz): packages, calls and licences are in the notes, none is wired.

## 5.63.6 (2026-12-22)
Deploy: `bash deploy.sh mcp addons` (the add-on restarts ComfyUI).

- **A video is no longer sampled twice when RAM is short.** After the server came back with the 4060 Ti on 8 lanes, the
  best-level LTX-2.5 video took 784-894 s in four runs out of five, against 464-503 s the same morning (552 s in the
  fifth). In each slow run ComfyUI loaded the 13 GB text encoder a second time, read the 21.5 GB model a second time
  and sampled the first pass a second time, in the middle of the job. The host had 6-9 GB of RAM free while the job
  sampled (about 73 of 125 GB is the LLM server's), under ComfyUI's 14 GB headroom (`--cache-ram 14`), and ComfyUI
  0.49 then drops every cached result of the running prompt, biggest first, until enough RAM is free. Nothing is
  collected inside that loop and the RAM is held by the model that is sampling, so the loop runs to the end and the
  first pass's latent (a few MB) and its conditioning go too; the third pass needs them, so their nodes run again.
  The add-on now keeps the results that hold nothing but numbers, text and tensors of under 256 MB together out of
  that one call. Models, text encoders, VAEs and large tensors are dropped as before, so the RAM ComfyUI could free it
  still frees. Checked against ComfyUI 0.49.0's own `RAMPressureCache.ram_release`: as it is, all ten test results
  are dropped; wrapped, the five small ones stay and the models and the 1.3 GB of frames go. **Not yet run on the
  server.** `MEDIAGEN_KEEP_SMALL_RESULTS=0` turns it off, `MEDIAGEN_KEEP_SMALL_MB` sets the limit; ComfyUI's log says
  when it kept something.
- What this does not change: with that little RAM free ComfyUI still drops the models it has in memory between
  steps and reads them from disk again (about 12 s for the video model), and the refine passes still stream most of
  the model to the card. The times of the morning need the RAM of the morning.
- Not the cause, checked and ruled out on the way: the riser (the lip-sync dub went from 1027-1048 s to 785 s and
  the upscale from 230-233 s to 213 s on it), THP defrag (it was back on `madvise` after the reboot and is `defer`
  again; one fast and two slow runs followed), and the ZFS ARC (capped at 15 GB, 12.7 GB used).

## 5.63.5 (2026-12-22)
Deploy: `bash deploy.sh mcp`.

From the live run of 5.63.4. The dub is on time with its wording kept (line 1 ends 0.1 s after the speaker, line 2
with her). The cart went backwards: only the two rear wheels came off.

- **3D assemblies: one rule fits the plan to the model, for every plan.** The planner writes a different plan each
  run, and 5.63.3's and 5.63.4's two rules each fitted the plan of the run before. This run's plan had the handle at
  75-100 % of the length, overlapping the body (20-80 %), with the wheels poking out past both ends of the body;
  neither rule applied, the front wheels' places lay under the handle in empty air, and the handle's narrow place
  missed the handle. Now: a part that lies mostly beyond the body's end, at an end where the model is thin, gets the
  model's thin end (full width, and full height when it is the only part there); all the other parts together are
  laid over the rest of the model, from the rearmost to the foremost of them. Checked on the models and plans of the
  last three live runs (5.63.2, 5.63.3, 5.63.4): in each, every part's place then holds model surface where the
  front wheels' and the handle's held none, and the rear wheels' places lie over the real rear wheels. Not yet run
  live; the plan still decides which parts exist and what they are called.
- **Time estimates come from this server's own runs.** Every tool had one written sentence from when it was added
  ("about 2-4 minutes"), and the times have moved since. Measured on the 186 finished jobs on the server:
  create_3d_assembly said 30-120 minutes and takes 8; generate_3d_model said 10-25 minutes and takes 51; a dub with
  lip sync said 2-4 minutes and takes 17; generate_music said up to 8 minutes and takes 2; upscale_video said 1-2
  minutes and takes 4. A new job now shows the middle run time of the last (up to 8) finished jobs like it: the same
  tool and workflow and the same settings that choose the model, the quality level and the picture size, at about
  the same length (or in proportion to the length when only other lengths ran), with the range those runs took. With
  fewer than two such runs the written estimate stays. Old runs drop out as new ones come in, so the numbers follow
  a hardware change after a few jobs. The estimate is set when the job is queued and does not move while it runs.

## 5.63.4 (2026-12-22)
Deploy: `bash deploy.sh mcp`.

From the live run of 5.63.3. The wooden cart came apart into body, handle and four wheels for the first time, and the
dub kept its wording ("Bienvenidos al taller.", "Hoy arreglamos una silla que ha sobrevivido a tres dueños."); three
things were still wrong.

- **3D assemblies: the rear wheels were not the rear wheels.** The parts called Wheel_RL and Wheel_RR were two bumps
  under the middle of the floor (the shape model had put a third half-wheel on each side); the real rear wheels stayed
  in the body. The plan began its body at 27 % of the length with nothing behind it, while the model's body begins at
  its end, so every place inside the body lay a quarter of the body too far forward. An end where the plan leaves
  room beyond the body and puts no part is now the body's: the body is taken to the model's end there. On the model
  of the live run the rear wheels' places then lie over the real rear wheels and the front ones over the front
  wheels. The bumps stay part of the body; they are the shape model's, and are not removed.
- **3D assemblies: a hinge lies where the part meets its parent.** The handle was hinged at "front bottom" of its own
  box, which is its free tip, 20 cm from the cart: opened, it swung away into the air. When the plan's hinge line is
  far from every point where the part touches its parent, the pivot moves to the middle of those points (a note says
  so, and the joint review leaves it alone). A door, a lid or a bonnet touches its parent along its whole rim, so
  nothing changes for them.
- **Dubs: a slow voice may be brought up to a normal pace.** The cloned voice copies the speaker's pace: "Bienvenidos
  al taller" took 2.1 s (under 4 syllables a second), and at the fixed limit of 1.25 it ended 0.4 s after her
  "Welcome to the workshop", pushed the second line 0.3 s late, and that one ended 0.5 s after she stopped. A take
  slower than a normal pace (6.5 syllables a second) may now be sped up to that pace, at most 1.5 times; a take at a
  normal pace keeps the 1.25 limit. A line's room is the speaker's own time plus 0.2 s (was 1.15 times it plus
  0.25 s). With the live takes: line 1 ends 0.2 s after her, line 2 starts on time and ends 0.2 s after her (worked
  out from the measured takes, not yet run).

## 5.63.3 (2026-12-22)
Deploy: `bash deploy.sh mcp`.

- **Dubs keep what was said.** 5.63.2's dub was on time (it starts with the speaker and ends 0.1 s after her) but
  got there by dropping meaning: "Welcome to the workshop" became "Bienvenidos", and "Today we fix a chair that has
  outlived three owners" became "We fix an old chair". Three causes, three changes:
  - the time a line gets also runs to where the voice is last heard (the transcript ended lines 0.2 s early, as it
    started them early);
  - a spoken line that does not fit first has its inner pauses shortened (the voice engine paused 1.1 s inside a
    3.15 s line: the pauses, not the words, made lines overrun);
  - the syllable figure given to the translator is a target, every fact stays, and a line is said again in fewer
    words only when it still cannot fit at the fastest tempo, never below three quarters of its length.

- **3D assemblies: the plan's places are fitted to the model that was built.** The cart failed three live runs
  three different ways, and the cause under all of them is that the planner writes each part's place from the
  picture, as shares of the whole length, before there is a model: "body 10-90 %, handle 90-100 %", while on the
  model the body ends at 60 % and the handle is the other 40 %. The front wheels' places lay under the handle in
  empty air. When the model has a thin end and the plan has its own part there, the plan's body is laid on the
  model's body and the end part gets the thin end at its full width. On the model of the last live run every
  part's place then holds that part (the handle and both front wheels held nothing before). Not yet run live.

## 5.63.2 (2026-12-22)
Deploy: `bash deploy.sh mcp`.

- **Dub of a short clip failed in 5.63.1** ("too little clear speech (under 3 s) to copy the speaker's voice") on a
  clip with 4.3 s of speech: moving each line's start to where the voice is first heard made a 1.3 s line 1.0 s
  long, too short to count towards the voice sample. The voice sample is taken by the transcript's own times again;
  only the placing of the dubbed lines uses the heard start.
- **Torn wheels get the good wheel's copy again.** 5.63.1's guard against a copy in mid-air refused it for exactly
  the wheels that needed it (a torn cut's circle is another size): live, two rear wheels stayed torn. The test is now
  whether the model has a wheel where the copy would go (half of the copy's points on the model's surface).

## 5.63.1 (2026-12-22)
Deploy: `bash deploy.sh mcp`.

From the live checks of 5.63.0 and what the owner saw in them:
- **Dubs follow the speaker's own timing.** A dubbed line had everything up to the next line as its room, so at
  the end of a clip a 4.3 s Spanish line stood in for 2.9 s of speech, was not sped up, and went on 1.2 s after the
  speaker's mouth had closed; the first line began 0.4 s before she spoke (the transcript's start, not the voice's).
  Now a line gets the speaker's own time (15 % more, plus a quarter second of the pause), starts where the voice is
  first heard, and a line that came out a quarter too long is translated again within a syllable limit and spoken
  again before it is sped up (1.25x at most). The translator is given the limit from the start. The job says how
  many lines were shortened and whether any still run past the speaker.
- **3D assemblies: the front/back decision is checked against the shape.** The vision check turned the wooden cart
  round, which put its handle at the plan's back: both rear wheels' places were empty, the handle's box cut the body
  and the name finder's masks were rejected by place (2 wheels and a boxed handle instead of 4 and a handle). Where
  the model is tall along its length is now compared with where the plan's parts are tall; on the live model the two
  ways round agree with the plan -0.74 and +0.78, so it would have stayed as it stood. A plan that is as tall at both
  ends (a car) leaves the vision check's answer alone.
- A good wheel's copy is no longer hung on a cut that is not a wheel (another size, or another height): live, the
  copy ended up in mid-air beside the cart. The part is named in the warnings instead.
- An assembly warns when a part the plan puts in the middle (the cart's handle) sits off to one side on the 3D
  model (27 % of the width on the live cart). It does not correct it: the shape model built it that way from one
  three-quarter picture.
- **retake_video keeps everything outside the stretch.** Its result was still the whole Retake render (36 dB from
  the source outside the stretch, measured live); only the automatic repair had been spliced. Picture and sound
  outside the stretch are the original's (the sound inside is the redone one, or the original's with "video_only";
  with "audio_only" the picture is copied untouched).
- The log no longer fills with one line per status poll (they pushed everything else out of the console's view).

## 5.63.0 (2026-12-22)
Deploy: `bash deploy.sh mcp rig singer addons` (the MCP image gains the rtree package; the rig service, the singer
service and the ComfyUI add-on changed; the ComfyUI image itself did not).

A full audit: four code reviews (server and console API, 2D pipelines, 3D, console), the console checked in a
browser, the untimed pipelines run, and the past research compared with the code. The fixes, by what you will notice:

**Sound and picture**
- Talking videos made with LongCat (the presenter's default at the best level) carried the 16 kHz mono copy of the
  voice that drives the lips. The full-quality narration is now laid back over the picture.
- Colour matching between shots had a wrong offset: matched clips could shift up to about 9 levels in brightness.
- Clips from InfiniteTalk, Wan Animate and Wan S2V are BT.601 and were scaled into HD timelines unconverted and
  untagged (greens darker, reds shifted). They are converted once, and every file the server writes says what its
  colours are.
- Timelines (films, music videos, explainers, presenters) re-encoded the picture 3 to 9 times. Work files are now
  lossless and the delivery file is encoded once; sound stays uncompressed until the last step; a sound-only change
  copies the picture.
- Timelines take their frame rate from the clips (a 25 fps presenter was laid on a 24 fps timeline; 32/30/24 fps
  shots on a 25 fps one).
- A kept Retake repair replaces only the repaired stretch, frame-accurately, instead of the whole clip.
- Dubs: every take is trimmed and levelled, the mix levelled in two passes. Podcasts: two-pass levelling.
- upscale_video joins its parts without another encode when the size matches.

**Picking the best take**
- A take whose judge failed could win: a missing score counted as neutral. Takes are compared on the scores all of
  them have, and a take whose check failed ranks lower. Clipping and dropout checks run when the judges are down.
- At the best level, the key pictures inside films, music videos and explainers are best-of too (one take before:
  40 s of picture decides 8-14 min of video).
- The lettering check counts words in any order. A correct chalkboard read as "Fresh 7am bread" scored 77 % and
  cost two more renders (found live: 210 s where 39 s was enough).
- New warnings without a model: a flat or blank picture, clipped or oversaturated colour, an empty cut-out.
- generate_video says that negative_prompt has no effect on the distilled LTX graphs.

**3D assemblies (the cart)**
- The model is straightened before its parts are compared with the plan (a 10 degree turn lost 2 of 4 wheels).
- Parts are matched by how well they cover the planned place on each axis, not by volume (thin wheels, poles and
  hubs never matched); segments are joined when they only fit together.
- A part that was not found no longer cuts its whole box out of parts that were (this tore the front wheels).
- Parts found by name are made whole from the P3-SAM segments they mark and grown over hidden faces.
- Colours carry over to split parts (the image had no rtree, so it failed silently); the root is no longer a copy of
  the whole model; box cuts, name-only parts and weak matches are said in the job's warnings.

**Console**
- Every tool can be reached: create_3d_assembly, retake_video, repaint_music, remove_object_from_video,
  segment_image and list_recordings had no entry. "Music video of real people" could never be queued, and
  make_graphic's template was not sent.
- The result of Queue job shows where you are looking (it was written below the button bar, off screen).
- Time estimates on the queue, the job lists and the job page. Settings for all seven preferences.
- Keyboard and screen-reader access: every field labelled, rows open from the keyboard, text contrast at least
  4.5:1 (454 accessibility faults over 32 pages, now none). Phone width: nothing wider than the screen, larger
  buttons.
- The font is served by the console itself (it was loaded from Google Fonts: the one outside request the page made).
- Errors from the server are shown (21 buttons failed silently); changing the library keeps what you typed.

**Server**
- Private library: the trash listing, restore and the notification settings leaked private names and paths without
  the PIN. The age check now covers every file a private job keeps (best-of alternates and long videos were not
  checked); a file that cannot be checked is not kept.
- Jobs that finish with a weaker result (a failed trim, loop, encode, audio restore, text check or finishing step)
  say so in their notes.
- Waiting on a busy singer or LeVo service ends after an hour; a hung scorer is stopped after 20 minutes.
- The idle memory release re-checks that nothing is running before it unloads, and works after a restart.
- Tools refuse unknown arguments by name (they were dropped silently on the MCP side).
- Login: the wrong-password limit can no longer be reset with a forged header. With MCP_TOKEN set and no
  GUI_PASSWORD, the console asks for the token (CONSOLE_OPEN=1 keeps it open).
- The compose example warns that ports 8188 (ComfyUI) and 8196 (LeVo) are open to the LAN without a login.

Not changed, by decision or because it needs runs on the GPU: see the audit report (models to A/B, the calibration
set, rig checks that need Blender).

## 5.62.6 (2026-12-21)
Deploy: `bash deploy.sh mcp addons`.

- **Model files load from disk about twice as fast.** ComfyUI (without dynamic VRAM) reads a model through mmap on one
  thread, which gets 0.84 GB/s from the model drive here; a plain read of the same files gets 2.2-2.5. The add-on now
  reads the weights a model is about to take on 4 threads first (2.0 GB/s measured), and ComfyUI's copy then runs
  from memory (about 7 GB/s). Together that is about 1.6 GB/s where it was 0.84: an estimated 20 s less on a video
  whose models are not in memory yet. Weights already in memory are left alone, nothing is changed in what is loaded,
  and a failure falls back to the old path. `MEDIAGEN_WARM_LOAD=0` turns it off, `MEDIAGEN_WARM_THREADS` sets the
  threads (8 and 16 were slower than 4 on this drive). ComfyUI's log says what was read and how fast.
- `--disable-mmap` does not help here: in this mode ComfyUI 0.49 still reads through the mmap and only copies each
  tensor out. With dynamic VRAM on, ComfyUI reads the file itself (not tested on driver 580.173; it crashed 590.44).

## 5.62.5 (2026-12-21)
Deploy: `bash deploy.sh mcp comfyui addons`.

- **Character sheets draw about twice as fast.** Each view and take was its own ComfyUI prompt, so the text encoder and
  the picture model were swapped in and out of the card for every picture. All of them (up to 8) now go in one prompt:
  prompts read first, then everything drawn, then decoded. On the test sheet (4 views, 2 takes) ComfyUI time went from
  773 to 325 s and all 8 pictures are the same to the pixel (512 s in a run where the card stalled for a while). If the combined prompt fails, the views are drawn one by
  one as before. Applies to the Qwen engine; the Klein engine is unchanged.
- **3D assembly part splitting works again, and stays working.** Its environment was stored inside the ComfyUI container,
  so rebuilding that image (5.62.3) removed it: P3-SAM failed on "No module named 'spconv'", parts were cut by boxes,
  and a test cart lost two wheels. The environments now live on the data volume (`/data/comfy-env`, `/data/pixi`), and
  ComfyUI's start log says so when they are missing. `addons` installs them again this once.
- **A 3D assembly waits for the prompt LLM.** It failed with "Connection refused" when the LLM was briefly away at the
  planning step. It now waits up to 5 minutes (`LLM_DOWN_WAIT`) and carries on.
- **Correction:** the host setting that stops compaction stalls is THP defrag `defer`, not `defer+madvise` (5.62.3's
  Health text and HARDWARE_X299.md said the latter). `defer+madvise` still stalls programs that ask for huge pages.
  Health now treats it as slow too. media-mcp is not affected: NumPy's requests are off in its image.
- HARDWARE_X299.md: X299 does not take 1Rx16 memory sticks.

## 5.62.4 (2026-12-21)
Deploy: `bash deploy.sh mcp singer` (the singer image changed).

From a timing pass over pictures, text-to-video, speech, sound effects, songs, instrumentals and background music
(total time against ComfyUI's own time per job).

- **The audio judges stay loaded between jobs.** Every scoring call started a new process that imported PyTorch and
  loaded its judge models again; scoring took 12-14 s for speech and sound effects and 34 s for a song. Score jobs now
  go to one long-lived process in the singer service, stopped after 15 idle minutes (`SCORE_KEEP_SECONDS`, 0 = the old
  way) so its RAM comes back. Singing, separation and analysis keep a process per job. Not yet timed on the server.
- **Shorter waits between steps.** ComfyUI and the audio judges were asked every 2 s whether a step had finished; now
  every 0.25 s at first, easing to 2 s for long steps. A busy singer is retried after 1 s instead of 5 s.
- **Setting worth changing:** `VOICE_FORCE_OFFLOAD: 'true'` makes VoxCPM2 load its model again for every take. The
  default is false.

## 5.62.3 (2026-12-21)
Deploy: `bash deploy.sh mcp` (and `comfyui` when convenient, for the same setting in ComfyUI).

- **The real cause of the slow 3D clean-up: memory compaction.** NumPy asks Linux for huge pages for every large
  array, and with THP defrag on "madvise" each request waits for the kernel to compact memory into a 2 MB page.
  Strata's pinned memory leaves RAM too fragmented for that: the box showed 1.2 million compaction stalls since boot,
  98.5 % failed. With NumPy's requests turned off (`NUMPY_MADVISE_HUGEPAGE=0`) the same container ran a k-d tree in
  4.3 s instead of 20.5 s and a 4k matmul in 0.15 s instead of 6.1 s; the texture blend had taken 631 s. The setting
  is now in the media-mcp image (and the ComfyUI entrypoint, and the example compose).
- **Every other large neighbour search in the 3D code uses all cores** (3D assembly fitting, part attachment and
  placement, eyewear), as the texture code does since 5.62.2. Same results.
- **docs/HARDWARE_X299.md** has the measurements from the running box and notes for the planned RAM upgrade.
- **Health shows host memory compaction**: "slow" with the counts and the fix when NumPy work would stall on it,
  "off" once the setting is in.

## 5.62.2 (2026-12-21)
Deploy: `bash deploy.sh mcp addons` (the add-ons carry the new ComfyUI endpoint; no image rebuild).

- **The 3D texture blend is several times faster.** After 5.62.1 the blend with the Hi3D paint still took 11 minutes
  on the server (one core busy, the box 87 % idle). 80 % of it was one neighbour search, run on a single core, and
  `np.nanmedian`. The search now uses every core, the median comes from one sort, and each mark is checked inside its
  own bounding box instead of a full 2048 x 2048 mask per mark. The colour map is identical texel for texel (checked on
  the A/B bear); here the whole clean-up went from 63 to 33 s on 2 cores, and the server has 20 threads. All the
  texture code's neighbour searches use every core now.
- **"Release GPU and system memory" in Health.** Free GPU memory unloads ComfyUI's models, but media-comfyui still
  held 27 GB of RAM afterwards. The new button (and the 10-minute idle timer) calls ComfyUI-MediaGen's
  `/mediagen/release_ram`: it does what /free does, then empties PyTorch's pinned-host cache and trims the heap, and
  says how much memory ComfyUI held before and after. It refuses while a job runs. Between a job's stages the plain
  /free is still used. With an older add-on it falls back to /free and says so.

## 5.62.1 (2026-12-21)
Fixes from the Direct3D-V3 1.1 refine A/B. Deploy: `bash deploy.sh mcp`.

- **UltraTex clean-up no longer stalls for half an hour.** The UltraTex bake (twice the final size, 4096 for a 2048
  map) was blended with the Hi3D paint, checked for invented detail and colour-matched before it was reduced. At
  4096 the blend needs about 10 GB in media-mcp. With Strata's locked memory and ComfyUI's model cache leaving about
  13 GB free, the box swapped, and these steps took 29 to 40+ minutes on the A/B builds; the same steps take under
  a minute at 2048. The bake is now reduced to its final size first and the blends run at that size; the blend masks
  are feathered, so the result looks the same.
- **One picture now refines with Direct3D-V3 1.1 at 1024 by default.** `refiner="auto"` for a plain one-picture
  build picks the built-in Direct3D-V3 1.1 refiner when its stages are installed (else Hi3D, as before). On the A/B
  (bear king, fox knight, lantern, seed 611) it was clearly sharper than Hi3D on the bear (buckle, crown; Hi3D left
  grey specks on the cape hem), a little sharper on the fox (breastplate emblem, plate edges), level on the lantern,
  and quicker on the GPU (bear 581 against 686 s, fox 251 against 320 s). Console setting `refiner_single`
  (direct3d_native / hi3d) switches it back. One drawing cut from a sheet keeps its 5.38.2 rule (no refiner).
- **`d3d_precision` setting works.** 5.62.0 read it but the settings list did not allow it, so bf16 could not be
  chosen; int8 / bf16 are now accepted.
- **A 1536 Direct3D-V3 refine that comes out as thin sheets is flagged.** On the A/B, 1536 looked the same as 1024 on
  the bear and the fox at about twice the GPU time (bear 20 against 10 minutes), and on the lantern it punched holes in
  the candle and chipped the base (52 % thin sheets against 0 % at 1024). A 1536 refine above 30 % thin sheets now
  carries a warning to rebuild at 1024 (a warning only: feathers and capes are thin on purpose). 1024 stays the
  default detail.
- **Progress labels for every UltraTex clean-up step** (reducing, blending with Hi3D, repainting invented detail and
  matching colours, mending seams). Before, "painting six views" stayed up through all of them.
- **Clay picture label** says whether the clay render is for the shape or for the refiner, and the build step after it
  says "building the 3D model (shape, then Direct3D-V3 refine)" instead of keeping the clay label.

## 5.62.0 (2026-12-20)
Direct3D-V3 1.1 brought up to the recipe PixelArtistry tested on 16 GB (their Direct3D-V3 1.1 update, 16-20 Dec).
Deploy: `bash deploy.sh mcp`.

- **The 1.1 recipe on ComfyUI's built-in nodes.** With 1.1 stages the refiner now samples as ComfyUI's own graph
  and PixelArtistry's workflows 01/05 do: 15 steps, lcm / simple, KSampler cfg 1 with CFGOverride 4 over 10-90 % of
  each stage, every stage from 512 at full denoise (`d3d_guidance` "auto" = "override" on 1.1). Before, 1.1 ran the
  1.0 settings (euler, cfg 4, 16 steps, fdg 9). "fdg" stays an option, at PixelArtistry's 1.1 fine-detail value 5.5
  (9 on 1.0). 1.0 is unchanged.
- **int8 1.1 stages.** Comfy-Org's `direct3d_v3_1.1_{512,1024,1536}_int8_convrot` (1.58 GB each against 3.04) are
  used when installed (prefs `d3d_precision`, int8 by default), falling back to the bf16 set. Model set
  `d3d_native_11_int8` on the Models page.
- **The clean-up keeps the refined relief.** A Direct3D-V3 build was cleaned up at 512 before the game mesh, and the
  normal and AO maps were baked from that 512 remesh, so most of what a 1024 or 1536 refine added never reached the
  bakes. `clean_resolution` "auto" (new default) now cleans a Direct3D-V3 build at its own detail (1024 or 1536);
  every other build stays at 512. A 1536 clean-up is cut to a 2M-face copy for the bakes, and if it runs out of GPU
  memory the job runs once more with the clean-up at 1024 (noted on the job). 1536 can also be asked for directly.
- **Graph check:** the 1.1 int8 graph at 1536 with the 1536 clean-up is checked against ComfyUI with the others.

## 5.61.4 (2026-12-20)
After the move to the X299 board. Includes 5.61.3. Deploy: `bash deploy.sh mcp comfyui` (the ComfyUI image's
entrypoint changed).

- **ComfyUI was on a 2080 Ti.** On the X299 board the cards enumerate in a new order (0 and 1 are the 2080 Tis, 2 the
  4060 Ti), so `CUDA_VISIBLE_DEVICES: '0'` put ComfyUI and the Hunyuan3D-Part worker beside Strata, with 532 MB of
  that card free. Pin every GPU service to the 4060 Ti: index `'2'` on this board, or its UUID, which survives a slot
  change. The example compose file says so.
- **The EXPECT_GPU start-up guard checked the wrong card.** It asked nvidia-smi for its first card, but nvidia-smi
  ignores CUDA_VISIBLE_DEVICES, so on this board the guard would refuse to start ComfyUI even when it was correctly
  pinned. It now checks the CUDA_VISIBLE_DEVICES card (index or UUID) and lists every card with its UUID when it
  refuses.
- **New: EXPECT_GPU on media-mcp.** When set (e.g. `'4060'`), a job refuses to send anything to ComfyUI while
  ComfyUI reports another card ("ComfyUI is on the wrong graphics card ..."), and the console health says the same.

## 5.61.3 (2026-12-19)
Fixes from the live test of 5.61.2. Deploy media-mcp: `bash deploy.sh mcp`.

- **Graph check: the two DFR graphs failed validation on ComfyUI 0.49** ("SaveVideo (node 2): 'format.codec' is
  missing for format 'auto'"). The DFR graph converted from the Comfy template only had the old `codec` key; it now
  carries `format.codec` like the other video graphs, and a test checks every workflow's SaveVideo node.
- **repaint_music: the rest of the song now keeps its exact level.** The cap on the new stretch compared sample
  peaks, but the finisher limits to -1 dB true peak, and a render with clipped (flattened) tops overshoots between
  samples, so the whole song was still turned down 0.4 dB (live). The cap now uses 4x-oversampled true peaks; on the
  live render the spliced song comes out at the original's -1.0 dBTP and passes the finisher untouched.
- **Touch-up note:** when the judge changes its pick with the sides swapped (or calls it even) the note now says it
  could not tell the touch-up was better, instead of "the judge preferred the picture as it was"; the quality report
  records the verdict as after / before / undecided.
- **Video repair:** the same honest note when the judge splits on a repair, and a repair attempt that is not kept is
  now saved as the last alternate (`_repair_try`) so it can be looked at; it cost a full Retake render (about 6
  minutes at 720p/48 fps, live). First live repair: a pedestrian vanishing at 2.5-3.5 s in the city bench clip; the
  judge split on the result, so the original was kept.

## 5.61.2 (2026-12-19)
Includes 5.61.1 (which was not deployed). Fixes from the second live test of 5.61.0, plus a model-free video check.
Deploy: `bash deploy.sh mcp singer` (the singer image changed).

- **SongEval never ran (singer).** MuQ's text module reads `tokenizer.vocab_size` when it is imported, and the x_clip
  stand-in was `None`, so every song take failed with "'NoneType' object has no attribute 'vocab_size'" and was ranked
  on production quality alone. The stand-in now carries x_clip's vocab size and refuses text use plainly; the import
  was checked against muq 0.1.0.
- **The sung-word check never ran.** The takes were copied to the singer service without their lyrics, so the word
  clarity score was silently skipped. Lyrics that are only section tags (such as `[Instrumental]`) no longer ask for
  a word check.
- **A judge that fails is named in the job note** ("not judged by SongEval (it failed; see the log)") instead of
  disappearing.
- **MiniMax Music 3, YuE2 and ACE Flash songs ignored the quality level.** Their params had no level, so a
  "standard" song ran at the server default (best, two takes). They now record the level. The one-take rule for slow
  engines never fired either (it looked for an `engine` param these jobs do not have); it now goes by workflow and
  applies to songs over 90 s (a 45 s MiniMax take renders in about 2 minutes, live).
- **Frame-jump check for best-level clips (new, no model).** Every best-level video is scanned at 64x36 grey for
  sudden frame-to-frame jumps (a flash frame, a pop, an unwanted cut) far above the clip's own median change. Jumps
  are noted on the job, and their frames are added to the sheet the repair judge looks at. Tested on real clips
  (DFR, LTX city/dog, InfiniteTalk: no false alarms; an injected flash frame and a hard cut were both found).
- **Clipping and dropout checks for music and BGM takes (new, no model).** Each raw take is checked for runs of
  full-scale samples (more than 0.05 % of samples is "clipped") and, for music and BGM, an internal silence longer
  than 2.5-3 s ("dropout"). A defective take loses 4 points in the best-of, and the note names it. Tested on today's
  takes: the clipping repaint render is flagged; the bench songs and BGM are not.
- **Pairwise judgements asked both ways round.** The face/hand touch-up, the video repair and the close call between
  the two leading candidates are now shown to the judge twice, with the sides swapped, and act only when both answers
  agree (a split keeps the picture or clip as it was, or the scores' order). The touch-up view and prompt no longer say
  which side is "before" or "after". A judge that leans to one side can no longer get a repair accepted by itself.
  How often each kind of comparison splits is logged and shown on the Compare page ("Judge consistency"): a high
  share for one kind means the judge cannot see that defect reliably.
- **Job notes:** the high-resolution copy now says so ("A 2912x2912 copy upscaled 2x with SeedVR2 7B is saved as
  _hires.png"); the automatic repair says when it found nothing to fix, or why it left a fault alone.
- **Progress label:** after the start picture is widened the job now says "rendering the video" (the widening label
  stayed up through the whole DFR render).
- **InfiniteTalk estimate:** about 1.5-2.2 minutes per second of video (measured 2 min/s); it said 1-2 minutes for a
  whole speech.
- **Compare page pictures:** pairs are served as same-origin `/files/` paths; the absolute LAN `http://` address is
  blocked as mixed content on the https console domain.

## 5.61.1 (2026-12-19)
Fixes from the live test of 5.61.0. Deploy media-mcp: `bash deploy.sh mcp`.

- **Best-level text to video (LTX-2.5 DFR) failed in pass 2.** With no start picture the in-place picture nodes are
  bypassed, so the latents of passes 2 and 3 had no noise mask, and ComfyUI's LTXVAddGeneratedKeyframes counted every
  frame as taken ("Every candidate detailing-keyframe pixel already has an image keyframe or a guide"). Those latents
  now get an all-ones noise mask (nothing frozen) built from core nodes, and the keyframe nodes place their keyframes
  as they do for image to video.
- **repaint_music keeps the song's level.** The new render can be louder or clip (the live test's render hit full
  scale 992 times inside the stretch); the finisher then turned the whole song down 1.7 dB to stay under -1 dBTP. The
  new stretch is now matched to the original's level around it and kept under the original's own peak, so the rest of
  the song stays exactly as it was. The job note gives the gain used. (The 5.61.0 notes called the crossfades
  equal-power; they are equal-gain, sin^2/cos^2, which suits two renders of the same song.)
- **Bench runs bigger than the job queue.** A full bench run is 36 jobs and the queue holds 20, so 17 were refused
  ("The queue is full"). The run now keeps the rest waiting and feeds them in as the queue has room (checked every 30
  s, leaving 3 places free for other jobs); the Compare page's run list shows how many are still waiting.

## 5.61.0 (2026-12-19)
Quality batches C and D, private-library safety gates and fixes. Includes 5.59.0 and 5.60.0. Deploy media-mcp and the
singer: `bash deploy.sh mcp singer` (the singer image gains the song judges).

- **Private library: safety gates block first.** A saved reference is checked by the vision model for a real public
  figure and for anyone who looks under 18; it is not saved when either is found, when the model is unsure, or when
  the check cannot run. Every finished private picture (the pipeline and the one-shot private_image) and every
  finished clip (three frames) gets the age check again, and "unsure" or "could not check" counts as a block; the file
  is removed and the job says why. Krea 2's community licence requires such input and output checks. Research (Haiku
  group, report "Private library model review"): no open offline minor classifier is reliable on its own, so the
  checks err toward blocking.
- **Private library: audio models no longer picked as picture models.** ACE Music Flash (ace_music_...) sorted first
  among the checkpoints and a private picture job used it ("ACE Music Flash provides a decode-only audio model"). The
  picture-checkpoint list leaves out audio, video and 3D files (ACE Music, SongBloom, YuE, LeVo, MiniMax, MMAudio,
  foley, LTX, Stable Audio, Hi3D), and a job that names no model only picks from it.
- **repaint_music (new tool): render one stretch of a song again.** ComfyUI 0.49's noise masks do not reach ACE-Step
  1.5's one-dimensional audio latent (tested live), so the whole song is rendered again from its own latent at partial
  strength and only the chosen stretch is spliced in with 0.5 s equal-power crossfades. Live (40 s instrumental):
  strength 0.55 stayed on the beat (onset correlation 0.74 at zero lag), 0.75 rewrote the rhythm (0.04); the splice is
  refused when the stretch no longer lines up (rhythm match under 0.4). The whole new render is kept as render_flac.
- **Song judges in the music best-of** (singer service, CPU): SongEval (coherence, musicality, memorability, clarity,
  naturalness; CC BY-NC-SA, private use) on MuQ-large features, and for songs with words, Parakeet reads the words back
  and scores how clearly they are sung. Score: production quality + enjoyment + 2 x (SongEval mean - 3) - 6 x (1 -
  clarity). MuQ's weights (1.3 GB, CC BY-NC) download into the singer's cache at first use.
- **InfiniteTalk renders the whole speech by default** (the default 5 s cut a 19 s line short, as LongCat's did
  before 5.56).
- **A/Bs, live, no change made:** character sheets on Qwen-Image 2.1 + Multiple-Angles LoRA v2 against the current
  Qwen Edit 2511 + angles LoRA (four views of an invented fox): 2511 got all four views right on white; 2.1 + v2 drew
  the back-right quarter view facing front, greyed the background and shrank the character, so 2511 stays.
  InfiniteTalk against LongCat on the same photo and voice: the same speed (about 1.8 min per second of video) and
  equal-looking faces; LongCat stays for presenters. Voice bandwidth: VoxCPM2 48 kHz, Ming and Drama 44.1 kHz full
  band; only Breeze is 24 kHz (nothing above 12 kHz), so AudioSR (6 GB) is not worth adding for one engine.
- **Left out, with reasons:** the Qwen-Image 2.1 Fun ControlNet for pose-locked sheets (ComfyUI core support is still
  an open pull request; the only other route is a two-day-old third-party node pack); BLIP-3D (no release found);
  ControlFoley (no ComfyUI nodes, its own environment; HunyuanVideo-Foley is already here); an LTX pixel-upscaler A/B
  in upscale_video (DFR already uses it inside its passes); LongCat W4A8 (about 7 % faster than W6A8 with three times
  the error).
- Tests: check_561 (16), check_562 (23).

## 5.60.0 (2026-12-19)
Quality batch B: the bench and the blind compare page. Includes 5.59.0. Deploy media-mcp: `bash deploy.sh`.

- **Console > Compare.** Two results for the same request side by side, unlabelled and in random order (audio played
  at the quieter one's loudness, videos with "Play both"); pick Left, About the same or Right (keys 1, 2, 3). Two kinds
  of pairs: the standard job against the best job of a case (does best win?) and the best job's winner against its
  runner-up (does the judge pick what you would?). After a pick the page says what you chose.
- **Bench runs.** A fixed test set of invented subjects with fixed seeds (6 pictures including lettering and hands,
  3 voices, 4 sounds, 2 songs, 1 background piece; the 2 videos only when asked), each made at standard and at best
  into the personal library. The page lists runs and their progress, and a table of what the picks say per tool
  (how often best wins, how often you agree with the judge).
- **Judge weights from your picks.** After 12 judge picks on pictures or on videos, the judge's weights for match,
  cleanness and look are fitted to them (logistic regression on the score differences, pulled toward the current
  weights); the vision judge uses them from then on.
- `generate_speech`, `generate_dialogue`, `generate_sfx`, `generate_music` and `generate_bgm` take `quality_level`.
- The copies kept before a repair or a touch-up (5.59) now come after the runner-up, so alt1 stays the judge's second.
- Tests: check_560 (39 checks).

## 5.59.0 (2026-12-19)
Quality batch A. Deploy media-mcp: `bash deploy.sh` (no ComfyUI step).

- **Start-picture widening fixed.** A picture of another shape than the video is widened by FLUX 3 Klein; its prompt
  carried the video prompt ("the woman in the teal blazer ..."), and Klein painted a second teal sleeve into the new
  strip (seen twice live). The prompt now asks for background only, and the vision judge checks the new strips (the
  original framed in red) for people, body parts, copies of the subject, text and seams; a flawed widening is painted
  again with a new seed, up to 3 times (`EXTEND_TRIES`), then the picture is only cropped. The job note says which.
- **Automatic repair of a faulty stretch (best level, LTX-2.5 clips up to 20 s).** The kept clip is checked with 12
  time-stamped frames; when the judge names an obvious fault (severity 6+: a face or hand melting, an object
  morphing, a glitch), that stretch, padded 0.3 s, is rendered again with JoyLTX Retake (picture only, the sound
  stays; never inside the first 0.5 s of an image-to-video clip), and the repaired clip is kept only if the judge
  prefers its frames side by side. The clip before the repair stays as an alternate. `VIDEO_REPAIR=off` turns it off.
- **DFR for text to video.** The template's text-to-video switch bypasses its three picture-conditioning nodes; the
  blank picture only sets the frame size.
- **Colour matching of shots.** Each film and music-video shot is pulled toward its own keyframe (per-channel gain and
  offset from a few frames, 60 % strength, clamped, skipped when the drift is small), which removes LTX's colour drift
  without flattening a deliberate change of scene.
- **Face and hand touch-up of best-level pictures.** Faces from OpenCV's YuNet detector (MIT, bundled in vendor/),
  hands from boxes the vision judge gives; each is repainted by FLUX 3 Klein at 1024 px (denoise 0.32 faces, 0.42
  hands) and feathered back; the result is kept only if the judge prefers the close-ups, and the picture before stays
  as an alternate. Not for cut-outs or Ideogram lettering. `IMAGE_DETAIL=off` turns it off.
- **SeedVR2 x2 copy** (`hires`) for best-level pictures asked at 1.5 MP or more (up to 4096 px).
- Correction to 5.58.0: DFR does not crop a picture of another shape in practice; generate_video widens it first.
- Tests: check_559 (35 checks).

## 5.58.0 (2026-12-18)
Best-level image to video on LTX-2.5 DFR. Deploy media-mcp: `bash deploy.sh` (no ComfyUI step; the DFR files are
already on the server).

- **LTX-2.5 DFR image to video at the best level.** Comfy-Org's `video_ltx2_5_dfr_i2v` template, flattened to an API
  graph (`mcp/workflows/ltx25_dfr_i2v.json`, its switched-off prompt-enhancer branch removed): a half-size first pass
  (8 steps), a x2 spatial pass guided by Lightricks' pixel spatial upscaler IC-LoRA with the first pass as its
  detailing reference (3 steps), and a x2 temporal pass (4 steps), so a 24 fps request comes out at 48 fps.
  `generate_video` with a picture, one clip of up to 10 s on stock LTX-2.5, at the best level, uses it when the
  IC-LoRA and both latent upscalers are installed; otherwise best keeps its two judged takes. One take (the graph is
  the quality step), its own seed per pass, run limit 15 min + 5 min per second of video.
- Live A/B (same invented presenter photo, prompt and seed, 5 s at 1280x704): DFR 12.8 min, one take; the current
  best (two LTX-2.5 takes, judged) 7.6 min. The DFR clip did every beat of the prompt and kept the face, hair and the
  waving hand sharp to the end; the chosen standard take drifted at the end (the face went soft and lost its likeness,
  the hand smeared, a stray teal shape at the frame edge). DFR centre-crops the picture to the frame; the one-pass graph
  scales the whole picture and lets the model fill the rest.
- **`generate_video` takes `quality_level`** (best / standard / fast); before, it always followed the console.
- The Models page has an "LTX-2.5 DFR image to video" set (the IC-LoRA is gated: accept its licence on Hugging Face).
- Seen once during the first DFR test: ComfyUI restarted about 4 minutes in; the rerun finished, with free host RAM
  down to about 13 GB at its lowest. Watch for it.
- Tests: check_558 (22 checks).

## 5.57.2 (2026-12-18)
Fixes from the live LongCat presenter test. Deploy media-mcp: `bash deploy.sh` (no ComfyUI step).

- **5.57.1 checked live.** With the clean-frame cache off, a 720p presenter (18.9 s of speech, invented presenter,
  voice sw_her) rendered all 6 LongCat segments: 32 min of LongCat (W6A8, about 38-40 s a step, 3.6 GB of the model
  kept in RAM) plus 4 min of 2x upscale, 37.5 min in all. The face, hair and blazer hold across the segment joins,
  the mouth follows the words and the hands move naturally. Victor: "acceptable".
- **Deleting a pipeline job takes its steps' files to the trash too.** Before, only the steps' records went, so the
  deleted presenter left its raw LongCat take in the library (and the earlier cleanup found 638 such loose files in
  the game library). Steps of steps are followed; Restore brings them all back.
- **Honest time estimates for LongCat.** generate_video(engine="longcat") counts its 93-frame segments and says
  5-6 minutes each (18.9 s: 6 segments, 30-36 min); the presenter estimates its speech from the script (about 2.6
  words a second) and adds the 720p upscale. Was "3-5 minutes per 10 s of speech". The job label names the build
  used (W6A8), not int8.
- **A 720p presenter is 1280x720.** The LongCat take is 832x480 and the 2x upscale made 1664x960; the presenter now
  fits it to the asked frame (cover, centred, Lanczos; 720x1280 for vertical). With captions, the uncaptioned file is
  the fitted one too.
- Tests: check_5572 (15 checks).

## 5.57.1 (2026-12-18)
Fixes from the live LongCat tests. Deploy media-mcp: `bash deploy.sh`, then re-run the ComfyUI add-ons install (the
"Run it" line in comfyui/addons/README.md) so the LongCat change below is applied.

- **LongCat uses the W6A8 build.** The int8 file (14.9 GiB) loads whole on this ComfyUI (it runs without dynamic VRAM)
  and ran out of memory on the 16 GB card. `generate_video(engine="longcat")` and presenter videos now pick the first
  installed of W6A8 (12.3 GiB, 2.1 % layer error), W4A8 (8.8 GiB, 6.4 %), int8; `LONGCAT_VARIANT=w6a8|w4a8|int8`
  forces one. The Models page's LongCat set downloads W6A8. The job records which file it used.
- **Talking videos longer than 3.7 s no longer run out of memory.** Live: the first 93-frame segment rendered on both
  W6A8 and W4A8 (about 36 s a step, 8 steps), and the second ran out of memory on its first step either way. The pack
  keeps the previous segment's clean frames as a per-block attention cache (about 5 GB at 832x480) that ComfyUI does
  not plan room for when the whole model is on the card. The add-ons installer now switches that cache off
  (`LONGCAT_KV_CACHE=1` keeps it); each continued step recomputes the 13 clean frames, about 10 % slower by the pack's
  own numbers. Expect roughly 5-6 minutes per 3.7 s of speech at 480p.
- **Old test data cleaned up into the trash** (Victor's request): the whole personal library (565 jobs and 536 loose
  files from pipeline steps) and 198 game-library test jobs (the 119 old TRELLIS.2 3D runs, the quality-pass, sweep,
  A/B and smoke-test jobs). Registered voices and characters were not touched; they live in the state folder.
- Tests: check_556 (28 checks: variant choice and the forced variant).

## 5.57.0 (2026-12-18)
Deploy media-mcp: `bash deploy.sh`.

- **A trash for library files and jobs** (new libtrash.py; Victor wanted the old test data cleaned up recoverably).
  Deleting a job, several jobs or files in the console now moves them into `<OUTPUT_ROOT>/.trash/<group>/` (a rename
  on the same dataset, instant), keeping their place under the libraries, and keeps the job records (and their
  pipeline steps) with them. Files > Trash lists each delete with its size and the day it goes for good: Restore puts
  the files and job records back (a file whose name was taken again comes back as `<name>_restored`), Delete for good
  and Empty trash free the space. Groups older than `LIB_TRASH_KEEP_DAYS` (7; 0 keeps them until emptied) are purged
  by the 6-hourly work sweep. The delete prompts say the files go to the trash instead of "can't be undone".
  API: `GET /api/library/trash`, `POST /api/library/trash/restore {ids}`, `POST /api/library/trash/empty {ids?}`.
- **5.56.0 checked live.** `retake_video` on the fox take that walked out of frame (2.6-5.0 s, picture only): 3 min
  52 s; the first 2.5 s are unchanged frame for frame, and in the redone stretch the fox stays centred and steps
  toward the camera instead of leaving, though he stops waving (the prompt asked him to keep waving).
- Tests: check_557 (21 checks, through the console API: a job with an alternate, a shots folder, a sidecar and a
  pipeline step to the trash and back; files; a restore beside a newer file; delete for good; empty; the purge).

## 5.56.0 (2026-12-18)
Quality system, batch 3 (video, second part). Deploy media-mcp: `bash deploy.sh` (the ComfyUI add-ons from 5.55.0
must be installed: LongCat and Joy-LTX).

- **5.55.0 add-ons installed live.** ComfyUI loaded 4 LongCat nodes (LongCatAvatarModelLoader, LongCatAvatarAudioEncode,
  LongCatAvatarVideo, LongCatAvatarVideoBase) and 14 Joy-LTX nodes including JoyLTX_Retake; the CUDA-extension check
  passed (torch 2.14.1+cu130). All LongCat and LTX downloads finished.
- **Talking videos on LongCat-Video-Avatar 1.6** (new engines29.py): `generate_video(engine="longcat")` turns one photo
  and a speech track into a talking video as long as the speech (up to 10 minutes), holding the face and lip-sync
  across 93-frame segments. int8 DiT (the lowest-error quantised build), the pack's distilled 8-step settings (DMD
  then OPSD LoRA), Whisper large-v3 audio features, Wan 2.1's UMT5 and VAE; 480p, 480p_vertical or square. Graph from
  the pack's own example workflow; model paths are looked up as ComfyUI lists them.
- **Presenter videos use LongCat at the best level.** `create_presenter_video(video_engine="auto")` makes one
  continuous LongCat take (and upscales it 2x for 720p) when the quality level is best and LongCat is installed;
  otherwise, or with video_engine="shots", it cuts the narration at pauses into LTX-2.3 lip-sync shots as before.
- **`retake_video`**: redo one stretch of a finished clip and keep the rest exactly (LTX-2.5 distilled + JoyLTX Retake,
  all local): picture and sound, picture only (keeps the performance and voice) or sound only. The clip is prepared
  so LTX can encode it whole (sides in multiples of 32, 8k+1 frames, at most 20 s, a silent track if it has none).
- The requirements catalog knows both (Models page / tool forms list LongCat's and Retake's files and node packs).
- Not yet: Retake as an automatic repair inside best-of video (it needs the judge to name the bad stretch), and the
  LTX-2.5 DFR chain (temporal x2 + pixel upscaler) for best-level image-to-video; both after these are tested live.
- Tests: check_556 (25 checks).

## 5.55.0 (2026-12-18)
Deploy media-mcp (`bash deploy.sh`), then run the ComfyUI add-ons installer once (comfyui/addons/README.md, "Run it")
and let it restart ComfyUI.

- **5.54.0 checked live.** The fox picture to a 5 s wave, best of 2 in 8 min 14 s (about 5 min for one take, with the
  picture extended to 16:9). The judge kept the take that waves, smiles and stays in frame (noting an unasked zoom);
  the other walked out of frame. Its reason was half wrong: it said the other take waved with the wrong hand, when that
  take used the fox's right hand and the kept one his left.
- **The judges are told whose left and right** (picture, video and both side-by-side looks): left and right are the
  subject's own, so a figure facing the camera has its right hand on the viewer's left.
- **ComfyUI add-ons: LongCat and Joy-LTX packs** (Victor approved both), each pinned to a reviewed commit and needing
  no extra Python packages:
  - ComfyUI-LongCat-Avatar (PedroMarinhoDev, GPL-3.0) at 31fbd22: LongCat-Video-Avatar 1.6, a talking video from one
    photo and a voice track that holds the face past 10 minutes; for the presenter and long talking-video tools.
  - ComfyUI-JoyLTX25 (MIT) at 7aba929, for its JoyLTX_Retake node: regenerate one time window of a finished LTX-2.5
    clip with everything outside it frozen, on the stock LTX-2.5 model (ComfyUI's own Retake nodes call Lightricks'
    paid service, which this stack does not use). Its import-time patch only moves an upsampler's blur kernel to the
    input's device.
  Both install before the CUDA-extension check, so a torch mismatch no longer holds them back. Skip either with
  LONGCAT=0 or JOYLTX=0.
- **Model files downloaded** (Models page): the LTX-2.5 latent temporal upscaler x2 (262 MB), the LTX-2.5 pixel
  spatial upscaler IC-LoRA and the Gemma 4 E2B encoder for the official LTX-2.5 DFR image-to-video chain, and
  LongCat 1.6 (int8 DiT 14.9 GiB, DMD and OPSD LoRAs, Whisper large-v3 encoder; it shares Wan 2.1's UMT5 and VAE).
  The engines that use them (LongCat presenter videos, Retake repair of a bad stretch, the DFR chain for best-level
  image-to-video) follow once the packs are installed, because their graphs are built from the live ComfyUI.
- Tests: check_554 22 checks.

## 5.54.0 (2026-12-18)
Quality system, batch 3 (video, first part). Deploy media-mcp: `bash deploy.sh`.

- **5.53.0 checked live.** Door slam SFX, best of 4 in 1 min 25 s: the take that matched "door slamming" worst (CLAP
  0.10 against 0.24) ranked last. A 40 s ACE folk song, best of 2 in 1 min 38 s (production quality 8.4/10). A sw_her
  line, best of 3 in 1 min 17 s: the take with a misheard word (11 % word errors) ranked last; voice match 0.978 kept.
- **Short video clips, best of 2.** A `generate_video` clip of up to 10 s at the best level gets a second take (new
  seed). The vision judge sees each take as one strip of six frames in time order, with a video rubric (match to the
  brief including motion and camera, faces or outfits changing between frames, hands, objects appearing or vanishing,
  natural motion), plus the start picture for image-to-video clips; a close call compares the two rows in more
  detail. A take that barely moves (frozen) only wins if both do. The runner-up is kept as `alt1_mp4`. Longer clips
  and a pipeline's own clips (films, music videos) stay at one take.
- **Seed-VC tested, not shipped.** The 44.1 kHz Seed-VC singing converter (zero-shot) was run against SoulX-SVC as
  the parody's second stage: the melody stayed exact (333 -> 335 Hz; +12 -> 666 Hz), but its voice match to the sw_her
  clip was 0.77 against SoulX-SVC's 0.86 at the same production quality, and its top octave was still dull (12-16 kHz
  -40 dB, the singer -21). SoulX-SVC stays.
- Tests: check_554 (16 checks: frames, strips, motion, best of 2 with a frozen take the judge liked, a close call
  settled on the rows, alternates, long clips and pipeline clips at one take).

## 5.53.0 (2026-12-18)
Quality system, batch 2 (audio). Deploy media-mcp and the singer service: `bash deploy.sh mcp singer` (the singer
image gains the audio judges; their models, about 1.6 GB, download the first time they are used).

- **5.52.1 checked live.** The Rusty Kettle sign: 4 renders in 2 min 13 s (7 before), all four judged, scores spread
  from 11.4 to 8.8, the side-by-side look caught a physically impossible bracket, no false text note.
- **Audio judges** (singer/audio_judge.py, a new "score" job in the singer service, CPU only so it never takes the
  4060 Ti from ComfyUI or a singing job): voice match to the voice clip (WavLM x-vector cosine), production quality
  and enjoyment (Meta Audiobox Aesthetics, CC-BY-4.0) and text match for sounds (LAION CLAP, Apache-2.0). Checked on
  this week's files: the two-stage parody vocal matches the sw_her clip at 0.86 and the original male singer at 0.49;
  added noise drops production quality from 6.2 to 4.0; a beep matches "a short electronic beep" at 0.32 and "a dog
  barking" at 0.05. All three models judged six clips in 42 s on two CPU cores, loading included.
- **Speech and dialogue, best of 3 per line.** Every line is spoken three times (new seeds, warm model). A take the
  words check hears wrong (over 35 % of the words) only wins if every take does; then the closest match to the voice
  clip (cloned voices) and the best production quality decide. Each line keeps its own best take, the others are
  deleted, and the job's `quality` record lists every take's scores.
- **SFX best of 4, BGM and music best of 2.** Sounds are ranked by text match and production quality, music by
  production quality and enjoyment. The winner is finished as usual (trim, loop, loudness, OGG/MP3); the others are
  kept as `alt1_flac`... as rendered. MiniMax Music 3 and YuE2 songs stay at one take for now (15-20 minutes each).
- If the judges cannot be asked, speech falls back to the words check and music/sounds keep the first take; the note
  says so. A pipeline's own speech and sounds (films, dubs, podcasts) stay at one take.
- Tests: check_553 (32 checks: scoring rules, the judge module with a failing judge, the score round trip to a
  stand-in singer service, speech per line with a misheard take, no judges, a child job, SFX with alternates, slow
  song engines).

## 5.52.1 (2026-12-18)
Fixes from the live test of 5.52.0. Deploy media-mcp: `bash deploy.sh`.

- **Live results (5.52.0).** Best of 4 on a character prompt took 2 min 11 s with judging, against about 40 s for one
  take; the side-by-side look settled a close call. Best of 3 on an edit kept the green-jacket take the judge found
  most convincing, and all three stayed true to the original.
- **Quoted text: fewer renders, fairer filter.** The sign "The Rusty Kettle" was first retried for its text (3 takes)
  and then given 3 more candidates: 6 renders where 4 do. At best, the separate text retries are skipped and the
  candidates are read back instead. OCR misreads carved and stylised lettering (all four signs were spelled right; OCR
  gave three of them 71-79 %), and the old filter threw those out, leaving the judge one picture. Now OCR only leaves
  out clearly garbled takes (below 50 % when another reads 80 % or more), and the judge is told the exact words to
  check. The text note no longer says the text failed when a later take reads it right.
- **A stricter judge.** It scored every candidate 10/10 for match with no flaws, so the side-by-side look was doing
  all the work. The judge is now told to use the whole scale (a typical good AI picture is 6-8) and to rank every
  candidate; its ranking is worth up to 1.5 points.
- **Character sheets keep each view's other take** (`front_alt_png`, ...), so a view can be swapped by hand and the
  judge's choice checked. Live: four views on Qwen, two takes each, 12 min 51 s (about 7 min for one take per view);
  outfit, goggles, satchel and tail stayed consistent across all four.
- Tests: check_552 50 checks.

## 5.52.0 (2026-12-18)
Quality system, batch 1 of 4 (design: claude/media-gen-quality-design-2026-12-18.md in the project). Deploy media-mcp:
`bash deploy.sh`.

- **Quality levels.** Every new job runs at best (default), standard or fast. The Dashboard has a Fast / Standard /
  Best switch (stored as the `quality` setting, `/api/prefs`); `generate_image`, `edit_image` and
  `create_character_sheet` take `quality_level`, which wins over the setting. The job records the level it ran at.
- **Best of N with a judge** (new quality.py). At best, `generate_image` renders 4 candidates and `edit_image` 3 (new
  seeds, same warm model). The prompt LLM's vision model (Strata, on its own GPUs) judges all of them on one lettered
  contact sheet: match to the brief, flaws and how bad they are, and look; edits are judged with the pictures being
  edited in front. When the top two are within a point, a side-by-side look at both in more detail decides. Quoted
  text must still read back (candidates well below the best reading drop out first). The winner is the main file;
  the others are kept as `alt1`-`alt3`, best first, and the job's `quality` record lists every candidate's seed,
  scores and flaws. If the judge cannot be asked, sharpness picks and the note says so.
- **Character sheets**: at best, two takes per view; the judge keeps the one truest to the original picture and the
  finished front view. The sheet's note says which take each view kept.
- A pipeline's own pictures (3D drawings, assembly parts, clay passes) stay at one take unless the pipeline asks for
  best: they run their own checks, and each pipeline gets its own judge in a later batch.
- Tests: check_552 (42 checks: levels, the judge with clear, close, broken and partial answers, references, best of 4
  end to end with alternates, standard and child jobs at one take, edits, the sheet's two takes per view, real tool calls storing the level).

## 5.51.9 (2026-12-17)
Deploy media-mcp: `bash deploy.sh`.

- **5.51.8 checked live.** The same two-stage parody (spoken clip, seed 1234) now sings at a median 225 Hz, on the
  original singer's 222 Hz over the same section (it was 152 Hz on 5.51.7); stage 2 kept the key (shift 0). Both new
  lines were heard (clarity 1.0 and 0.91).
- **Parody vocal gets its top end back.** The two-stage vocal was about 20 dB short of the original singer above
  11.5 kHz (the conversion model's output stops near 8-11 kHz), so it sounded dull. The mix now steps the exciter up
  (up to four settings) until the top octave is within about 10 dB of the original singer's, then a broad tone match
  (seven bands, at most 4 dB each below 8 kHz and 6 dB above) moves the vocal toward the original's tone; this also
  tames the 2-8 kHz edge the exciter adds. On the live take the top octave went from about -41 dB to -25 dB
  (original -22 dB). A sung clip that is already bright keeps the gentle setting. The job's mix record shows the
  exciter setting and the tone curve (exciter, tone_eq_db).

## 5.51.8 (2026-12-17)
Deploy media-mcp and the singer service: `bash deploy.sh mcp singer`.

- **Two-stage parody picks the right octave.** Live test of 5.51.7 (same song, lines and seed, loudness-matched):
  two-stage from the spoken clip held notes far better than singing straight from it (0.29 s against 0.17 s on
  average, both new lines heard clearly), but it sang low (about 151 Hz): the conversion's automatic key aims at the
  clip's SPEAKING pitch, and the original singer was a man. Stage 2 now moves a whole octave when the clip's voice
  (speaking pitch counted 25 % higher, since people sing above it) is more than about 5 semitones above or below the
  original singer, which keeps the song's key; otherwise it keeps the original key. A pitch_shift you give is used
  as given. The job records the shift (conversion_shift).

## 5.51.7 (2026-12-17)
Deploy media-mcp and the singer service: `bash deploy.sh mcp singer`. Includes 5.51.6.

From the parody-singing research (claude/media-gen-parody-singing-research-2026-12-17.md in the project):

- **Two-stage parody for spoken voice clips** (`method`, new on generate_parody_song and create_parody_music_video;
  default "auto"). A singing model prompted with speech sings like someone talking. With a spoken clip, the parody
  is now sung first in the ORIGINAL singer's voice (the song's own sung lines as the prompt, in its own key), then
  SoulX-Singer's voice conversion turns each line into the clip's voice. In the newest study this beat direct
  speech-prompted singing on naturalness and word errors at the same voice match. "direct" sings straight in the
  clip's voice (best with a clip of the voice singing); "two_stage" always uses the two stages.
- **Parody mix v2:**
  - the new vocal gets back a top octave: an exciter fills 12-16 kHz above the 24 kHz singing model's ceiling
    (+10 dB there on the sweep's parody), de-essed after it;
  - level is matched K-weighted (the LUFS curve) while singing, plus 1.5 dB for new words (`vocal_volume_db` adds
    to it);
  - the music's 0.8-5 kHz band turns down about 3 dB (at most 5) only while the voice sings, so the new words are
    heard without the vocal being pushed louder (nothing changes in the intro or gaps);
  - a convolution plate reverb (a send 15 dB under the dry vocal, 300 Hz-8 kHz) replaces aecho's comb-like repeats;
  - the vocal-only file is now the finished dry vocal (what the music video lip-syncs to).
  The job's `mix` field records the gain, presence, ducking and reverb used.

## 5.51.6 (2026-12-17)
Deploy media-mcp: `bash deploy.sh`.

- **Fix for 5.51.5's parody level.** It matched the new vocal to the de-reverbed copy of the original vocal (the one
  the singing model reads), which is much louder than the vocal as it sat in the song, so parody vocals came out
  about 6 dB over the original singer (+3 to +4.5 dB over the music, where the original sat 2.5-3 dB under). The
  match now uses the split vocal at its in-song level (vocal_with_reverb); the presence comparison uses it too.

## 5.51.5 (2026-12-17)
Deploy media-mcp: `bash deploy.sh`.

- **Parody vocals sit at the original singer's level and sound clearer.** The new vocal was matched to the original
  by whole-clip averages taken before its compressor and reverb, so it came out about 3 dB quieter against the music
  than the original singer, and the 24 kHz singing model lost presence (2-5 kHz). The finished vocal is now matched
  by its level while singing, and up to 6 dB of presence comes back when the original had more (measured on the
  sweep's parody: +3.3 dB, +2 dB presence).
- **A parody sung from a spoken voice clip warns on the job.** The singing model copies the voice from its clip, and a
  spoken clip makes the result sound spoken. On the same song and seed, a sung clip gave held notes (0.43 s on
  average against 0.18 s) in a singing range (258 Hz against 167 Hz, which read as an older voice). The advice was
  only in media_check_job's text; now it is the job's warning (and the parody video's): register 10-30 s of the
  voice singing (a song's vocal stem works).

## 5.51.4 (2026-12-17)
Deploy media-mcp: `bash deploy.sh`.

- **Music-video shots of the singer listening now render on LTX-2.3**, the model the lip-sync shots use. In an A/B on
  the same keyframe (5 s, 480p, same seed), LTX-2.3 kept her face and stayed calm; LTX-2.5 moved about three times
  as much and her face drifted from the keyframe. Scene b-roll stays on LTX-2.5: there it followed the camera move
  the prompt asked for (LTX-2.3 barely moved) and finished faster (about 4 minutes a clip against 5).
- **The health line says when the prompt LLM refuses its key.** After the app's YAML was saved with a placeholder
  key, every prompt rewrite and dub translation failed with HTTP 401 ("using the prompt as written", "did not
  translate lines 1-2") while the health line still listed the model as set up. It now reads "wrong or missing API
  key (HTTP 401): check PROMPT_LLM_KEY".
- separate_stems's no-lead-vocal warning also fires for a split with almost no voice (the parody mix's split had a
  1 s blip and passed). Splitting that parody's vocal on its own worked; in the mix the vocal sat 12 dB under the
  music (its level was matched to the bad analysis), so the lead-vocal model treated it as backing. Parodies from a
  good analysis sit about 6 dB under, like the original songs.
- Checked live on 5.51.3: dubbing a captioned presenter video used its clean copy; the dub has only the Spanish
  captions burned in (no English left in the picture).
- A music video given the song's own vocal track says so in its notes (it said "split from the song").

## 5.51.3 (2026-12-17)
Deploy media-mcp: `bash deploy.sh`. Then add `--cache-ram 14` to ComfyUI's COMFY_ARGS in the TrueNAS app.

- **Steps no longer reload every model from disk when RAM is tight.** ComfyUI 0.49 keeps models cached until only
  10 GB of RAM is free (its default --cache-ram headroom), so on this box free RAM sat near 9-10 GB. Media_Gen's
  guard released ComfyUI's models whenever less than 10 GB was free, so before nearly every step it emptied the
  cache and the next step reloaded its models from disk. The guard is now an emergency stop at 5 GB
  (COMFY_MIN_FREE_RAM_GB), and ComfyUI's own headroom is set with --cache-ram (14 GB in the example compose).
- The health line no longer calls 9-10 GB free "low": that is ComfyUI's cache working as designed.

## 5.51.2 (2026-12-17)
Fixes from the live parody check on 5.51.1. Deploy media-mcp only: `bash deploy.sh`.

- **Parodies refuse an analysis that heard few of the real words.** The sweep's analysis heard 8 % of the song's
  words, so its sung lines were guesses ("Morning like treating down me lying left"). The parody's new line didn't
  fit the 0.2 s "line" it was given, and every other line re-sang those guesses: incoherent words. Under 30 %
  heard, generate_parody_song (and the parody video) now stops with the reason and what to do instead.
- Checked live on 5.51.1: the parody music video now lip-syncs to its own new vocal (scene shots over the intro,
  the singer listening, then lip-synced singing; lip check 3 of 4 sung frames open). With a clear analysis (YuE2
  song, 88 % of words heard) both new lines were sung clearly ("Little cat sleeps in the afternoon light",
  "dreaming of fishes left and right"; word check 2 of 2 clear).
- **A parody that sang none of its new lines says so.** It finished "done" with no warning; now its warning names
  why (e.g. too many words for the line), and the parody video carries the song's warning.

## 5.51.1 (2026-12-17)
Fixes found by the live checks after deploying 5.51.0. Deploy media-mcp only: `bash deploy.sh`.

- **Parody music videos lip-sync to the new vocal.** Splitting the finished parody mix again found no voice (the
  vocal stem came back at -93 dB), so every shot was driven by silence and, with 5.51.0, every shot became b-roll or
  the singer listening. The parody now hands the music video its own new vocal (`vocals`, new on
  create_music_video). A vocal track with almost no voice is no longer used to drive anything: the full mix drives
  the lip-sync and the notes say so. The same guard is on singing videos.
- separate_stems warns when it finds no lead vocal in a loud song, instead of handing back a silent vocals file as
  the singing (it happened on both parody mixes in the sweep).
- Checked live on 5.51.0: the duet works (singer A about 330 Hz, singer B about 190 Hz); the lip check runs with the
  real vision model (singing video: mouth open in 3 of 4 sung frames, 0 of 4 silent ones; the parody video's
  listening shot: 0 of 4 open).
- The music video's notes count lip-synced shots correctly (shots of the singer listening counted as lip-synced).

## 5.51.0 (2026-12-16)
The closing release of the 12-16 deep dive. Deploy media-mcp and the add-ons: `bash deploy.sh mcp addons` (the add-on
step restarts ComfyUI). New downloads, from the console or the deploy check: Direct3D-V3 1.1 (3 x 3.0 GB), Stable
Audio 3 Medium Base (9.2 GB) and SAM 3.1 (1.75 GB).
- **The VRAM leak behind the slow pictures.** The Hunyuan3D-Part pack (P3-SAM and X-Part for create_3d_assembly) runs
  in its own worker process and kept its models on the card after every assembly: 7.1 GB, which ComfyUI's own free
  can't reach. Every later job ran on half the card. Klein and Ideogram pictures with prompt enhancement took 14–20
  minutes instead of 1–3, because their language models streamed over the x4 link word by word.
  - After each cut, the assembly runs the pack's Clear All Model Caches node, even when the cut fails.
  - install.sh patches that node so it also unloads the models inside the worker. As written, it only dropped its
    own list.
  - When part of the card is held outside ComfyUI, a job first asks that worker to let go, at most every 10 minutes.
    The job also gets a note ("Another process holds X GB of the graphics card"), and /api/health shows the same
    under graphics_card.
- **Deprecated ComfyUI nodes are gone.** Generate Text is now TextGenerateV2 in the Klein, Klein edit, Krea, Krea
  style and Stable Audio 3 graphs, as in the 0.49 templates; the edit's picture input becomes images.image1. The
  assembly's name finder batches its views with Batch Images instead of the deprecated ImageBatch. The live 0.49
  node list was checked against every graph: none uses a deprecated node.
- The Klein prompt writer stops at 1,024 tokens (KLEIN_UPSAMPLE_TOKENS). The template allows 3,584 with greedy
  decoding; an enhanced prompt is a few hundred tokens.
- **generate_texture draws seamless natively.** It uses ComfyUI 0.49's Seamless Tiling nodes on Klein and its VAE.
  When the wrap already matches, the offset cut and the seam repaint are skipped; otherwise the old route runs.
- **Assembly name finder (the Corvette's T-tops, hatch and headlights).**
  - Only side words are taken out of a part's name, so "rear hatch" stays "rear hatch". "Hatch" alone marked the
    roof.
  - A part the name misses gets a second try from its look ("the front pop-up headlight pod").
  - Votes are counted per part. A view counts only when its mask covers at most 60% of the object and touches the
    part's box.
  - Mirror pairs reach the middle.
  - A found piece may run past a misplaced box, as long as it starts inside it.
  - Replayed on the v9 Corvette with live WeVisOne masks:
    - T-tops: 0.13 → 0.56 m² each, the whole black roof.
    - Rear hatch: 0.05 → 0.47 m², the rear slope.
    - Headlights: found (they were missing).
- **Final audit (nine parallel checks of every pipeline against the official templates, model cards and code):**
  - **Stable Audio 3 (generate_bgm / generate_sfx):** the prompt expander was fed the placeholder "x". The captured
    graph had lost the template's StringReplace chain, so with expand_prompt on (the default under 12 words) the
    sound followed the expander's guess at "x". It now gets the category's official system prompt, the user's
    words and the target length (workflows/stable_audio_3_prompts.json, from the template).
  - **Qwen-Image:** enhance_prompt did nothing (its graphs have no prompt writer). The server's prompt LLM now
    rewrites the prompt or edit instruction the way Qwen-Image's own enhancer does, and quoted lettering must come
    back word for word, else the prompt is used as written. Edit references are sized to the job's megapixels; a
    12 MP photo went in, and came out, whole.
  - **Klein:** the prompt writer is told the canvas ("TARGET CANVAS: 16:9", a line its official system prompt
    reads and nothing sent). Only the writer sees it.
  - **Ideogram:** the lettering guard sees single-quoted text too. "a poster that says 'Night Market'" got
    invented opening hours and a menu.
  - **3D for Roblox:** the baked ambient occlusion is multiplied into the colour map (strength 0.6,
    `AO_IN_COLOUR`), because Roblox's SurfaceAppearance has no AO slot and dropped it on import. The AO map then
    comes off the material, so no viewer darkens the model twice.
  - **upscale_image:** a cut-out keeps its transparency (SeedVR2 works in RGB), and a black result (a known SeedVR2
    int8 failure) is refused instead of delivered.
  - **paint_image:** a mask painted on a transparent sheet is read from its alpha; read as grey, its strokes
    repainted at about 30%.
  - **Speech words check:** accented letters stay in their word, curly apostrophes count, and when either side has
    digits, numbers are left out on both sides. "Café", "don't" and "2026" read as errors, so good takes were flagged for a redo.
  - **MP3 / OGG copies of speech and sound effects lost everything before a pause:** ffmpeg 5.1's silenceremove
    (the media-mcp image's Debian ffmpeg) cut at a silence inside the sound, not only at its ends. "The market
    opens at dawn, so get some rest." played as "get some rest" in the MP3 while the FLAC was whole; the story
    tools' voice lines had the same cut ("Jackpot!" began at "pot"). The ends are now found in Python and cut with
    atrim, so pauses inside are kept.
  - **Breeze TTS 2:** lines may run to 240 s (max_new_tokens 3000); 1500 cut off lines near the 2000-character
    limit.
  - **Job machinery:**
    - A job stopped by an unusual exception now ends failed. It stayed "running" for ever, held a queue slot and
      was resumed on every restart.
    - A cancel during the text read-back retry is no longer swallowed.
    - A pipeline's own steps no longer count against the 20-job queue: one short film's steps filled it for
      everyone.
    - Notes added while a job runs survive its finish. The keep-outline and picture-extended notes reach the job
      (they went into params, unseen).
    - The padded lip-sync audio is deleted once uploaded; it piled up in the uploads folder.
    - A finished ComfyUI step whose history lags is waited for, not failed with a bare KeyError.
    - A run-on script sentence is split into scenes instead of failing at 1,200 characters.
    - PROMPT_LLM_EXTRA must be a JSON object, and it can no longer replace the messages.
  - Docs: upscale_video's limit is 600 s (it said 120 s). The compose example pins ComfyUI v0.49.0 with
    --reserve-vram 2, as running.
- **Upgrades (installed after the deploy, then compared live before they become defaults):**
  - **Direct3D-V3 1.1** (2026-12-12; ComfyUI 0.49.0 runs it): every stage retrained with 22 blocks instead of 17,
    for finer relief and surface patterns. The built-in refiner uses the 1.1 bf16 stage files once its 512 and 1024
    stages are installed (they're offered as optional downloads), and 1.0 until then. Official sampling is
    unchanged (15 steps at cfg 4).
  - **Stable Audio 3 Medium Base**: `generate_bgm(quality="high")` runs the undistilled model at the official
    template's 50 steps and cfg 7.
  - **SAM 3.1**: `segment_image(engine="sam3")` for crisp object edges from a short noun phrase, as in the official
    template. WeVisOne-VL stays for longer descriptions.
  - **Server-side defaults** (`/api/prefs`): bgm_quality, segment_engine, d3d_version and refiner_auto can be
    switched after a live comparison without a new release. `"auto"` arguments follow them.
- **Consent flags default to given** (likeness_consent, voice_consent, speaker_consent): the owner's own uploads,
  for personal use. An explicit false still refuses. The public-figure and under-18 photo checks are unchanged.
- **The model trash empties itself** after `TRASH_KEEP_DAYS` (7 by default; 0 keeps it until emptied by hand), so
  the space comes back on its own. The usage report says how long the trash is kept.
- **generate_singing_video starts where the singing starts:** without audio_start_seconds, the vocals are split off
  the whole song first and the clip begins at the first sung phrase. The body is driven by that same split, so the
  song is separated once. In the sweep, the song's ukulele intro ran 12.5 s, so a 6 s clip from 0 had nothing to
  sing. A part with almost no singing gets a note.
- **make_duet_song failed at the mixing step** ("No module named 'soundfile'"): the mix read and wrote audio with
  librosa and soundfile, which the media-mcp image doesn't have (the test machine did). It now uses ffmpeg, mono
  parts at full level. A new test checks that every import is in the image.
- The model clean-up no longer counts an old job's fallback file as in use. BiRefNet v1, picked by a 5.48 job, stayed
  "used" for ever next to v2.
- Assembly notes say how many views the name finder used (they said five).
- The model clean-up counts only the 3D model file a job actually loaded as used, not every candidate it could have
  picked.
- The health check reads ComfyUI 0.49's attention choices. It said "not offered", although jobs did use Comfy
  Kitchen attention.

### Music videos follow the singing
- **No more mouthing words to an instrumental.** In the sweep's parody video the singer sang along, mouth wide open,
  through a 10 s ukulele intro with no voice: the automatic plan made every shot a lip-sync shot and told the model
  "singing passionately" whatever the audio held. Now, once the vocals are split off, an automatic plan is cut again
  along the sung and instrumental stretches: lip-sync where the voice sings; b-roll and shots of the singer
  listening, lips closed, over intros, solos and outros. A planned performance shot that falls on a part with no
  singing (under 25 % sung) is rendered without lip-sync. The notes say what was changed.
- **Lip check.** Finished music videos and singing videos are checked by the vision model: frames from where the
  vocals are silent and from where they sing. A mouth that moves with no voice, or stays shut while the voice sings,
  becomes the job's warning. (The game-playthrough review reads a tester's spoken commentary, so it can't judge
  lip-sync; this check is built for it.)
- The parody video's own shots no longer carry the lyric's subject: Klein drew a diptych (the singer on one half, the
  song's cat on the other). The subject goes to the b-roll (`broll_concept`, new on create_music_video), and every
  keyframe asks for one scene with no split screen.
- A parody made from an analysis that heard few of the real words (8 % in the sweep) now says so on the song and on
  the parody video. Its kept lines and captions come from that analysis.

- **Dubbing a captioned video.** The sweep's Spanish dub of a presenter video kept the English captions burned into
  the picture. A video this server captioned (presenter, explainer) is now dubbed from its clean copy, and the new
  language's captions are burned in the same way.

### Web console: viewing results
- **A new viewer for pictures, videos and 3D models.** It opens at the media's own shape (a portrait clip no longer
  plays in a wide box with half the picture off-screen) and can be resized by dragging its corner; the size you
  pick is kept for next time. Fit, actual size (1:1), backdrop (dark, light or checker for transparent PNGs), full
  screen, and for 3D models turn and reset view. The arrows (or ← →) step through every result on the page. Keys:
  F full screen, 0 fit, 1 actual size, B backdrop, R turn, Esc close. On a phone it fills the screen. Going back
  or to another page closes it, and focus returns to the card you opened.
- **A finished job opens on its result.** The job page shows the main video, picture or 3D model large at the top,
  in its own shape, with Open larger and Download; the files follow, then notes and timing (they came first).
- **Card previews show the whole picture.** Portrait pictures and videos were cropped top and bottom: the 4:3 box
  grew to the picture's height and hid the rest.
- **3D cards show the model.** A still is rendered once in the background the first time the card is shown and kept
  with the other previews; until then the card shows the cube.
- **Pipelines show what their running step is doing.** A dub sat on "re-syncing the lips" for 20 minutes while its
  step counted InfiniteTalk windows; the job page, dashboard and media_check_job now add the step's own progress
  ("re-syncing the lips · rendering window 2 of 5").
- Contact sheets, playthrough clips and brand-kit logos, intros and outros open in the viewer too. Cards open with
  Enter or Space.

### Review fixes
- A wrench, key, coin, sword and other naturally flat things no longer get "the model came out flat". A figure
  holding one still does.
- The singing video's job page shows the start it picked (it showed 0 s).
- The first part-model release after media-mcp starts sends both trigger values, so ComfyUI can't answer it from a
  cache kept across the restart.
- Saving server defaults from two places at once keeps both changes.
- Duet mixing has time limits on its ffmpeg steps.
- Options review: every tool parameter now reaches chat clients with help text (media_check_job's wait_seconds,
  generate_3d_model's qa_votes and anchor_image, check_3d_model's creature checks had none), and the tool reference
  covers the sheet-build options, convert_3d_model's remesh and bake sizes, build_vehicle and the private-library
  tools.
- MCP tool titles read properly ("Generate BGM", "Check 3D model"). The image needs mcp 1.30 (the newest 1.x). The
  2.x SDK is a separate migration (renamed server class, new transport settings) and isn't part of this release.

## 5.50.1 (2026-12-16)
From the first 5.50 run (Corvette v10, reusing v9's model; 2 min 20 s instead of 76 min). On the same model, the body
went from 1,595 pieces to 3, the V8 from 460 to 1, the wheels from up to 146 to 1, and the doors and hood from 28–49
to 1–2.
- The floor panel under the V8 (the hood's backing dropped below the engine) is lifted to the body's underside where
  it would poke out (it hung below the nose).
- The GLB report counts vertex colours stored with a material as colour (it wrongly called the backing panels bare).

## 5.50.0 (2026-12-16)
3D assemblies: one release for the root causes found across the Corvette runs (report:
claude/media-gen-assembly-root-causes-2026-12-16.md in the project).
- **One surface (speckle, broken body).** The cutting works on the faces joined across UV islands. rig_assembly joins
  the vertices before Decimate: the 5.49.3–5.49.5 bodies came out in up to 1,634 pieces with cracks (reproduced
  offline: 1,265 pieces without the join, 1 piece with it, UVs kept). Backing panels use the joined normals.
- **Clean part masks (ragged edges, crumbs, hinge lines, swallowed parts).**
  - Nine views instead of five (both sides, the front and the back added).
  - Votes are weighted by how squarely a view sees the face, and by the share of its pixels in the mask.
  - Scores are smoothed over the surface, fading across creases.
  - Parts are decided across all of them per face.
  - Crumbs are dropped and small holes filled, for name-found and P3-SAM parts alike.
- **Measured results.**
  - Notes give each cut's pieces and edge ratio, and every delivered mesh's triangles and pieces.
  - Warnings flag ragged or broken cuts, broken-up GLB parts and untextured parts.
  - debug_zip holds the views, masks, scores, segmentation and boxes.
- **reuse_from**: an earlier assembly's whole model, built parts, segmentation, picture, plan and seed are reused, so a
  rerun takes minutes.
- **Plans.** plan_json leaves out the backing panels, and a passed plan that has them drops them (they were cut out as
  parts). Side-named repeats form a group, so the wheels share the best cut.
- A backing panel over a built part becomes the floor under it (the hood's panel hid the V8).
- Hidden parts are built at 512 voxels from the start (the V8 lost about 30 minutes to two out-of-memory tries).
- Deploy media-mcp and the rig: `bash deploy.sh mcp rig`.

## 5.49.5 (2026-12-16)
3D assemblies (from the 5.49.4 Corvette: 23 parts, backing panels behind every opening, no warnings):
- A part its name did not find keeps the faces inside its own box from a bigger part's name mask, for the box cut.
  The hood's mask had covered the closed pop-up headlights and left them 22 and 13 triangles.
- The closing note describes the backing panels instead of saying cut-out parts are open underneath.

## 5.49.4 (2026-12-16)
3D assemblies (from the 5.49.3 Corvette: textured, 17 parts, 6 of 8 found by name):
- Parts found by name get a backing panel too (the doors, hood and hatch opened onto bare holes).
- The exported-GLB check compares against the triangle counts after the rig service's decimation; it warned on every
  run since 5.49.3 and the closed sheet was drawn from the parts instead of the GLB.

## 5.49.3 (2026-12-15)
3D assemblies (from the 5.49.2 Corvette run: 23 parts and 7 motions, but white parts):
- Part triangle budgets are applied in the rig service's Blender (Decimate, collapse), which keeps UVs and vertex
  colours. trimesh's decimation dropped the texture, so the body, doors and wheels came out white. The 5.49.2
  fast_simplification dependency is gone again. Rebuild foundry/rig (`bash deploy.sh mcp rig`).
- The name finder copies its five views out of the rig job's folder before that folder is removed (5.49.2 failed
  with "No such file ... view_0.png" and fell back to box cuts).
- The joint review no longer re-hinges parts of a plan passed in with plan=; it only notes its doubts. It had moved
  the C3's rear glass from its roof hinge to the tail.

## 5.49.2 (2026-12-15)
3D assemblies (from the 5.49.1 Corvette run, which came back with 3 parts and no texture):
- Segments are matched to plan parts with a forgiving score: the plan's box grown by a quarter each way, and the share
  of the part's box the segment covers (geometric mean). The four P3-SAM wheels sat 30 cm off their planned boxes and
  matched none; they match now, while the whole body and the sill strips still do not take a door.
- X-Part is opt-in (complete_parts now defaults to false). Its rebuilt parts carry only vertex colours, so the body
  lost its texture; P3-SAM's labels split the textured model, and missing parts go on to the name finder and the box
  cut (with backing panels).
- With X-Part on, parts no segment matched are cut out of the rest by their boxes instead of staying in the body.
- The media-mcp image installs fast_simplification, so assembly parts are decimated (the body was 216k triangles).
generate_3d_model:
- The 512-voxel out-of-memory fallback also runs its remeshes at 512 (the clean-up at 384). The Corvette's V8 ran out
  in RemeshMesh on all three tries.

## 5.49.1 (2026-12-15)
- The media-mcp image now copies engines28.py (5.49.0 left it out of the Dockerfile's file list, so ACE-Music Flash,
  RMBG 3.0, segment_image and remove_object_from_video were off and the Models page failed on them with a KeyError).
- Tests: check_549 fails when a server or rig module is missing from its Dockerfile.

## 5.49.0 (2026-12-15)
New engines (ComfyUI 0.49; each graph follows the official ComfyUI template and passes 0.49's own validate_prompt):
- generate_music engine "ace_flash": ACE-Music V1 Flash (ABC score + plan, then the song; up to 600 s, 48 kHz stereo).
- remove_background engine "rmbg3": RMBG 3.0 soft alpha mattes (fur, hair, glass).
- segment_image: WeVisOne-VL text-prompted cut-out and mask.
- remove_object_from_video: LTX-2.3 + the Obscura Remova IC-LoRA (core LTXVAddGuide with IC-LoRA parameters). The
  catalog can now hold a direct download link (Civitai) as a source.
3D assemblies:
- Parts found by name: WeVisOne-VL masks on five views, voted onto the faces through face-index pictures that the rig
  service's Blender draws from the same cameras (new rig job kind "faceviews", rig_faceviews.py; rebuild foundry/rig).
- Joint review: the vision model checks each hinge on a render of the opened model; a clear "wrong edge" answer
  re-hinges the part.
- Repeated spinning parts share the most complete cut; box-cut parts get an inner panel on the body.
Speech and transcripts:
- register_voice uses Qwen3-ASR 1.7B for transcripts when it is installed (Whisper otherwise).
- transcribe_media writes accurate_txt from Qwen3-ASR beside the faster-whisper timings.
- Speech jobs check their words with Qwen3-ASR in the same run and warn on a take that differs from the script.
Clean-up:
- BiRefNet v1 and the UltraTex metallic/roughness LoRA (unused since 5.38) are out of the catalog, so the Models page
  lists them as unused.
- LATO.2 is no longer installed by default (it lost the 5.47 A/B to decimation).
Kept on purpose:
- LTX-2.3 stays: it is the base of the official IC-LoRAs (object removal, outpainting, union control) and of lip-sync.
- Qwen-Image-Edit 2511 stays: the official multi-angle template still uses it.
Not added yet:
- LongCat-Video-Avatar: no official ComfyUI template yet.
- LTX-2.5 DFR / temporal upscaler: only inside a large production graph.
- Speaker-similarity scoring: needs a speaker-embedding model.

## 5.48.5 (2026-12-15)
- create_3d_assembly: the closed preview sheet is drawn from the exported GLB itself, after a check that the GLB at
  rest has the same bounds and triangle count as its parts (a warning says what differs). The sheets used to come
  from the parts only, so they looked right while the viewer showed a second set of wheels.
- deploy.sh: one command to rebuild and restart after unpacking a release (`bash deploy.sh` for media-mcp only, or
  name the parts: mcp rig comfyui levo singer puppet addons all).
- Tests: check_rig_template reports SKIPPED (exit 0) when no Blender is available, instead of failing.
- Tests: check_qa3d_strict now passes everywhere. Without the audited render tiles its stand-in tiles were blank grey,
  so no head was found and the eye question was never asked; they now show a plain four-legged outline. (Test only.)
From the 5.48.3 Corvette (P3-SAM found 15 parts, but 0 of 12 planned parts matched, and the parts were box-cut):
- create_3d_assembly: P3-SAM's and X-Part's meshes are lined up with the model before matching. They work on a
  normalised copy (centred, unit size, axes possibly swapped), so their boxes were in the wrong place. Every axis
  order and sign is tried with a box fit, and the closest fit to the model's surface wins.
- Side and roof parts reach the model's side or top. The planner put the doors and wheels about 15% inside the car's
  sides, so the outer wheel faces stayed in the body (a second set of wheels) and the doors came out as 10 cm glass
  strips. A cut part on one side whose edge is within 20% of that side is taken out to it, and likewise a roof
  part's top edge. The plan itself is left as written; the notes list what moved.
- Built parts: the picture prompt names the other planned parts to leave out (the chassis was drawn as a rolling
  chassis with its own wheels), and a built part may stretch up to 1.5x along an axis to fill its box (the chassis
  came out 1.7 m long in a 4.2 m box).

## 5.48.4 (2026-12-15)
- create_3d_assembly, third GPU test (5.48.3): P3-SAM's segments were read, and X-Part ran (6 minutes), but it saved
  its parts to ComfyUI's default output folder (/data/ComfyUI/output), not the --output-directory, because the
  isolated node packs ignore that flag. comfyui/entrypoint.sh now turns that folder into a link to /outputs (the old
  folder is kept, renamed output.pre-5.48.4), and media-mcp maps paths under either folder to its own mount
  (COMFY_APP_OUTPUT, default /data/ComfyUI/output). Needs the comfyui image rebuilt.

## 5.48.3 (2026-12-15)
- generate_3d_model: game_mesh "auto" now always decimates; LATO.2 is opt-in (game_mesh="lato2"). The rest of the
  5.47 GPU A/B agreed with the King: the Bear at 20k (LATO.2 7.9k faces in 64 pieces, jagged vest edges) and the
  wrench at 8k (same face count, LATO.2 250 UV islands against 33, a smear in the ring hole). This replaces 5.48.2's
  10k-faces rule.
- create_3d_assembly segmentation, second GPU test: the job ran but its parts file was not found (HTTP 404), so the
  parts were cut by their boxes again. The segmentation now saves to an absolute path under ComfyUI's output folder
  (COMFY_CONTAINER_OUTPUT, default /outputs) and media-mcp reads it through its own mount of that folder, with /view
  as the fallback. Errors name where the node said it saved.
- X-Part never ran: XPartGenerateParts is not an output node and nothing read its result, so ComfyUI skipped it
  (the step took 90 s). A text preview of its save path now keeps it in the graph and reports the file.

## 5.48.2 (2026-12-15)
- generate_3d_model: game_mesh "auto" takes LATO.2 only for face budgets it can reach (10,000 or less). LATO.2 places
  at most 5000 vertices, so on the 5.47 King test at a 20k budget it stopped at 8.5k faces in 161 loose pieces, with
  more UV islands (646 against 367) and a smeared monocle; decimation kept 19k faces in one connected piece and the
  crispest monocle and trim. game_mesh "lato2" still forces it.

## 5.48.1 (2026-12-14)
- create_3d_assembly: the part segmentation loads the model with GeometryPack's path loader. The file-list loader's
  choices are fixed when ComfyUI starts (its isolated environment caches them), so the first GPU test's upload was
  refused (HTTP 400) and the parts were cut by their boxes instead.

## 5.48.0 (2026-12-14)
- **create_3d_assembly** (assembly3d.py, rig/rig_assembly.py): a picture plus a description -> a 3D model broken into
  named parts with working joints and one animation per motion (hinges, slides, spinning wheels, detachable panels
  that stow, explode for machines and anatomy layers). Agnostic: the part tree, places and joints come from an LLM
  plan (editable, passed back as plan=), not from code per object kind. Parts come from the model built from the
  picture (segmented and rebuilt closed by Hunyuan3D-Part P3-SAM + X-Part when installed, else cut along their boxes
  with planar cuts), or are built on their own from a generated picture when the photo doesn't show them. Blender
  assembles pivots, hierarchy and NLA-track animations into one GLB; a three.js viewer page, joints JSON and posed
  previews come with it. Tested offline end to end with real Blender (hood opens up about its back edge, four wheels
  spin in one looping motion, the engine built separately sits under the hood).
- install.sh: ComfyUI-GeometryPack and ComfyUI-Hunyuan3D-Part (isolated comfy-env environments; H3DPART=0 skips).
- rig service: new "assembly" job (rebuild media-rig).
- Fix (5.47.0 options): the parts route (characters from a sheet) dropped the new quality options, so its builds
  always decimated; they are now passed on, and a record without them resolves game_mesh "auto" when it builds.

## 5.47.0 (2026-12-14)
3D quality pass from PixelArtistry's local character pipeline (one concept image to a playable character on a 16 GB
card): every gap it showed against Media_Gen is filled or written down.
- **Bake and UV checks** (`bakecheck.py`, every game model and check_3d_model): black or white AO, flipped, scrambled
  or noisy normal maps, flat or empty colour maps, overlapping islands, island count, texture use and stretch. A
  broken normal or AO map is taken off the material; the warning says what was found. Their bakes failed four times
  without an error; ours could too.
- **LATO.2 game mesh** (`game_mesh`, "auto" uses it once installed): artist-like topology instead of decimation, the
  detail in the normal map; falls back to decimation if it fails.
- **Clay render for the refiner** (`clay`): FLUX Klein redraws the picture as grey clay, which the refiners read as
  form; colours still come from the colour picture. "shape" also feeds the shape model (TRELLIS.2 then takes its
  colours from a second conditioning on the colour picture).
- **Direct3D-V3 built-in**: frequency-decoupled guidance (MediaGenD3DGuidance, verified equal to MostAadTech's
  implementation), 16 steps, `refine_strength` to refine from the coarse SDF instead of regenerating.
- `unwrap_method` ("adaptive"), `clean_resolution` (1024), `ultratex_pass2` (45-degree second pass).
- **SkinTokens rigging** (`rig_3d_model method="skintokens"`): ComfyUI node pack + 0.7 GB checkpoint, then the rig
  service's new "finish" job (Blender clean-up, optional R15).
- **Described clips** (`rig_3d_model custom_clips`): plain-language clips (or keyframe specs) on the template
  skeletons, written by the prompt LLM, baked with IK-planted feet, foot slide reported. Checked in Blender on the
  King: wave, crouch, pickaxe swing and wave-while-walking all baked with 0 foot slide.
- install.sh: ComfyUI-LATO2 and ComfyUI-SkinTokens (on by default; LATO2=0 / SKINTOKENS=0 skip them).
- Not taken: HY-Motion (needs 24-26 GB), Kimodo (77-joint skeleton to retarget, worst foot slide in their test),
  AutoRemesher (QuadriFlow is already there), VecShape (weights licence unstated, local 23 GB conversion, no colour
  voxels for the fallback paint).

## 5.46.4 (2026-12-14)
- A clone music video no longer fails on its last close-up. The Sherry & Rodney test asked InfiniteTalk for 4.02 s
  starting 71.68 s into a 75.70 s vocal, and float rounding left 4.0199 s, so the shot was refused.
  - generate_video engine "infinitetalk": a duration up to 0.1 s past the end of the audio is trimmed to what is
    left instead of refused. A larger overshoot is still refused.
  - create_clone_music_video: close-up and full-body shots never ask for more of the voice track than is left.
- Retrying a failed clone music video or duet song (same seed) keeps the finished shots and steps, as InfiniteTalk
  and foley retries already did. Only steps whose result files still exist carry over.

## 5.46.3 (2026-12-13)
- Dancing keeps the person's face. In the first Sherry & Rodney test, Wan Dancer, given a close-up photo, invented a
  different, full-body dancer in front of a giant copy of the photo. Wan Animate 2 copying a dance clip kept
  Sherry's face, hair, earrings and dress in every frame.
  - generate_dance_video, music only: engine "auto" (new, the default) uses Wan Dancer only with a full-body photo and
    one of its five styles. Otherwise LTX first makes a reference dance in the asked style (whole body, static
    camera, 5-20 s) and Wan Animate 2 copies it onto the person. engine "copy" or "dancer" forces one route.
  - Whether a photo is full-body comes from the vision model ("head to feet, or at least the knees"), or from OpenCV
    when there is no vision model (a face taller than 1/8 of the picture means a close-up).
  - New styles for the copy route: country (line dance), two_step, disco, swing, ballroom, alongside street, kpop,
    latin, tap and classical. Wan Dancer still knows only its five.
  - create_clone_music_video: dance shots copy one LTX reference dance in dance_style by default (dance_engine
    "copy"; "dancer" is opt-in). Copied dance clips loop when a shot is longer than the clip.

## 5.46.2 (2026-12-13)
- generate_music `engine="auto"` (the new default). A sung English song of up to 240 s goes to MiniMax Music 3 when
  its files are installed. ACE-Step 1.5 XL's vocals came out scratchy in the 2026-12-12 tests: a cut-off near 16.5
  kHz and tonal artifacts from its own decoder, which no setting removes. MiniMax's vocals were clean.
  - Instrumentals, `quality="high"`, other languages and longer songs stay on ACE-Step. `cover_of` goes to YuE2.
  - `engine="ace"` still forces ACE-Step, and `MUSIC_AUTO_MINIMAX=0` brings back ACE as the default.
  - A song now takes 4-8 minutes instead of about one.
- 3D rebuild (merged mode and objects): a count that differs from what the description asks for ("3 valve wheels
  where the expected has 2", the twin-valve crossbow) now also triggers the one rebuild. Before, only counts against
  the drawing did. The build with fewer problems is kept.

## 5.46.1 (2026-12-13)
- Out of GPU memory: Wan Dancer, Wan 2.2 S2V and Wan Animate 2 jobs try once more one size down (480x832 to
  384x672, 832x480 to 672x384, 640 to 512 square) after freeing ComfyUI, with a note. The Dancer models (18 GB each)
  are bigger than the 16 GB card.
- create_clone_music_video: a full-body, dance or scenery shot that fails (out of memory, a model not installed)
  becomes a close-up of that singer instead of failing the whole video; the notes list each swap.
- upscale_video takes videos up to 600 s (UPSCALE_VIDEO_MAX_SECONDS; it was 120). It already works in parts, each
  its own ComfyUI run, so a whole music video no longer has to be split and re-joined by hand. dub_video's 720p+
  re-upscale follows the same limit.
- stitch_videos crossfades: both sides share one time base (the edit_video fix of 5.45.8, applied here too).
- Health shows ComfyUI's free memory, with a warning under 12 GB (last night's video ran with 2-14 GB free), and
  whether the fast INT8 attention is offered.

## 5.46.0 (2026-12-13)
Whole-body music and parody videos of real people from their photos. All three engines are native ComfyUI nodes
(0.47.3 has them); only model files are new (about 71 GB, listed below).
- **generate_dance_video**: one full-body photo dances.
  - With dance_video, the person copies that clip's body, hand and face motion (Wan Animate 2 distilled int8, 10
    steps). It runs in windows of 77 frames at 16 fps, each continuing from the last frame of the one before, up to
    120 s, colour-anchored and smoothed to 32 fps with FILM.
  - With music only, the person dances to the beat (Wan Dancer, the template's global plan pass plus local 5 s
    pieces at 30 fps): street, K-pop, Latin, tap or classical, at four energy levels, 5-30 s.
- **generate_singing_video**: the whole body sings the vocal (Wan 2.2 S2V, 4 steps with the lightx2v LoRA, chunks of
  77 frames at 16 fps chained in one graph, up to 40 s). The vocals are split off a full mix first, the result is
  smoothed to 32 fps, and the original mix is the soundtrack. InfiniteTalk stays the engine for close-ups.
- **create_clone_music_video**: a song plus 1-2 people (saved characters, or a photo and full-body photo each) gives
  the finished video. A make_duet_song job brings its two vocals and who sings where; otherwise parts are given, or
  the sung stretches found in the word timing alternate between the singers.
  - Sung parts become shots of 3-10 s alternating a close-up (InfiniteTalk) and a full-body shot (S2V). Shared parts
    switch singer every 5 s.
  - Stretches with no singing of 4 s or more become dance shots (copying dance_video, or Wan Dancer to the song), with
    optional b-roll prompts (LTX).
  - Each shot is driven by its singer's own vocal and upscaled 2x (RelayVSR), and edit_video cuts them frame-exact to
    the song. Every step is a child job, so a restart resumes.
- Consent and safety: every photo of a real person needs likeness_consent=true (you, or an adult who agreed). A
  photo the vision model reads as someone under 18, or as a well-known public figure it can name, is refused.
- Saved characters gain a full-body photo, "this is a real person" and the consent statement (console Characters
  page and /api/characters). A real person's photo is not stored without the consent statement.
- Photos of another shape are extended outward to the video's shape (FLUX 3 Klein outpaint, fit_picture) instead of
  cropped, so heads and feet stay in.
- make_duet_song's parts_json also records when the singing starts and ends, so the clone video dances the intro
  and the outro.
- Model files (Models page; the Health > Graph check covers the three new graphs):
  - Wan Animate 2: wan_animate_2_distill_int8_convrot (16.7 GB, Comfy-Org/Wan-Animate-2) and clip_vision_h
    (1.3 GB).
  - Wan Dancer: wan2.2_dancer_14b_global_fp8_scaled and _local_fp8_scaled (18.3 GB each, Comfy-Org/Wan-Dancer).
  - Wan 2.2 S2V: wan2.2_s2v_14B_fp8_scaled (about 16.4 GB), wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise and
    wav2vec2_large_english_fp16 (Comfy-Org/Wan_2.2_ComfyUI_Repackaged).
  - Already installed for InfiniteTalk and shared: umt5_xxl_fp8_e4m3fn_scaled, Wan2_1_VAE_bf16, the lightx2v I2V
    LoRA, wan_2.1_vae.

## 5.45.8 (2026-12-12)
- Faster long video jobs: InfiniteTalk, Wan and LTX graphs get ComfyUI's Model Attention Backend node set to Comfy
  Kitchen INT8 attention when ComfyUI offers that choice (ATTN_BACKEND=auto; "off" keeps PyTorch attention, "all"
  patches every diffusion model). On this card an InfiniteTalk window (81 frames, 480x832, 6 steps) took about
  8 minutes with PyTorch attention. Picture models are left alone. When the INT8 module is not installed the
  choice is not listed and nothing changes; the media-mcp log says "model(s) on INT8 attention" when it applies.
- 3D check: "missing" or "different shape" remarks that come only from views where the model is thin (a wrench seen
  from its edge, a blade end-on) are left out of the verdict and listed in the note instead. The thin views come
  from the model's box seen along each view direction (under 35 % of the widest outline). 5.45.4 run: the wrench
  was marked "unsure" for a "missing" jaw seen edge-on.
- Kit mode props: a prop sized from its drawn height is capped at 1.25 x its drawn width (the box in picture A, as a
  share of the body's drawn width), and a worn prop (hip, flank, chest) spans at most 35 % of the body's height.
  5.45.4 run: Capo's smoke bomb came out torso-sized.
- Kit mode eyewear and masks: after seating, side arms that reach past the back of the head are shortened to 90 %
  of the head's depth (the prop squashed front to back, the lenses kept where they sit). 5.45.4 run: Capo's
  sunglasses' side arms were far too long.
- Background removal (remove_background and cutout pictures) puts back a dark outline that BiRefNet cut off: dark
  pixels joined to the cut-out's edge, within about 4 % of the picture's size, on a light background only
  (OUTLINE_KEEP=0 turns it off). 5.45.4 run: the potion icon lost its thick black line.
- LTX image-to-video and lip-sync: a start picture of a different shape than the video (more than 12 % apart) is
  first extended outward by FLUX 3 Klein (outpaint; the original pixels kept exactly, each side grown at most to
  twice its length), so the graph's centre crop removes little or nothing. START_EXTEND=off brings back plain
  cropping; any failure falls back to it. 5.45.4 run: a square fox picture cut to 16:9 lost the tops of its ears.
- reformat_video smart fit: with no face anywhere in the video (or no face model in OpenCV) the crop follows the
  main object (edge strength plus motion, smoothed like the face track) instead of sitting in the centre.
- Voice lines (generate_speech and scenes) get the same gain-only true-peak fix as song masters: above -1 dBTP they
  are turned down to -1 dBTP before the levels check and the game copies (before, only the console's finish pass
  did it). The song fix now also starts at -1 dBTP (was 0) and keeps any file type.
- 3D merged mode: when the shape checks find nothing to rebuild, the close vision review now runs on the unpainted
  build before the paint, and a "bad" verdict for a split, missing, doubled or extra part starts the one rebuild
  (from the other drawing when the build was shaped from one, else another seed); the build with fewer problems is
  kept as before, and the review that asked for it is not run twice. "unsure" does not rebuild (too many false
  alarms for a 15-minute build). MESH_REVIEW_RETRY=0 turns it off.
- edit_video: a fade (or any xfade transition) after a plain cut failed with "First input link main timebase
  (1/1000000) do not match ... (1/12800)"; both sides now share one time base.
- New tool make_duet_song: a two-singer song in one job (MiniMax sings it in singer A's voice, SoulX-Singer
  re-sings singer B's parts, the lyrics' section headers say who sings where, the parts are timed from the sung
  words, the vocals are mixed with smooth hand-overs, -14 LUFS / -1 dBTP). Needs voice_consent=true for voice_b. On
  the console under "Songs and parody". Checked against the hand-made Sherry & Rodney mix: the hand-overs land
  within 1.5 s of the hand-picked ones.

## 5.45.7 (2026-12-12)
- generate_song_personal (LeVo 2): a "female" style with country / americana / bluegrass / honky-tonk or the
  timbres dark / alto / deep / smoky is rewritten (pop or warm, plus fiddle, steel guitar and banjo for the country
  sound), because this LeVo build sang every such take with a man's voice; "female, ... pop" stays female. The
  change is listed in the reply and the job notes.
- Song masters that peak above 0 dBTP (MiniMax gave +1.4) are turned down to -1 dBTP (gain only).
- Verified live on 5.45.6: MiniMax songs now have normal stereo (left/right correlation 0.77, was about 0.1) and
  no noise floor between notes; the static is gone.

## 5.45.6 (2026-12-12)
- MiniMax Music 3 computes in fp16, as its weights were released (MINIMAX_COMPUTE; "default" turns it off). The
  ComfyUI flag --bf16-unet forced it to bf16, a likely part of the static.

## 5.45.5 (2026-12-12)
- MiniMax Music 3 decodes in one pass by default (MINIMAX_DECODE=tiled brings back tiled decoding, now with a
  wider overlap). Every MiniMax song on this server had left and right channels that barely matched (correlation
  about 0.1) with a noise layer at 5-12 kHz, heard as static. Rebuild media-mcp, then compare a new MiniMax song.
- Songs get an audio check: left and right channels that barely match are flagged ("can sound phasey or like
  static") instead of the song passing on loudness and words alone.
- create_explainer_video: the first title card uses the plan's title, not the narration cut off with "...".
- Console: generate_music is labelled "Song or track" (it said ACE-Step for every engine).

## 5.45.4 (2026-12-12)
From a full run of every pipeline (52 jobs) and 15 Roblox 3D builds on 5.45.3 (8 merged characters, 3 kit builds,
4 gear objects). Rebuild media-mcp only; no ComfyUI change.
- Memory: before each ComfyUI step, when the box has less than COMFY_MIN_FREE_RAM_GB (10) of RAM available,
  ComfyUI's models are released first. With 1.5 GB free a 20 s short film took 85 minutes and 3D builds 40+.
- Scripts from the local LLM: a JSON answer with a missing comma, trailing comma, smart quotes or code fences is
  repaired, and an answer that still isn't valid is asked for once more (a podcast failed on a missing comma).
- create_short_film: a shot that names a character by a short name ("Finnegan") uses the defined character
  ("Finnegan the Fox"); before, it drew a new one from the name alone (a boy in a green jacket, a bear).
- create_explainer_video: a scene with no graphic content shows a picture of what is said (or kinetic text) instead
  of a title card of the narration cut off with "..." (3 of 4 scenes in the test).
- Ideogram: with quoted lettering, only that text is lettered (it added a shop name, "EST. 1947" and an address).
- generate_sprite_sheet: one-word poses (idle, walk, jump, wave, run, attack ...) are spelt out for the edit model,
  the pose comes first in the instruction, and a pose whose outline matches the first one is drawn again (all four
  poses came back as the same standing drawing).
- paint_image: a small area is painted on a close-up crop at full detail and put back (a "small yellow butterfly"
  in a corner came back as more leaves); everything outside the mask stays pixel for pixel.
- Loudness: the quality check now fixes a video whose true peak is above -1 dBTP (the sound is turned down by the
  overshoot, the picture copied) instead of only warning; studio renders get the same pass; foley "mix" uses the
  true-peak limiter (InfiniteTalk delivered +1.6 dBTP, the music video -0.8, the foley mix -0.5).
- create_music_video: the performance shots lip-sync to the vocals split from the song (drums no longer drive the
  mouth); the soundtrack is still the full mix.
- Drama 3: a one-off reference clip without a transcript is trimmed to its first 20 s (DRAMA_REF_SECONDS).
- stitch_videos: transition "fade" (edit_video's word) means crossfade.
- 3D: a prop whose shape runs out of GPU memory twice is made a third time at 512 voxels instead of being left off
  (a candy sack asked for 10 GB more at the 1024 decode); the model check no longer calls items that come in pairs
  by name (suspenders, glasses, boots, gloves ...) doubled.

## 5.45.3 (2026-12-12)
From the live smoke test of 5.45.2 (LTX, foley straight after a video, dub_video lip_sync, Ming and Drama 3 all
passed; the transcripts matched the text).
- generate_foley: HunyuanVideo-Foley often makes very quiet sound (about -48 LUFS), and the levelling gain was capped
  at +20 dB, so a 3 s test clip came out at -28 LUFS instead of -18. The foley cap is now +32 dB (the -1 dBTP ceiling
  still applies), and the job notes show the gain used. No ComfyUI change: rebuild media-mcp only.

## 5.45.2 (2026-12-12)
The pre-deploy audit of 5.45 (six reviews: core, infrastructure, quality, MCP, console, engines). Install it in place
of 5.45.1, then run comfyui/addons/install.sh again (it carries 5.45.1's Ming patch). The comfyui/entrypoint.sh
changes take effect only after the foundry/comfyui image is rebuilt.
- Safety and robustness
  - Links given as inputs are fetched only from public addresses on ports 80/443 (no LAN, loopback, container names
    or other ports; FETCH_ALLOW_HOSTS to allow a host), redirects are checked one by one, and the total time is capped.
  - A lane thread can no longer die: a failed state write never raises out of the worker.
  - A ComfyUI run that times out is cancelled in ComfyUI too, so it stops holding the GPU; a job cancelled while it
    was being submitted is cancelled there as well.
  - GPU jobs don't start when the disk has less than MIN_FREE_GB (5) free.
  - Uploads: same-site check, at most 200 files and 4 GB per request, sizes checked before reading, stored off the
    event loop; duplicates are matched on the full SHA-256.
  - Files that browsers could run (HTML, SVG and others) are served with nosniff and a sandbox, and downloaded rather
    than opened. Private-library thumbnails are no longer cached by the browser.
  - The console's PIN unlock is rate-limited per client and overall; /api/resolve no longer fetches links.
  - A cancel that arrives after a job finished no longer marks it cancelled.
  - /api/files/delete refuses a whole type folder; console errors no longer show internal details.
  - The work sweep (every 6 hours) removes work folders of finished or deleted jobs, and, after WORK_KEEP_DAYS (3),
    the leftover frames and audio parts of failed or cancelled jobs.
- Correct model checks before queueing (deploy blocker in 5.45.1): Qwen-Image, Ideogram, MiniMax, YuE2, InfiniteTalk,
  Ming, Drama, foley and dub_video lip_sync are each checked against their own files; the 3D form shows the built-in
  Direct3D-V3 files. Node packs are listed as missing only when ComfyUI really lacks them (5.45.1 always said Ming,
  Drama and foley were missing and blocked the form), with "install the add-on node packs" instead of "update
  ComfyUI". A foley job with no files installed is refused instead of failing in ComfyUI.
- Engines
  - generate_foley: the previous job's models are unloaded first (it OOMed right after other GPU jobs); passes are
    planned on whole frames and each pass is fitted to its planned length before the crossfade, so the sound no
    longer drifts ahead of the picture on long videos (about 0.5 s at 5 minutes before); "mix" keeps the new sound
    to the end when the video's own audio is shorter; the length is the picture's, not the container's.
  - dub_video lip_sync: if the re-sync fails, the finished dub is delivered without it (with a note) instead of the
    whole dub failing; 4:3 and 3:4 sources render at 720x544 / 544x720 instead of being cropped to 16:9.
  - InfiniteTalk joins its windows from the frames in place (no second copy of every frame, about 6-10 GB for 10
    minutes); source frames and the drive audio are written atomically, and step files are deleted only after the
    job is marked done, so a restart at the wrong moment can't break the resume.
  - Retry with the same seed continues a failed or cancelled InfiniteTalk or foley job from its finished windows.
  - Ming no longer reloads its model before every line; Drama 3 gets a timeout that grows with the text and an honest
    ETA; the built-in Direct3D-V3 chain frees VRAM before its GPU-side SDF steps.
  - Seamless BGM loops are levelled with one gain, so the seam can't jump in level.
  - ACE-Step captions: only the key, tempo and time signature that generate_music actually read are removed ("D
    sharp minor" is now read; "a major hit" is not A major; 7/8 stays in the text).
  - install.sh pins the shared libraries (transformers, huggingface_hub, safetensors and others) to what is
    installed and checks that the new packs' dependencies import.
  - The graph checker now flags any missing required input, as ComfyUI 0.48 does.
- Quality: edit_video without fps uses the clips' own frame rate (24 fps clips no longer judder on a 30 fps
  timeline); the brand kit can't be applied twice to a video; game icons keep clean alpha edges.
- MCP: a misspelt argument gets "did you mean ..." instead of being dropped; search_library keeps its project filter;
  parameter help that spans lines reaches the client whole; numbers are accepted for number-like choices
  (detail: 1536); create_comic title="" means no title; list_recordings is read-only; media_check_job waits at most
  45 s; files can be passed by name (a1b2c3d4e5f6#mp3) and media_check_job says how; descriptions corrected (voice
  engines, song tools' library).
- Console: the foley and repaint-3D tools are in the Create menu; Escape closes only the top dialog; the dashboard
  shows jobs running beside the GPU lane and keeps keyboard focus when it refreshes; Jobs bulk selection clears when
  the filter or page changes; the playthrough review warns before leaving with unsaved edits; Docker-socket hints
  removed.
- Compose example: ComfyUI ref v0.48.2, EXPECT_GPU (the ComfyUI entrypoint refuses to start on the wrong card),
  ALLOWED_HOSTS, GUI_PASSWORD and MCP_TOKEN shown.
- New test: mcp/tests/check_audit5452.py.

## 5.45.1 (2026-12-12)
Fixes from the first live run of 5.45.0. Run comfyui/addons/install.sh again after installing.
- ComfyUI-Ming wraps ComfyUI's VAE loader and its wrapper dropped the no_init keyword ComfyUI 0.48 uses to copy a
  VAE, so every video job that copies its VAE (the bf16 video-VAE step from 5.44.0) failed with "vae_init() got an
  unexpected keyword argument 'no_init'" once the pack was installed. install.sh now patches the wrapper to pass every
  other keyword through (checked to apply once and only once).
- generate_foley levels the sound with one measured gain (to about -18 LUFS, never past -1 dBTP) instead of
  loudnorm's one-pass dynamic mode, which pushed short clips up by 20 dB and more.
- Live results of 5.45.0: Ming-3.0 (designed voice, cloned "high" voice, dialogue) and Drama 3 (designed voice, a
  cloned voice with the transcript written by Qwen3-ASR) all spoke the words as written; foley ran on a 3 s clip in
  under a minute; every 5.45.0 graph validated on the live ComfyUI 0.48.2.

## 5.45.0 (2026-12-11)
The approved tier-2 features: two new voice engines, sound effects from video, real lip re-sync for dubbing, and
Direct3D-V3 on ComfyUI's own nodes. New module engines27.py; three node packs added to comfyui/addons/install.sh
(run it again after installing); about 72 GB of model files from the console's Models page.
- Voices (generate_speech, generate_dialogue and every tool that speaks, engine="ming" / "drama"):
  - Ming-3.0 TTS (inclusionAI, MIT; Nynxz's ComfyUI-Ming on the stock loaders): top open voice cloning, voice design
    from a description, emotion and free-form direction, inline [Laughter] [Sigh]. quality "standard" = the 0.5B
    model, "high" = the 7.9B MoE "tiny" (int8). A reference over 12 s uses its speaker embedding (a transcript must
    match the whole clip).
  - Fish Audio Drama 3 (35B MoE; PedroMarinhoDev's ComfyUI-Drama3, int8 experts kept in system RAM, about 48 GB):
    the most expressive open voice, free-form stage directions anywhere in the line ([sighs], [whispers],
    <whisper>...</whisper>); style and designed voices go in as a leading direction. Cloning writes a missing
    transcript with Qwen3-ASR 1.7B. Pinned experts are off (ComfyUI runs with --disable-pinned-memory).
- generate_foley (new tool): HunyuanVideo-Foley XXL fp8 (phazei's node pack) makes 48 kHz sound effects and ambience
  that follow the picture, in 15 s passes crossfaded over 1 s (child jobs, so a restart resumes), levelled to
  -18 LUFS, put on the video (replace or mix) and saved on its own (FLAC, OGG). Up to 5 minutes. The pack's
  training-only imports of descript-audiotools/argbind are made optional at install instead of adding them to
  ComfyUI's venv.
- dub_video lip_sync=true: after the dub, InfiniteTalk renders the video again in 81-frame windows, each keyed to
  the source frame where it starts and driven by the clean new voice track, with the dub mix as the soundtrack;
  720p+ sources (up to 120 s) are upscaled 2x back. Needs speaker_consent=true (it changes how the speaker looks).
  No new downloads (the InfiniteTalk files from 5.43.0). LTX-2.3 Dub-It was not used: it cannot follow a given
  audio track (it writes its own speech from text).
- generate_3d_model refiner="direct3d_native": Direct3D-V3 on ComfyUI 0.48's built-in nodes (Comfy-Org fp16 stage
  files 512/1024/1536 and DINOv3), front picture plus the drawn side and back views, ComfyUI's KSampler (15 steps,
  cfg 4, euler/simple); the mesh comes back in the coarse mesh's frame. Opt-in for the A/B; "auto" is unchanged.
- engines26.run_it_long takes a source video (per-window keyframes), a separate soundtrack and a clean drive track.
- The model update check compares Civitai versions by publish date: an author's list order no longer flags an older
  version as newer.
- Graph check: Ming, Drama 3, Drama 3 + Qwen3-ASR, HunyuanVideo-Foley and the built-in Direct3D-V3 cases (shown as
  "add-on" / "newer" until installed). New test: check_engines27.py.
- Content limits: lip_sync and voice="original" both need speaker_consent; tests use invented characters only.

## 5.44.0 (2026-12-11)
The quality pass from the December research report (Media Gen pipeline best practices): per-model settings that
the official guides recommend and the templates left at their defaults. No new downloads, no YAML change.
- New polish.py, applied to every ComfyUI graph right before it is queued (and in the graph check):
  - Video VAEs (LTX-2.5, LTX-2.3, Wan 2.1 incl. InfiniteTalk) decode in bf16 through ComfyUI's VAEComputeDtype node;
    the picture VAEs keep the global --fp32-vae. The video VAEs were released in bf16; in fp32 their tiled decodes
    took about twice the VRAM and time. `VAE_VIDEO_DTYPE=default` turns it off.
  - SeedVR2 (upscale_image, upscale_video) colour correction "lab" instead of "none": the upscaled picture keeps the
    original's colours. `SEEDVR2_COLOR` = lab / wavelet / adain / none.
  - Empty-prompt guard: each in-graph prompt enhancer (Klein, Krea, Stable Audio, LTX-2.3's Gemma) that returns under
    20 characters falls back to the prompt as written instead of rendering an empty prompt. `PROMPT_GUARD=0` off.
  - Only nodes ComfyUI has are used (0.47.3 and 0.48.2 both have them), so an older ComfyUI never fails a job.
- Music captions in each model's own shape:
  - ACE-Step: BPM, key and time-signature words are taken out of the caption the model sees (they already go to its
    own inputs and fought the planner); "in 3/4" in the caption now sets time_signature.
  - MiniMax Music 3: the three-part caption from its docs (Global Metadata with BPM and key / Vocal Details /
    Arrangement), sorted phrase by phrase from a plain caption; a caption already written that way is kept.
  - YuE2: a short tag list of about 200 characters (long prose prompts drift).
- qwen_hq (Qwen-Image 2.1 base) renders at 35 steps instead of 25: Comfy's guide says hands settle by about 30 and
  25 -> 40 removes the "fizzle" in fine detail. `QWEN21_HQ_STEPS` (20-50) overrides.
- InfiniteTalk performances:
  - Colour anchoring: each window after the first is pulled back to the first window's colours (one CIELAB transform
    per window, small changes only) before its last frames seed the next window, so long runs no longer drift warm.
    `IT_COLOR_ANCHOR=0` off.
  - Vocal drive: for audio of 15 s or more (songs) the singer service splits off the vocals and wav2vec hears only
    the voice, so drums and bass no longer move the mouth on the beat; the original mix stays the soundtrack.
    `IT_VOCAL_STEM` = auto / on / off. Falls back to the full mix if the split fails.
- LTX-2.3 lip-sync drive audio (generate_video with audio, music-video performance shots): mono 24 kHz with peaks at
  about -4 dBFS, as the model was trained; the finished video still gets the original audio.
- Loudness of the game copies: songs -14 LUFS (streaming reference; -16 in the game library), background music
  -17 LUFS, speech -18 LUFS as before, true-peak ceiling -1 dBTP (was -1.5). `MUSIC_TARGET_LUFS`,
  `MUSIC_GAME_TARGET_LUFS`, `BGM_TARGET_LUFS`, `TRUE_PEAK_DB`.
- generate_bgm `loop`: a seamless game loop as well (loop_ogg, loop_flac), cut on a bar line near the asked length
  with an equal-power crossfade folded over the seam (uses bpm, 100 when not given).
- docs/HARDWARE_X299.md: what the move to the i9-10900X / quad-channel / PCIe 3.0 x8 board speeds up, what stays,
  and what to test after it. The int8 and scaled-fp8 files are not widened by --bf16-unet (checked in ComfyUI 0.48.2).
- New test: check_quality544.py.

## 5.43.0 (2026-12-11)
The December model refresh (project doc media-gen-model-refresh-2026-12): new engines from ComfyUI's own templates,
everything treated as private.
- generate_image `model`: "qwen" (Qwen-Image 2.1 Turbo, 8 steps), "qwen_hq" (Qwen-Image 2.1, 25 steps) and
  "ideogram" (Ideogram 4.6 Dev, readable lettering; refused with a clear message on ComfyUI older than 0.48).
- edit_image `model`: "qwen" / "qwen_hq" (Qwen-Image 2.1 Edit, up to 10 reference pictures) and "ideogram"
  (Ideogram 4.6 Edit with Snapback, which restores what the instruction did not change).
- Cut-outs (remove_background, transparent_background, icon sets, sprites) use BiRefNet v2 by themselves once its
  file is installed and ComfyUI is 0.48+; BiRefNet v1 otherwise.
- generate_music `engine`: "minimax" (MiniMax Music 3, up to 240 s) and "yue2" (YuE2 3B, up to 360 s), plus
  `cover_of` for YuE2 Music Cover (a new song on the melody of a given one).
- generate_video `engine="infinitetalk"`: a picture and an audio track become a singing or speaking performance of
  any length up to 10 minutes (Wan 2.1 14B + InfiniteTalk, 480p, 25 fps), in 81-frame windows that continue from the
  last 9 frames of the one before; each window is a child job, so a restart resumes after the last finished one.
- The model manager, the forms' "download the missing files" and the update check know the new files; the graph
  check covers the new graphs (Ideogram is marked "needs ComfyUI 0.48" until then).
- The free-VRAM step now also runs before tiled audio decodes (MiniMax Music 3).
- Tool descriptions no longer say "personal library only" for Breeze, LeVo and the parody tools (COMMERCIAL_LIMITS has
  been off by default: every model works in every library).
- ComfyUI 0.48.2: all 42 built-in graphs validate against it (docs/COMFYUI_UPGRADE_0482.md).
- New test: check_engines26.py (routing, graphs, inputs, requirements, and a dry run of the InfiniteTalk runner).

## 5.42.1 (2026-12-11)
From the Elephant's 5.41.6 kit build (its top hat 78 %, drawn at a third of the size the head fit gives it):
- A hat whose box size in the picture the head fit overrules is now fitted to the picture with the wide size range
  (0.4-3x), not the narrow one meant for a size already taken from the box (0.6-1.6x): the top hat could not shrink
  past 0.6x. Offline on the 5.41.6 files: 78 % -> 94 %. attach.py reports which size it used (rel_used).

## 5.42.0 (2026-12-11)
Build modes for 3D characters (the plan in media-gen-3d-build-modes-plan): a dependable good-enough model for the game
beta first, the separate-parts kit for a human to finish later.
- New `assembly` option on generate_3d_model (parts route). "merged", now the default: one model built from the clean
  full-body reference picture with every item on, and the other views drawn from that picture, so hats, held objects,
  bags and glasses are part of the mesh. No item removal, no separate props, no placement step: about 15-20 minutes
  and none of the placement failures. The plan, the reference picture, the pose checks of the views and the outline
  check of the model (rebuilt from the picture alone under 0.72) work as before.
- "kit": the 5.40-5.41 parts route as it was (body and each item as named parts, glb_body, glb_prop_*, parts_json and
  the placement report), for fine-tuning in Blender.
- "both": the kit, then the merged model from the same reference picture as `glb_merged` (a failure of the merged
  model leaves the kit complete).
- A job queued before 5.42.0 (no assembly in it) finishes as the kit it was asked as.
- Tests: merged and both (which pictures each draws from, what is built, the files); a job without assembly builds
  the kit.

## 5.41.7 (2026-12-11)
- Fix: the out-of-memory retry for a prop (5.41.5) asked for a 512 texture, which generate_3d_model refuses
  ("texture_size must be 1024, 2048 or 4096"), and that error failed the whole build (Capo's 5.41.6 build, on his
  candy sack). The retry keeps the prop's texture size, and any failure of it now leaves only that prop off.
- The parts-route test's stand-in now applies the tool's texture-size check (it failed on 5.41.6, passes now).

## 5.41.6 (2026-12-10)
From the Turtle's and the Weasel's 5.41.4 builds: the bucket ended at the turtle's head and the briefcase under the
weasel's belly, though both had been found in the picture (by their colours, inside the vision model's own boxes).
- An outline found by the item's own colours is no longer dropped on the vision model's word. It scored the bucket
  0/100 and the briefcase 50/100 where both sat as drawn, and the 5.41.3 rule (under 55 overrules the measurement)
  sent them back to the rule placement. The rule now holds only for outlines found without colour (Capo's 5.41.2
  smoke bomb on his sack's outline). A low score still turns the item or moves it nearer or further.
- A prop still floating after it is pushed along its attach normal moves toward the body's nearest point, at most 8 %
  of the body's height (the bucket, at the picture's place behind the shell rim, hung in the air).
- On the 5.41.4 files with the server's boxes and the same vision scores: the Turtle's four items as drawn (96-100 %,
  the bucket on the shell's rear rim), the briefcase at the weasel's side (96 %); the other test characters
  unchanged. New test: a colour-found outline kept on a low vision score.

## 5.41.5 (2026-12-10)
From Capo's 5.41.4 build (hat 100 %, vision 100; sunglasses 96 % on his eyes; his body right; but one smoke bomb
placed by the rules and the candy sack missing):
- A prop that runs the GPU out of memory is built again once with another seed (and a 512 texture), as the error
  advises: the candy sack ran out of memory on 5.41.2 and 5.41.4, at 512 detail already.
- A prop that still fails keeps its place in the picture: its own picture's colours claim the pixels near its attach
  points (and the mirrored ones from the front), so they are not taken for another item. With no boxes from the vision
  model this time, the sack's purple and pink candies were taken for a smoke bomb; claimed anywhere in the picture,
  the sack's browns took part of the hat.
- On Capo's 5.41.4 files: hat 100 %, sunglasses 96 % on his eyes, both smoke bombs small at the belt (95 %).
  The other test characters unchanged. New test (parts route): the out-of-memory retry, and the failed prop's
  picture and attach points passed to the placement check.

## 5.41.4 (2026-12-10)
From the Turtle's 5.41.2 build (bedroll, canteen and bucket found no outline; the canteen tiny, the bucket on the
far side), traced to boxes the vision model drew off the items. Shifted boxes on the same pictures blew the bedroll
up to the size of the shell: the boxes can't be what tells the items apart.
- Items are found in the picture by colour: each prop's own picture (the one it was built from) gives its colours,
  and each pixel where the pictures with and without the items differ goes to the item whose colours it matches.
  Touching outlines (the Turtle's bedroll, canteen and pouch; Capo's sack and smoke bomb) come apart, and a box drawn
  off its item no longer moves it. Items of the same colour (a black hat and black sunglasses, a smoke bomb on each
  hip) are told apart by outline and placement; eyewear only takes outlines near the face (a dark patch at Capo's
  hip took his sunglasses); the only item of its colour takes its biggest piece.
- The vision model is asked for the boxes with the picture labelled as the side it shows (a four-legged character's
  side picture was labelled "FRONT"); an item whose box holds no outline is matched like one without a box.
- Orientation: an outline whose height-to-width is off the picture's has its quarter, half and three-quarter turns
  tried, compared by shape with the centres laid on each other (the Turtle's bedroll lay across its shell, round end
  to the camera, where the picture has it lying along).
- On the test files: every item 95-100 % (the Gecko's sunglasses 90 %, on its eyes as drawn), the Turtle's four
  items as drawn even with every box shifted off its item. New tests: by colour with boxes off the items.

## 5.41.3 (2026-12-10)
From Capo's 5.41.2 build (hat 98 %, vision 100; but both smoke bombs grown to the size of his head, the sunglasses
too wide, an arm bent onto his chest):
- Items that failed to build keep their boxes: their pixels in the picture are not given to another item. Capo's
  sack ran the GPU out of memory, and its outline, touching a smoke bomb's, went to the bomb and grew it 3x.
- An item placed at two points (a smoke bomb on each hip) gets one box per placement from the vision model (it is asked
  for as many as there are), matched by distance; before, both used the first box.
- The vision model's score of 50 ("clearly misplaced") now overrules the measurement (the cut-off was "under 50").
- An item the rules already sized from its box in the picture is fitted within 0.6-1.6x of that size (else 0.4-3x).
- Eyewear with no outline of its own takes the picture's difference pixels at its height that no other item
  claims; the vision model's moves for eyewear are capped at "some" (Capo's wandered "a lot" up, left and down).
- The body is built again from the clean picture when it matches it under 0.72 (was 0.65): Capo's bent arm matched
  0.67, his good builds 0.86; good bodies on the test set are 0.74-0.92 (the Gecko 0.68 gets a second try).
- parts_json keeps the vision model's item boxes ("boxes"), to trace a placement.
- On Capo's 5.41.2 files: bombs back to hip size at the hips, sunglasses on his eyes, every item 96-98 %; the other
  seven test characters unchanged (96-100 %, the Gecko's sunglasses 90 %).
(5.41.2 installed; 5.41.3 replaces it.)

## 5.41.2 (2026-12-09)
From the 5.40.4 Weasel: its body came out short and stocky, nothing like its long clean picture (the same picture
the earlier build made a good weasel from).
- The parts route checks the body against the clean picture it was built from (outline match from that side).
  Shaped by all the drawn views at once, the 3D model sometimes makes a body none of them shows: the Weasel matched
  0.52, where good bodies on the test set match 0.68-0.92. Under 0.65 the body is built again from the clean picture
  alone (the other views still used for paint and proportions) and the better match is kept; the notes give both.
(5.41.1, sent and not installed, is included.)

## 5.41.1 (2026-12-09)
From Capo's 5.40.4 build (the rules put his sunglasses on his hat brim), checked with 5.41.0's placement:
- Outlines with no box from the vision model are matched to items one to one, by distance and size together; only
  small leftover pieces (one lens of a pair of glasses) join the nearest item. Matched by distance alone, the
  sunglasses (placed on the brim) took the hat's outline and the hat got none.
- Eyewear seen from the front: its outline is made symmetric about the face's middle before fitting (only one lens of
  Capo's thin round glasses showed in the picture difference, and the fit pulled the glasses to that eye).
- Both Capo builds now: hat 99-100 %, sunglasses 98-100 %, centred on his eyes at the drawn size.
(5.41.0, sent and not installed, is included.)

## 5.41.0 (2026-12-09)
Props are placed where the reference picture shows them, checked, and corrected (placefit.py). 5.40.x placed each prop
by rules for its kind that never looked at the picture, and every miss was a rule guessing wrong (Capo's chest-wide
sunglasses, the Turtle's bedroll standing on its dome and its satchel and bucket on the far side, the Weasel's
briefcase on its spine, the Hawk's goggles floating above its head).
- The target: each item's outline in reference picture A, where A (items on) and picture B (items taken off, drawn
  from A, so the two line up) differ; each outline goes to the item whose box the vision model found it in (or, with
  no box, the nearest item of a similar size; a left/right item looks on both sides).
- The body is laid onto picture B's outline, so the picture's pixels are places on the model. Each prop is moved
  and scaled until its outline in a render (the body hiding what it covers) sits on the picture's, then seated
  against the body (glasses by their lenses, so their side arms don't hold them off the face). The first correction
  also tries each prop turned a quarter, half and three quarters. An item drawn on the side the picture shows but
  planned for the far side, or (from the front) in the other hand or hip, is moved there.
- The local vision model compares a render of the model from the picture's side with picture A each try, and scores
  and corrects each item (nearer or further, turned; for an item with no outline, also its place and size). An item
  it scores under 50 while the measurement says it is right was fitted to the wrong outline: back to the rule
  placement and the vision model's corrections from there.
- Up to 5 tries; it stops when every item is at 95 % placement accuracy (within 5 % of the body's size of where the
  picture has it, within 10 % of its size) and the vision model scores it 90 or more. Each item keeps its best try.
  The notes and parts_json give each item's accuracy, vision score and tries.
- On seven earlier builds (King, Capo, Turtle, Weasel, Hawk, Vulture, Gecko; measurement only, no vision model):
  every prop 96-100 % after 2-3 tries except the Gecko's sunglasses (90 %, on its eyes as drawn); the rule placement
  had them at 0-93 %.
- New test: mcp/tests/check_placefit.py. (5.40.5, sent and not installed, is included.)

## 5.40.5 (2026-12-09)
From the first 5.40.4 build (the Bear): its body came out facing backwards. Its face was where the tail should be,
the sunglasses sat on its rump, and the front drawing's paint went on its back.
- Telling front from back: the turn after a build is checked against the drawings' outlines, averaged over the
  front, side and back drawings. A stocky body's front and back drawings have nearly the same outline, so they
  diluted the side drawing, the only one that tells nose from tail. The Bear's side outline matched 0.74 turned
  round against 0.63, but the average only 0.72 against 0.69, under the 0.05 needed. The side drawings alone now
  decide between the turn and the turn plus half a turn (0.05 margin), and the note says when a model was turned
  round. On the 19 earlier test builds, all facing correctly, none would be turned (the narrowest margin is the
  Turtle's, 0.03 the right way).
- New test: mcp/tests/check_facing.py.

## 5.40.4 (2026-12-09)
From the next 5.40.2 builds (Turtle: every prop separate and in place; Hawk: goggles on the forehead, wings spread;
Vulture: hat on, wings spread):
- The Elephant's build failed: its clean front view missed the stance check twice and was left out, and the body
  needs a front picture. The front is now kept (the second try) with a note.
- Birds: the body build redrew the clean front "with the wings spread" a second time (the clean picture already has
  them spread) and folded them in the redraw; the parts route now builds the body from its own pictures as drawn.
(5.40.3, sent and not installed, is included.)

## 5.40.3 (2026-12-09)
From the first four 5.40.2 builds (King: the best yet, crown on, big ringed tail, no invented backpack; Capo: tail
back, fedora right; Bear and Weasel clean bodies):
- The back view: the Bear's and the Weasel's came out as another side view and passed the check (it asked for the
  same character and stance only). The prompt now says "looking at its rump and tail, its face hidden", and the
  check asks whether each picture really shows that side.
- Eyewear built as a prop (Capo's sunglasses) is scaled to the face width at the eyes (it came out chest-wide from
  its drawn box) and seated on the face.
- Props are built at detail 512 (Capo's sack ran the GPU out of memory twice at 1024; 2000 triangles need no more).
- Bags, briefcases, satchels and pouches on a strap hang at a flank or hip unless the drawing shows them on the back
  (the Weasel's briefcase went on its spine).
- A long prop lying across a round back (the Turtle's bedroll) sinks 30% of its thickness into it instead of resting
  on the top of the dome.

## 5.40.2 (2026-12-09)
From Capo's 5.40.0 build (hat built and seated well; arms apart; but no tail, a dagger he doesn't carry, the sack and
bombs left off, no sunglasses, a greyed body picture):
- Taking items off: each try starts from the reference picture (chained edits greyed and blurred it four times
  over); a second try stresses what the first left; the better one is kept, then one targeted edit at most. An
  item that won't come off stays on the body and is not built a second time.
- A prop that won't draw on its own from the reference picture or the sheet is tried once more from a close-up crop
  of the reference picture (Capo's sack failed both).
- Eyewear glasses.py can't find in the reference picture (Capo's small sunglasses) is built as a prop and seated on
  the face, like the others.
- The same item twice (a smoke bomb on each hip) is drawn and built once and attached at both points.
- The body's description drops the taken-off items by any of their words ("black fedora hat" vs "black fedora"): the
  body's own check looked for the fedora and called the build bad.
(5.40.1, sent and not installed, is included.)

## 5.40.1 (2026-12-09)
From the first 5.40.0 builds on the GPU (Bear: clean pictures, glasses on the face, painted brows, "good"; King: a clean
body with the crown attached on his head):
- The item list is read from the character's own views, not the whole sheet: the King's sheet gave a backpack and a
  pipe from its other drawings, and a backpack was built and strapped to his back. Each listed item must also show
  in the reference picture, or it is left out.
- All the clean views shape the body together (they are drawn from one picture, so they agree): from front + back
  alone the King's tail came out thin and hidden behind the cape.
- The back view of a four-legged character is drawn "on all fours" (the Bear's was drawn standing upright and
  waving), and every drawn view is checked by the vision model for the same character in the same stance, drawn
  once more if not, and left out after a second miss.

## 5.40.0 (2026-12-09)
**The parts route: characters are built the way a game artist builds them.** Two days of rounds showed the same
cause behind most faults: the shape model was fed the sheet's drawings as they are (props on, views that disagree,
poses that hide limbs), and every prop was fused into one mesh with the body (doubled canteens and briefcases, Capo's
sack fused with his tail, lumpy glasses, ears growing out of a hat). PixelArtistry's low-poly character pipeline, and
the commercial ones, start from one clean modelling picture (full body, straight view, neutral A-pose, empty hands,
plain background, no props) and build each prop on its own. generate_3d_model with a sheet or views of a character
now does that by default (route "auto"/"parts"; route="single" for the old one-mesh build), as one job
(parts3d.py, workflow mesh3d_parts):
1. **Plan**: the vision model lists the items to build separately (hats, crowns, glasses, held objects, bags, pouches,
   canteens, bedrolls, bombs, weapons; clothing that hugs the body stays on) with where each attaches and what is
   underneath; the description's words when it can't.
2. **Reference picture** (FLUX Klein, from the whole sheet): the character once, front view in an A-pose (birds with
   wings spread; four legs: the left side, on all fours), white background, flat light, items on.
3. **Clean picture**: the items taken off that picture, checked by the vision model and taken off again one by one
   while any remain.
4. **The other views** of the clean body (front / left / back), drawn from the clean picture with the sheet as a
   reference, checked the same way.
5. **The body** is built from the clean views (TRELLIS.2, the 5.38-5.39 paint, eyes and checks).
6. **Each prop** is drawn alone ("keep only the X"), checked, and built as its own 2000-triangle model.
7. **Eyewear** (glasses, sunglasses, goggles, half-glasses, monocles) is built on the face by glasses.py from the
   reference picture.
8. **Assembly** (attach.py): attachment points found on the body (head top, face, neck, chest, back, back top, waist
   front/back/left/right, hands, flanks), each prop scaled from the reference picture, seated against the surface
   (no gap, not swallowed, hats above the eyes, held props hanging from the hand above the ground), one GLB with the
   body and each prop as separate named meshes; glb_body, glb_prop_*, parts_json (attachment points and parent
   bones), reference_png, body_png and the view pictures come with it.
Tested on the GPU before building: the clean-picture prompts on 9 sheets (the King, Hawk, Elephant, Weasel and Bear
come out clean; removal leftovers on Capo and the Turtle are what the checks and repeat removals are for), and the
King and Hawk bodies built from a clean front picture (the King's body clean from every side: arms apart for the rig,
gold trim all round the cape, no drumstick tail, clean eyes).
- glasses.build_eyewear(clean_body=True) builds a monocle too and deletes nothing on a body drawn without eyewear.
- attach.py casts rays without rtree or embree (not in the server image).
- A pipeline's own rebuild (a retry, the parts route's body) never takes the parts route itself.

## 5.39.1 (2026-12-08)
From the 5.39.0 builds (seed 20261208, each reviewed from 22 views): Bear B (dark lenses with the eyes faint, a
straight frame, black bridge; the best Bear yet), Elephant C close to B (one monocle, matte eyes), King C (half-
glasses rebuilt, sharp eyes from the front; the tail step did not act on the server though it rebuilds the same
file here), Capo D (shaping from the side drawing too changed nothing: not made a default).
- **Eyewear** (glasses.py): temple arms run back level along the head and stop at the ear (they ended in the air
  beside the neck); the old frame's corner stubs, lens sheet and slivers are deleted too, and the holes are closed in
  the fur colour beside them; the frame comes forward where the snout stood through a lens corner; half-moon reading
  glasses are thin silver wire half-moons with clear lenses (they were thick off-white hexagons).
- **Why a part step skipped is logged** for every build (eyes, eyewear, tail), to find why the King's tail was left.

## 5.39.0 (2026-12-08)
The parts the shape model keeps getting wrong are now rebuilt after the paint, each as a separate, conservative
step that leaves the model alone when it finds nothing clearly wrong (mesh3d._fix_parts, on the game model and its
Hi3D copy, before the 16-view review, which then sees the fixed model).
- **Eyes repainted from the front drawing** (eyes.py): each eye the drawing shows (white sclera ringed by darker
  paint, a dark iris) is found on the model's front view and its texels repainted sharp from the drawing, shifted
  at most 20% of an eye's width to where the model's eye is. Skipped behind dark lenses. On the King's builds the
  smeared, chrome-looking eyes become the drawn ones.
- **Eyewear rebuilt as clean geometry** (glasses.py): glasses, sunglasses and half-moon reading glasses seen in the
  front drawing are rebuilt as a thin frame, a lens sheet per lens (in the frame plane, showing the drawing's own
  lens: dark sunglasses keep the eyes faint behind them), a bridge on the snout and level temple arms along the
  side of the head; the model's own lumpy eyewear (thin pieces standing off the face in that footprint, and the old
  temple stubs) is deleted. Half-glasses need the words in the description ("half-moon glasses", "reading glasses").
  A monocle the model already has is kept as it is. Adds 240-460 triangles, removes 110-1200. When it builds
  lenses, the 5.38.5 lens caps are skipped.
- **A wrong tail rebuilt from the side drawing** (tailfix.py): a tail with a thin neck and a club the drawing does
  not have (the King's drumstick), lying on the ground where the drawing holds it clear, or swung to one side where
  the back drawing has it centred is cut off, its hole capped, and replaced by a tube swept along the drawn tail,
  its rings painted into a free strip of the colour map. It only acts when the old tail comes off cleanly and the
  drawn tail is no fatter than 1.8x the old one; a tuft the drawing shows, a tail fused to a prop (Capo's sack) or a
  tail that is merely a different outline is left alone (Capo, Weasel and Elephant checked: unchanged).
- **Triangle room for the parts**: the game model is decimated to game_faces less 5% (at most 1000) when it is
  textured, so the parts stay inside the budget (5.38.7's lens surfaces took the Bear to 21 300, over Roblox's
  20 000 MeshPart limit); a note says so if the parts still go over.
- **A one-sided part is not mirrored** (ultratex.fit_extras): a model whose outline is the same on both sides took
  the side drawing, mirrored, as the other flank's reference, which painted the Elephant's monocle onto both eyes.
  A one-sided part in the description (monocle, eye patch, satchel, briefcase, holster, sash, "left eye"...) now
  keeps the other flank on Hi3D's paint.

## 5.38.8 (2026-12-08)
From the 5.38.7 builds (same seed): the King's cape back is plain from every view (reviewed C for his tail,
half-glasses and eyes, unchanged); the Bear's eyes now show through his lenses (B), but the tint came out twice as
light as the drawing (RGB about 66,43,28 against 35,24,18: reading glasses, not sunglasses) with dark specks along
the lens edges.
- **Lens tint from the drawing**: the face texels the front view sees through each lens opening are darkened to the
  drawing's lens brightness (at most to 35% of their own), so the eyes show faintly through dark lenses as drawn.
- **No specks along the lens edge**: the lens points tucked under the rim took the frame's black; they now take the
  UV of the nearest point inside the opening.

## 5.38.7 (2026-12-08)
From the 5.38.6 builds (same seed). The Bear's rump ridge is gone (reviewed B: single mouth line, the white vest
chips and the ghost temple paint gone too); the King's cape logo was still there, as a different glyph.
- **The cape logo came from UltraTex, not the shape model's paint**: its view from the King's left, which looks at
  the cape back at a slant, invented it, and the hybrid kept UltraTex there. A side or back drawing's view is now
  trusted only where it looks at the surface squarely (facing band 0.4-0.75; the front keeps 0.15-0.5); the slanted
  rest takes the guided TRELLIS.2 paint. On the King's build the cape back is plain purple; the Bear is unchanged.
- **Lenses show the eyes** (cap_lenses): 5.38.6's flat lenses in one colour hid the eyes (the review's main fault
  on the Bear). A lens is now a surface set back inside the rim whose every point takes the UV of the face straight
  behind it, so it shows the tint and the eyes the paint put there; from the side it still closes the rim. The
  colour map is no longer changed for it.

## 5.38.6 (2026-12-08)
From the 5.38.5 test builds (Bear B, King C), a code audit of the 3D pipeline and a second pass over the workflows
and reports Victor shared (MostAadTech, PixelArtistry, visualbruno, the Hy3D 3.6 and Tripo reports, HairDeck).
- **Added drawings shape the model less** (mesh3d build graph): each drawing that shapes the model with the anchor
  counts half (ConditioningSetAreaStrength 0.5) and only over the first 60% of each stage's steps
  (ConditioningSetTimestepRange), where the parts are placed; the anchor alone gives the surface detail. The Bear
  built from three drawings got its width right (0.91 against 0.93 drawn) but a ridge across his rump, the back
  drawing's vest band. visualbruno's multi-view nodes likewise apply views per stage.
- **TRELLIS.2's own colour pass is guided by the picture**: 24 steps at cfg 2 (was 12 at cfg 1, which gives no
  guidance), as the MostAadTech texturing workflows. That pass paints every surface UltraTex has no drawing for; it
  invented the logo-like mark on the King's cape back.
- **Marks on surfaces no drawing sees are flattened** (hybrid_paint, _quiet_unseen_marks): a small, isolated patch
  of a slightly different colour, away from every surface a drawing saw, takes the median colour of the paint round
  it (two passes); trims, strong colour changes and patterns that run into the seen surface stay. On the King's cape
  back the mark is nearly gone; the Bears are unchanged.
- **Invented-detail repaint reaches more drawings** (drop_invented_detail): used down to an outline match of 0.6
  (the King's back drawing matches 0.69 because of his tail), and the Hi3D/TRELLIS.2 paint no longer has to be calm
  there (where no drawing reference reached, that paint is the one that invents). Patches it fills where that paint
  is busy too take the flat colour round them.
- **Drawing agreement fixes** (shape_view_check): the drawing that shows the extra part is the one left out (it was
  always the back), never the anchor; with "auto", a drawing with no partner to check against, or one that could
  not be compared, is left out too; "auto" no longer adds the other side drawing to a side anchor (as documented).
- **Lenses face the front** (cap_lenses): the triangles were wound backwards, so an engine that hides back faces
  (Roblox) would not show them; the lens colour block is 17 texels (stays put in the small mip levels).
- **Every painted copy is matte** (finish_mesh3d): glb_hi3d, glb_first_try and glb_retry kept the shape model's
  metal map (chrome eyes on the copies).
- **A cancelled build stops**: UltraTex no longer swallows the cancel, the build stops after the paint if it was
  cancelled, and ComfyUI's models are unloaded on a cancel.
- A retry build that its parent repaints with UltraTex no longer adds lenses first (they lost their colour);
  retries keep a three-quarter anchor picture given by the caller; object="all" passes shape_views, sampling,
  shape_resolution, method, keep_views, fix_views and image_view on to each object; the hybrid paint's mask for
  vertices no texel lands on uses the best of the drawing views, not the last one.
- Next, from the review of the shared material (not built yet): eyes as separate spheres, glasses / crown /
  tail built as separate parts, 12 UltraTex views (soles, top of the head), best of several structure seeds.

## 5.38.5 (2026-12-08)
From the 5.38.4 tests, each build reviewed from 22 views. Shaping from more than one drawing gave the best Bear yet
(grade B: no doubled parts, sharp eyes, the back and length right), and doubled the King's tail where his front
and back drawings disagree. More sampling steps bought little (the game mesh is cut to the same 20 000 faces), so
sampling stays "standard".
- **shape_views "auto" is the default**: for a side anchor (four legs) the front and back drawings also shape the
  model, for a front anchor (upright) the back drawing, each only when it agrees with its mirror partner. Front and
  back outlines, brought to one height and mirrored, must cover each other but for a thin rim (perspective); a thick
  patch of difference is a part only one of them shows (the King's tail beside him in front, straight down behind),
  and that drawing then only paints and checks the model (texproject.mirror_agreement / shape_view_check). Tuned on
  the 18 sheets with a back drawing: the Bear agrees (0.96), the King (0.80, a 12%-thick patch at his tail), Alpha,
  Elephant, Badger and Mole are left out. ["none"]: the anchor drawing alone. Named drawings are used even when
  they disagree; the notes say so. About one more model pass per drawing (the Bear: 35 minutes against 20).
- **The width/length correction skips an axis a drawing already shaped** (proportion_fix shaped=): it narrowed the
  three-drawing Bear to 0.81 width over height against 0.93 drawn.
- **Lenses for open glasses rims** (texproject.find_lenses / cap_lenses, after the paint, on glb and glb_hi3d): the
  shape model leaves a frame as an open wire loop, so the background showed through the rims and the lens tint was
  painted on the face behind. A lens opening is found from the front (a region much deeper than the loop of thin
  geometry round it, with the rim's inner walls); when the front drawing shows a solid, tinted lens there (dark and
  even), a flat lens is added inside the rim in the drawing's lens colour, through a small block of the colour map
  no triangle uses. See-through glasses (an eye behind a monocle, light reading glasses) are left open. Checked on
  every Bear and King build: the four Bears with sunglasses get two lenses each, no King build gets one.
- The "shape built from the X drawing alone" note is dropped when other drawings shape the model too.
- Not done: the ghost temple arm painted on the fur past a short geometric temple (the drawing's temple reaches the
  ear); telling it from a drawn brow is not reliable yet.

## 5.38.4 (2026-12-07)
Three options from PixelArtistry's TRELLIS.2 workflows (visualbruno's ComfyUI-Trellis2 pack), done with ComfyUI's own
nodes, so nothing new is installed. All off by default until they are compared on the GPU.
- **shape_views** (generate_3d_model, with TRELLIS.2 as the anchor model): more drawings shape the model together
  with the anchor, e.g. ["back"] for an upright character built from its front, so the side it cannot see (the
  King's tail, the back of his head) comes from a drawing instead of a guess. Each drawing is encoded with
  Trellis2Conditioning and the positives are joined with ConditioningCombine: at every step ComfyUI averages the
  model's prediction over them, as TRELLIS's own multi-image mode does, and every stage (structure, shape, upsample,
  texture) reads the joined conditioning. One more model pass per added drawing. "side" adds the side drawing,
  "all" every drawing. Unlike Pixal3D multi-view, TRELLIS.2 places nothing by camera, so whether disagreeing
  drawings still double a part is what the GPU test has to show.
- **sampling** "standard" (12 / 20 / 12 steps for structure, shape, full-resolution shape) or "high" (50 / 50 / 25,
  as the PixelArtistry high-quality workflow).
- **shape_resolution** 1024 (default) or 1536.
- Not taken over: the pack's own TRELLIS.2 refiner and its quad reconstruction (CuMesh) would need the pack, its
  compiled parts built for Python 3.12 / torch 2.14 / CUDA 13, the original TRELLIS.2-4B weights and gated DINOv3-L;
  held until the native options are measured.

## 5.38.3 (2026-12-07)
From the first builds on 5.38.2's defaults, each reviewed from 22 views. The Bear came out grade B (accept after
repaint; the first B): cocoa fur, both vest flanks right, clean eyes. The King grade C (from D): his tail is now one
piece with his body. What they showed, and the changes:
- **Width and length fix measured the trunk, not the box** (texproject.proportion_fix, _band_width): the median
  width of the middle rows of the outline (30-75% of the height), the model's against the drawing's from the same
  side. The box comparison narrowed the Bear by 9% (his splayed front paws make the box wide) and stretched the King
  by 29% front to back (his side drawing's box includes his tail), which also turned his round crown oval. Measured
  on the trunk: the Bear wants 1.08 back, the King 1.13 instead of 1.29.
- **Invented-detail repaint takes the colour round the patch** (drop_invented_detail): the drawing shows the surface
  plain, so the paint around the patch has its colour; Hi3D gives only the light and shade. It took Hi3D's colour,
  which was the vest's, and left a lilac smear on the Bear's shoulder. A patch where the drawing shows two parts
  meeting (an edge) is left alone.
- **Three-quarter anchor keeps the body plan** (Q3_PROMPT): the redraw for the four-legged Bear came back standing
  upright on two legs with arms, and the build followed it. The prompt now says four legs, body level as in the side
  drawing, never upright, no arms (or upright on two legs for a biped).

## 5.38.2 (2026-12-07)
From the rest of the first test round on the GPU (the Bear and the King, each built four ways and looked at from 22
views). Paint faults found in those builds, each reproduced and fixed on the real files:
- **White patches**: UltraTex's generated views follow the drawing's outline, not the mesh's. Where the mesh shows
  through a gap the drawing has (the Bear's far hind leg, seen between the near legs) it baked the picture's white
  background onto the model, with a dark outline round it. hybrid_paint now gives texels that are pure white where the
  Hi3D paint of the same point is clearly darker Hi3D's colour, with the rim around them; white paint over a surface
  Hi3D also has light is kept. The job note says how much was replaced.
- **Pale lines along texture seams** (9% of the border texels of every UV island were 25+ levels lighter than the
  surface beside them; 1.5% on the Hi3D paint the same mesh started with). Two causes, both ours: the gutters between
  islands were filled by a dilation, which carries the LIGHTEST neighbouring colour, and the 2x map was reduced with a
  Lanczos filter that mixes the gutter and the next island into each border texel. Now: texproject._fill_gutters gives
  every gutter texel its nearest island texel (hybrid paint, drawing paint, reduction); resize_colour_map reduces per
  island (each texel is the mean of its own island's texels only); texproject.mend_seams, run last, replaces a
  one-texel rim that differs from the surface two and three texels inside (where those two agree, so a drawn edge
  that runs on inwards is left alone).
- **Invented decoration on a surface a drawing shows plain** (a ridged, vent-like rectangle under the Bear's tail,
  which the built-in review also reported). texproject.drop_invented_detail draws the painted model, the Hi3D-painted
  model and each drawing that fits (outline match 0.75 or better) from the same side, and repaints a patch from Hi3D,
  in the tone of the paint around it, when the painted model is busy with fine edges there while the drawing (there
  and all around, so a small misregistration can't hide drawn detail) and the Hi3D paint are calm. Stripes the drawing
  has are kept; more than 8% of a view flagged means the drawing does not register and nothing is changed.
- **One flank crisp, the other smeared**: UltraTex had the side drawing for one flank only, so the other kept Hi3D's
  paint (the Bear's vest: charcoal with two sharp rivets on the left, blue-black with smeared studs on the right).
  When a model is the same on both sides (its outline from the front, the back and above matches its mirror image,
  0.93 or better; the Bear 0.996, the King 0.47 with his tail to one side), the side drawing, mirrored, is the
  reference for the other flank too (ultratex.fit_extras, _mirror_iou, _top_symmetry).
- Tests: mcp/tests/check_paint_cleanup.py (bleed, gutters, per-island reduction, seam rims, invented detail);
  check_ultratex_refs.py (the mirrored reference, and a lopsided model keeping Hi3D on the undrawn flank).

**Which shape model** (the Bear and the King, each built several ways; 22 views each):
- Pixal3D on one drawing + refiner (the 5.38.0 default): Bear narrow, 7 degrees askew, round glasses, one eye
  squashed (C, rebuild); King's tail a loose lump, back of the head jagged (D, rebuild).
- Pixal3D on one drawing, no refiner: the Bear's glasses right, 18 degrees askew; the King's face and monocle good, his
  tail joined, the back of his head still torn.
- TRELLIS.2 on one drawing + refiner: Bear straight (0 degrees), mirror-symmetric (0.99), the right width, four
  clean legs, matched eyes (high C, accept after repaint: colour, lens colour, the glasses' shape); King with an
  attached striped tail, a clean cape and head, a round crown with its handle, but both eyes broken into shards.
- Every drawing together (the old route, with 5.38.0's clean-up): the Bear came out with 6 legs again.
- TRELLIS.2 on one drawing, no refiner: the King's eyes, monocle, half-glasses and chain clean (the shards came from
  the refiner's relief on small glass parts), cape and head clean; but his tail is a lump of its own beside him (11%
  of the surface, 5% of his size clear of the body) with a stump under the cape, as on the first Pixal3D build. His
  front drawing shows the tail beside him, not where it joins.
- **anchor_model now defaults to "trellis2".**
- **A part that stands apart is found and rebuilt** (texproject.separate_parts, build_checks): a piece holding 2% or
  more of the surface whose surface comes no nearer than 1.5% of the model's size to the body is reported in the
  warning; at 5% or more the model is built once more from the OTHER drawing (the side when the front was the anchor,
  the front when the side was), which shows where the part joins, and the better build is kept (a separate part
  counts 3 in the score). A piece that pokes into the body counts as joined.
- clean_mesh="always": the watertight rebuild for refiner="none" too (off by default there: an unrefined shape is
  used as the shape model made it).
- The template rig on the TRELLIS.2 Bear, on the server: quadruped template, 20 bones, idle, walk, run, attack, hit
  and death, in about a minute; every clip rendered and looked at (legs alternate in the walk, it rears in the
  attack, falls on its side in the death, no torn skin).

**Queue**
- media_cancel_job cancels every step under a job at any depth (a 3D rebuild is a job with steps of its own, linked
  by "parent"; only one level was cancelled), a cancelled job can no longer go back to "running" from its own
  thread, and a build cancelled during its rebuild stops before the paint. Found when a cancelled test build went on
  to paint for five minutes with two jobs waiting behind it.

## 5.38.1 (2026-12-07)
From the first two 5.38.0 builds on the GPU (Bear from its side drawing, 24 min; King from his front drawing, 17 min),
each reviewed from 22 views. What 5.38.0 fixed held: no doubled parts, no invented decoration, no chrome, surface
roughness 0.01-0.03 (was about 0.3), nothing loose. What the review still found, and the changes:
- **Colour drift**: the Bear's cocoa-brown fur was painted bright orange (the same on its 5.37.0 build).
  texproject.match_drawing_colours pairs each texel a drawing sees head-on with the drawing's pixel there, groups the
  texture's colours, and shifts each group that maps to one drawing colour by the difference of the medians, over the
  whole texture. On the Bear: cocoa brown all round, the tan muzzle kept. Runs after the hybrid paint.
- **Standing askew**: a side drawing is rarely a pure profile, and the shape model poses the mesh to it exactly (the
  Bear stood 6 degrees off). texproject.symmetry_yaw finds the model's own mirror plane; side-anchored builds are
  turned onto it.
- **Width or length guessed**: the side-anchored Bear was a quarter too narrow. texproject.proportion_fix scales the
  direction the anchor does not show to the other drawings (width from the front and back drawings for a side anchor,
  length from the side drawing for a front anchor), within 0.85-1.3. transform_model applies any 3x3 to positions,
  normals and tangents.
- **anchor_view** ("auto", "front", "side", "three_quarter") on generate_3d_model. One drawing shows one side: from
  the side the face is guessed (the Bear's rectangular sunglasses came out round, one eye squashed against the rim);
  from the front the back is (the King's tail came out as a loose lump beside him, his front is right).
  "three_quarter": FLUX 3 Klein draws one three-quarter view from every drawing of the sheet (anchor_view_png), the
  shape is built from it, and the model's facing is found from the drawings' outlines (every 10 degrees, then finely,
  then the mirror plane). To be compared on the GPU before it becomes the default.

## 5.38.0 (2026-12-07)
The quality pass. The 27 character builds of the 5.37.0 rebuild batch were each reviewed from 22 views with eye
close-ups: none was clean (18 D, 7 C, 2 F; 20 to rebuild, 7 to repaint), 214 serious faults, three in four of them
involving the paint. Two audits (the pipeline against its 27 job records, and the meshes and materials) and two research
passes gave the causes; this version changes how a character is built. Nothing here has run on the GPU yet: the bench
replaces ComfyUI with a stand-in, so the new routes are to be proved on a small test set before any batch.

**Shape**
- **One anchor drawing decides the shape** (generate_3d_model shape_from="auto" | "anchor" | "views", anchor_model
  "pixal3d" | "trellis2"). A sheet's front, side and back are separate perspective renders that disagree (a tail in
  three places, a prop on the visible flank of the side view, mid-stride legs), and Pixal3D's multi-view rig averages
  them with no visibility test, so it built both versions: 11 of 25 builds had a doubled part (two tails, six legs, a
  briefcase on each flank). Characters are now built from one drawing with Pixal3D on one picture: the side for four
  legs, the front for upright bodies. The other drawings paint and check the model. A side-anchored model is turned to
  face forward, and the turn is checked against the drawings' outlines (texproject.rotate_y, orientation_scores).
  Props (sheet + object) keep the build from every view; shape_from="views" forces it.
- **Wings** (wings="auto" | "spread" | "as_drawn"): a bird drawn with folded wings was built with them fused to its
  back (5 of 6 birds), and no skeleton makes those flap. When a winged character's front shows the wings folded,
  FLUX 3 Klein redraws the front with both wings spread first; the sheet's "wings spread" drawing, when it has one, is
  a reference for the redraw (one wing in joint-plan colours is replaced by the mirror of the other,
  texproject.mirror_clean_half; a panel with two drawings is not used). The job says so when the redraw still shows
  them folded.
- **Clean game mesh** (clean_mesh, default true): 22 of 27 game models were not watertight, 23 self-intersected, and
  up to 41 % of a model's triangles sat buried where no view sees them. The refined mesh is now rebuilt as one
  watertight solid (Remesh Mesh, solid mode, crumbs dropped) before it is decimated; the bakes read the clean mesh.
- **refiner="none"**: the shape model's own 1024 shape goes straight to the game mesh. The refiners add fur and
  feather relief that 20 000 triangles cannot hold (the shard feathers); to be compared on the test set.
- **Sheet reading** (sheetviews): a row's labels are matched to its drawings as a set, one each (BS-CAPO's SIDE
  drawing was fed in as the BACK view); the cut no longer erases parts of the drawing that are close to the panel's
  grey (the elephant's back, the raccoon scout's torso) and keeps floor bands and neighbours out; a side drawn up to
  30 % taller is scaled, not left out, and the views left are framed again together; find_panels / frame_one read
  extra labelled panels; a doubtful back gets a "BACK UNSURE" note.

**Paint**
- **UltraTex paints colour only.** Its metallic/roughness pass painted fur, cloth and eye whites as metal (chrome
  eyes on at least ten models; 36 % of one texture metal). The pass is gone (and with it half the paint time), the
  material is set to non-metal (texproject.make_matte), and the dead occlusion slot is dropped.
- **The side and back drawings are references too.** UltraTex Conditioning's extra_views take the object seen from
  the other sides; each drawing is fitted to the model's silhouette from that side and goes in when it matches (and
  does not match better mirrored). With the front alone, UltraTex invented decoration on every side it was not shown.
  The hybrid keeps UltraTex wherever a drawing it was given sees the surface, Hi3D's colours elsewhere.
- **Eyes**: measured 35-60 texels across, seams through 5 of 8, two views blended into one eye on 3 of 8. The views
  are baked at twice the game map's size and reduced once after the hybrid; the bake's view weights went from cos^4 to
  cos^8 (the most head-on view decides a texel); the unwrap's seam padding went from 1 to 3 texels.
- repaint_3d_model "ultratex" blended the new paint with the old UltraTex paint (invented decoration carried back in);
  it now uses the build's real Hi3D copy. "hybrid" also sets the material to non-metal.

**Checks**
- **Check first, paint after.** The leg and surface checks and the one retry run before the paint; the two builds are
  compared unpainted and the kept one is painted. 14 of 27 first builds had been painted for nothing (4-6 GPU minutes
  each), and the notes described the discarded build.
- **Retries** start only for clearly too many legs, two or more too few, or a crumpled surface. The leg counter's
  warnings were wrong 4 times in 6 (wing claws, tails, fur shards) and each cost a 17-minute rebuild; a stub or one
  leg short is now a warning. Extra leg-like parts count as legs off (an eight-hoofed boar had scored 0), a vision
  "unsure" and every reported defect count, a tie keeps the first build, and a four-legged body is never rebuilt
  without its side drawing (that built a boar with two heads).
- **Strict review** (qa3d): the built-in review said "good" on 11 of 13 builds that were not. It now asks, per single
  item, whether there is one on each flank (left, right and a both-sides view together); checks the eyes on head
  close-ups from five views (count, size, height, extra eye-like marks, chrome, pupils, blur); asks each side and the
  back for decoration the drawings do not show; lets defect words in its own remarks decide the verdict; and is shown
  the 1024 px drawings, one per image. 11-13 questions per model (was 6). Tested with scripted answers only.

**Skeleton and motion**
- **rig_3d_model method="template"** (the default for animals; rig/rig_template.py, CPU, about a minute): one fixed
  skeleton per body type (quadruped, biped, bird, bat) fitted to the model from its shape, instead of UniRig's
  skeleton, which differs from model to model, has unnamed bones and often no wing or tail bones. Same bone names and
  hierarchy on every model of a type; skin weights measured through the solid model with limbs gated from each other;
  4 influences, an unweighted Root at the origin. It bakes a clip library per skeleton at 30 fps (idle, walk, run,
  attack, hit, death; birds and bats: idle, hop, flap, glide, takeoff, attack, death; feet planted with IK, the flap
  leading with the upper wing), every clip also as its own file for Roblox. body_type and clips are new parameters;
  the type is taken from the build's description when the model is a generate_3d_model job.
- The fit checks the model and warns when it cannot be animated: wings folded or fused (flagged on the Hawk, Vulture
  and Wedgie builds), the wrong number of legs (the Tortoise's six), legs touching, a mid-stride pose.
- On the 27 audited builds: rigs written for all 26 that load, 2.5-34 s each; clips looked at frame by frame on Bear,
  Frog, Rat, King, Bat and Crow. Not yet tried in Roblox Studio. Limits: no jaw bone, capes dragged by the limbs they
  touch, paired horns get ear bones, run is a trot.
- UniRig stays for skeleton="r15" and as method="unirig". animate_3d_model (video-driven, 18+ minutes a clip) is
  unchanged; the template clips replace it for the standard motions.

Tests: mcp/tests/check_shape_anchor.py, check_ultratex_refs.py, check_qa3d_strict.py, check_sheet_cut.py,
check_rig_template.py.

## 5.37.2 (2026-12-06)
- UltraTex builds no longer get the side and back drawings painted over them (added in 5.37.0). With the drawings
  placed slightly off the model they painted ghost parts: a second tail on the Bear's rump (its back drawing's tail
  sits lower than the model's), a cream horn patch beside the Bison's real horn. The hybrid paint (UltraTex front,
  Hi3D elsewhere) covers the sides instead. repaint_3d_model "ultratex" likewise; "drawings" still projects them.
  Builds without UltraTex keep the drawing paint as before. 5.37.1 was never installed; this includes it.

## 5.37.1 (2026-12-06)
- **Hybrid paint** (texproject.hybrid_paint): UltraTex paints from the front drawing only and invents decoration on the
  sides it doesn't see (the Badger's rebuild got armour panels, logos, bolts and a "1" plate on its flanks and back;
  the King's cape got gold swirls). Every UltraTex build now keeps UltraTex where the front sees the surface (facing
  0.15-0.5 smoothstep, front depth buffer, mask spread along the mesh and feathered in UV) and takes the Hi3D paint's
  colours elsewhere, tone-matched per colour cluster. About 1-2 s per model. On the Badger and King it removed the
  invented decoration and kept the clean front.
- **repaint_3d_model texture_model="hybrid"** (now the default; CPU, seconds): applies the same to a finished build
  from its own glb_hi3d, so builds made on 5.36-5.37.0 can be fixed without rebuilding.
- Test: mcp/tests/check_hybrid_paint.py.
- Over UltraTex, the side and back drawings now override (texproject.paint_from_views override=True: full blend from
  facing 0.25-0.45, no half strength where colours agree) and a missing left/right drawing is the other one mirrored,
  used only on its plain areas (mirror_missing=True). On the King it painted 16% of the surface (was about 10%); the
  invented gold dots on the back of the cape stay, because no drawing sees the back there.

## 5.37.0 (2026-12-06)
- **repaint_3d_model** (new): paint an existing generate_3d_model build again without rebuilding its shape.
  texture_model "ultratex" (GPU, about 4-6 min): UltraTex from the front drawing, then the side and back drawings
  projected over it; "drawings" (CPU, about a minute): the drawings only. The build's own drawings are used (a kept
  retry's redrawn side included); the result is a new .glb with glb_before, review_png (16 views) and angles_png.
- **Side and back drawings over UltraTex**: after UltraTex paints the game model from the front drawing, the side and
  back drawings are projected over it (mesh3d.paint_drawings), so what is drawn only from the side can come back. On
  the Gecko it painted 8% of the surface (left side, outline match 0.84); subtle patterns stay subtle.
- **Seated and crouched poses**: when the description says the character sits, crouches, squats, lies, kneels or is
  tucked up, fewer legs reaching the ground (and legs that stop above it) are accepted with a note instead of
  rebuilding (the Matriarch's leg retry turned a good seated build into a crumpled 3-legged one). More legs than
  expected still count.
- **Bison Chief sheet** (sheetviews): the turnaround's hooves stand just above the next row of panels, so the search
  for the back drawing ran into the panels, took their colour as the background and read the whole top row as one
  drawing (the side bison inside the back crop). _panel_edge() now stops the search at the panel row, and a caption
  at a drawing's corner (SIDE) finds its drawing. Boxes: front 325x344, side 526x344 (was missing), back 276x344
  (was 679x347). 83 sheets compared: only the Bison Chief changed. check_views drops a narrower back below 0.82 of
  the front (was 0.85), so the Bison Chief's back (0.85, narrower horns) is kept and the King's lump (0.74) still is not.
  Test: mcp/tests/check_sheet_bisonchief.py.
## 5.36.1 (2026-12-06)
- Graph check: on ComfyUI 0.42.0 the UltraTex paint graph showed as "won't run" (its nodes are missing there, and the
  older RenderMesh node has no 'world normal' mode). Like RelayVSR it now counts as "waiting for a newer ComfyUI"; the
  summary names which engines wait. The label no longer says non-commercial.

## 5.36.0 (2026-12-06)
- **Every model works in every library.** The game library is for proof-of-concept work (the release assets will be
  made by hand), so the licence refusals are off by default: Breeze TTS 2, LeVo 2 (generate_song_personal has a new
  `library` argument, default personal), UltraTex and animate_3d_model now run in the game library too. A job made
  with non-commercial weights in a commercial library keeps a `licence_note` in its record (job data and sidecar), so
  those files can be found later; it isn't shown in the chat report. `COMMERCIAL_LIMITS=on` on media-mcp brings the
  old refusals back. Tool descriptions and the console's library note say every model works in the game library.
- **UltraTex texture painting** (ultratex.py, new): generate_3d_model has `texture_model` ("auto" default,
  "ultratex", "hi3d") and `ultratex_variant` ("int8" default, "bf16"). UltraTex (built into ComfyUI 0.46+, FLUX.2
  Klein base 9B with the UltraTex LoRAs) frames the front drawing on the model's front outline, paints six views
  (albedo, then metal and roughness) and bakes them onto the game model. "auto" uses it when its six files (13 GB) are
  installed and ComfyUI has its nodes, else Hi3D's paint with a note saying why. The Hi3D-painted model is kept as
  `glb_hi3d` to compare; a poor outline match (under 0.55) is a warning; any failure keeps the Hi3D paint. Child,
  retry and multi-object builds inherit the choice. The models are listed under Models (requirements) and the graph
  check validates both UltraTex graphs.
- **ComfyUI 0.47.3 ready** (freevram.py, ComfyUI-MediaGen `MediaGenFreeVRAM` node): both earlier upgrade failures were
  VRAM, not system RAM (an LTX decode with 14.3-14.6 GB still held, a TRELLIS.2 shape decode with 10 GB held), so
  media-mcp now adds a free-VRAM step before every big decode when ComfyUI has the node. `--disable-dynamic-vram`
  stays (dynamic VRAM crashed driver 590.44). All 35 graphs pass ComfyUI's own validator on 0.42.0 and 0.47.3. Steps
  in docs/COMFYUI_UPGRADE_0473.md. Health shows `free_vram_before_decode`; `FREE_BEFORE_DECODE=0` turns it off.
- **Texture paint options** (texproject.py): `warp` (bends a drawing onto the model's outline near its edge),
  `drift_repaint` (recolours parts whose colour drifted, hidden sides too), `palette_snap` (pulls colours toward the
  drawing's palette) and diagonal / top views. Measured on 8 batch models they did not beat 5.35's paint (colour error
  flat or slightly worse on 5 of 8; a ghost of the Bison Chief's horns), so all three are off by default and kept for
  later. The outline fit is about 50x faster (3-6 s per model instead of 11-17 s).
- Test: mcp/tests/check_texproject.py, mcp/tests/check_freevram.py.

## 5.35.1 (2026-12-05)
From the live re-check of the brief's 46 batch builds through check_3d_model(review=true) on 5.34.0 (Strata vision):
of the first 30 redos 25 got a warning (some for the wrong reason) and 5 none (Bear, Bison, Bunny, Gecko, Skunk); of
3 passes, 2 got false alarms (the owl's ear tufts as "ears where the drawing has 0", the goose's second shoulder pad
"missing").
- A part the drawing counts as 0 (ears, tails, horns...) is no longer a problem when the model shows some: stylised or
  hidden parts read as 0 in drawings. Heads and faces still count.
- Fewer held or worn items than drawn (but not none) is no longer a problem: partial views hide them. Missing items
  (0) and extra items still are.
- Fewer ears seen than drawn (but not none) is no longer a problem either (Kettlebottom: "1 ears where the drawing has
  2").
- "Different from the drawing" counts only when it names a part or item from the list, not the whole object ("the
  cleaver may differ" made three passed props unsure).
- A second-face question for creatures: the front view and up to four views from behind, asked yes / no whether there
  is a second face (eyes, nose, mouth, beak) on the back, rump, tail, shell or pack. A "yes" is a problem ("a head or
  face at both ends?") with the view named. The per-group face count missed the skunk's second face.

## 5.35.0 (2026-12-05)
- **review_playthrough** (new; playthrough.py, pt_ingest.py, pt_issues.py, pt_evidence.py, pt_report.py): a recorded
  playthrough with spoken commentary becomes a bug and feedback report a coding agent can act on without the video.
  Built from Victor's prompt by four parallel agents (ingest, issues, evidence, report and review page) plus the
  server side; each part has its own test script in mcp/tests (no GPU, no network, ffmpeg-made videos at 30 fps,
  60 fps and variable frame rate).
  - Ingest: every stream probed (frame rates, variable frame rate, a damaged crash-safe MKV tail); with several audio
    tracks the one with most speech is the commentary and another the game sound (a mixed single track is said
    loudly, and speech away from marker words is marked unattributed). Audio read in 20-minute pieces (no ffmpeg call
    near its 1800 s limit), levelled, then faster-whisper with the glossary as prompt and hotwords, word confidence
    kept; the transcript is cached per audio, model and language. studio.transcribe_words gained initial_prompt,
    hotwords, model, keep_prob and audio_stream (old calls unchanged).
  - Issues: the text model groups and classifies the utterances (strict JSON, every field checked against the words
    that were said; anything invented is dropped) with marker words and 4 s grouping as the fallback; retractions
    ("scratch that"), spoken severity, filler stripped from said only (raw kept), repeats merged, "let me try that
    again" linked, timestamped notes merged, low-confidence stretches listed.
  - Evidence per issue, all within its window: motion curve at the native frame times, a burst (every_frame around
    the peak nearest the words, or even), repeated frames flagged, key frames away from black / frozen / blurry ones,
    a labelled filmstrip and a difference strip, a 720p clip with the commentary, a 0.25x slow-motion clip, OCR on the
    frames and a frame just after; the game track's loudness around the moment. About 4.5 s per issue at 1080p.
  - Not mentioned in the commentary (kept apart until accepted): black, frozen and loading stretches, hitches,
    failure-looking text (OCR every 5 s), loud peaks, clipping and silence on the game track; the 20 strongest.
  - Outputs: playthrough_report.md (session map, summary table, one section per issue with frames, their OCR and the
    labelled model description), issues.json (schema_version 1), tasks.md, session_timeline.md, transcript files,
    bundle.zip; the job notes carry the summary table and the start of the report.
  - Console: a "Playthroughs" page and a review page per job (edit type, severity, title, said, expected, observed,
    suggestion, area; delete, merge, split, retract; accept automatic findings; Save writes the files again and marks
    the report reviewed by the user; Re-analyse runs the later steps again with new settings, reusing the transcript).
  - Bench: a 75 s test recording (Game + Mic tracks, espeak commentary, a black stretch, a frozen stretch, a one-frame
    flash) gives the right tracks, 4 spoken issues plus the note line, the 3 unmentioned findings, and the burst
    around the flash; a re-run with reuse_job takes 33 s.
- **Long-job lane**: LONG_WORKFLOWS run in their own worker beside the GPU queue and the editing lane (a 90-minute
  playthrough doesn't hold up captions, edits or the finishing step of GPU jobs). CPU jobs have no job timeout; the
  per-call ffmpeg limit is respected by working in pieces.
- **Recordings folder**: RECORDINGS_DIR (read only) lets a long recording be used in place: media="recordings:<path>";
  list_recordings lists it. Off until the folder is mounted.
- Not in this version (as agreed): compare_to, chunked browser upload, webcam crop or blur, FPS-overlay reading, the
  console's audio-offset preview, picking another frame or trimming a clip on the review page.

## 5.34.0 (2026-12-05)
From update 4 of the Media_Gen Quality Brief (batch 1 finished: 9 of 46 built models pass; new issue MG-17 on prop
sheets; MG-10 widened to 8 sheets rejected at submit). Rebuild media-mcp only; includes 5.33.0 and 5.33.1 (neither
installed yet). Tested on the CPU against the studio's 70 reference sheets and on the bench with a stand-in vision
model; the vision questions are untested against the live vision model.
- **MG-17, cause found for all four props**: the views were read wrongly before building.
  - Censer: the FRONT, SIDE and BACK drawings stand close together, so the front's search took the front and half the
    side drawing as one picture (two lanterns), and the side was never found. A drawing that reaches over the next
    label's column is now cut half way to each neighbouring label; the censer gives three separate views.
  - Crossbow (bolt points left in the side drawing, used as the right side), Gadget Launcher (nozzle points right,
    used as the left side) and Warhammer (the side drawing looks straight at the wheel end, which is the front
    drawing's right end, i.e. the left end; used as the right side): the same wrong-side reading as MG-15, built
    front-to-back mirrored (a bolt at each end, 4 wheels; the nozzle mouth on the tank; a flat second wheel).
    check_facing now handles props too (a prop is a subject whose description names no legs, arms, tail, eyes,
    character...; or object= on a sheet): the vision model gets the front drawing and the side drawing and is asked
    which edge the object's front end points to, or, for a side drawing much narrower than the front (an end-on
    view), which end of the front drawing it shows. Asked twice; both answers must agree to change the side. Without
    the vision model the note says the side is a guess and which side_view to pass. (A colour-based fallback was
    tried and left out: right on 1 of 3.)
- **MG-16 Regulator's Reach** (only the shaft built): its drawings stand 85 % of the sheet's height above their labels
  and the search looked half the height up. A drawing that runs out of the search area is looked for again over the
  whole height on that side. This also gives the whole Taste-of-Heat Staff, Zinsu Blade and the Mage's staff.
- **Outline check (MG-17)**: a drawing whose outline matches the built model under 0.70 (measured by the paint step)
  is now a warning: "parts may be doubled, mirrored, merged or missing" (crossbow 0.63, Reach 0.37, Arcane Focus 0.55;
  passed props 0.91-0.97; no passed character under 0.73).
- **Counted props (MG-17)**: the vision review asks the drawing how many of each item it shows (a crossbow's two
  valve wheels) and expects that many on the model, not one.
- **MG-10 sheets rejected at submit**:
  - Five gear sheets with detail rows (Backyard Bruiser, Taste-of-Heat Staff, Zinsu Blade, Nature Shield, Paladin
    Shield): when every other object's title reads as a close-up of the same item (item views, details, grip, pose,
    equip, R15, the item's own name) the big top-row drawings are used, with a note naming the others. Sheets with
    really different objects (PRP-DEF walls and equipment, King props, Randy's shop and Randy) still ask for object=.
  - object= matches by shared words too: "ROVING RANDY (character row)" finds the row titled "ROVING".
  - Caged Ally now reads as one object (front, side, back); Baroness by 5.32.0's unlabelled grouping.
- Regression check of the view picker on all 70 reference sheets: boxes change on 15, all whole drawings now (the
  censer split, tall staffs and blades whole, the vest's front and side no longer overlap), the rest a few pixels.
- Known: the Bison Chief's back picture still holds its unlabelled side drawing; check_views leaves it out as too wide.

## 5.33.1 (2026-12-05)
- **check_3d_model(review=true)**: runs generate_3d_model's after-build checks on an existing model, without
  rebuilding it: legs traced from the ground, the surface, and the 16-view vision review against the drawing (review_png,
  verdict, warning). With a generate_3d_model job_id, that job's description, counts and views picture are used (or
  give drawing=, description=, expected_legs=, expected_parts=, other_ground_contacts=, qa_votes=); the note says which
  job and version were re-checked. Made to re-check the Quality Brief's 5.31.0 builds against the live vision model.

## 5.33.0 (2026-12-05)
From updates 2 and 3 of the Media_Gen Quality Brief (29 batch-1 models re-reviewed from 16 views: 3 pass, 26 redo,
1 out of memory; MG-14, MG-15, MG-16 new). Rebuild media-mcp only; no new models or packages. 5.32.0 was never
installed, so this one carries it too. Tested on the CPU against the 5.31.0 batch builds and sheets, and on the bench
with a stand-in vision model; the vision questions are untested against the live vision model.
- **MG-15 a head or face at both ends (cause found)**: which way the side drawing faces was read from the top third of
  its outline. A tall upright tail or a shell is the top third, so the head end was taken as the tail end, the side
  drawing was used as the wrong side, and the build grew a head at the back. On the studio's sheets this hit EN-SKUNK,
  EN-SQUIRREL, EN-TURTLE and BS-TORTOISE (all face left, all used as the right side); the other 33 character sheets
  are read the right way. Now:
  - the vision model is asked (twice) which picture edge the head points to, for every side drawing read from a sheet
    with side_view="auto"; when both answers agree and differ from the outline guess, the side is used the other way
    round, with a note;
  - the outline guess says when it is unsure (a high point at each end, or the highest part over the middle of the
    body); without the vision model the note says it is a guess and which side_view to pass;
  - a redrawn side view (fix_pose, fix_views) is compared with the original and its mirror image; one that came back
    turned round is mirrored back before building (tested on the skunk, bison, boar and bear redraws: real redraws
    overlap the original 82-95 %, their mirror images 27-69 %).
  - The vision review counts faces anywhere (the back, a tail tip, under a tail, the back of a shell); a creature is
    expected to have 1 head and 1 face.
- **MG-14 extra paws under the chest**: the vision review counts paws or hands held off the ground ("arms"); a
  creature on four legs is expected to have none unless expected_parts says so; the drawing is counted the same way
  for bipeds. The slice-based leg counter can't see paws folded against the belly (tried a thickness-based limb finder
  as well; it merges them with the front legs), so this rests on the vision review.
- **MG-16 props simplified or lost**: the drawing is asked for every item the character wears, holds, carries or sits
  on (up to 8); each is counted on the build, and the drawing is shown beside every group of views with the question
  what came out clearly different (reduced to a box, a piece missing, a pattern lost, a wrong colour, in the wrong
  place). Such changes make the verdict "unsure"; with qa_votes, a change both passes name makes it "bad".
- **Worn items**: items a description names (bow tie, monocle, goggles, glasses, hat, helmet, crown, scarf, bandana,
  cape, radio, backpack, whistle, mask, visor...) are counted one each (the elephant's monocle as 2 rings, the
  raccoon's 2 radios, the hawk's missing goggles). expected_parts takes "worn": [...] and "faces"; "arms" counts raised
  paws.
- **MG-08 surface check recalibrated**: the goose (passed) measured as crumpled. Only roughness decides now (over 0.32:
  hawk 0.35, vulture 0.38, tortoise shell 0.39; goose 0.30); a high thin-sheet share is reported, and named as a
  problem only with a crumpled surface (neat feather plates are thin sheets too).
- **Version in every result (MG-13)**: every job records the Media_Gen version it ran on ("5.32.0, run on 5.33.0" when
  queued before an update), shown in media_check_job ("Media_Gen version: ..."), media_list_jobs, the structured
  result (media_gen_version) and each file's .json sidecar.
- **Checked on the 5.31.0 builds of update 2 with 5.32.0's leg counter (also in this package)**: the Gecko's first
  build counts 4 (5.31.0 said 7 and rebuilt it needlessly), the Goose 2 (was "1 foot + 1 other"), the EN-Rhino's 6
  legs, the Rat's extra paw on the ground, the Raccoon Scout's stub; the Elephant has a fifth leg in the middle of its
  right side (5 soles from below), which it flags. The Frog's raised hands are left to the vision review. The surface
  check flags the Hawk and no longer the Goose.

## 5.32.0 (2026-12-05)
From the Media_Gen Quality Brief (five test rounds plus the first 17 models of batch 1, each reviewed from 16 views:
6 pass, 10 redo, 1 out of memory; the vision check said "good" on 6 of the 10 redos). Rebuild media-mcp only (new
files qa3d.py, partcheck.py, geomcheck.py). No new models or packages. Built by four parallel agents and checked on
the batch-1 models on the CPU; the vision parts are untested against the live vision model.
- **MG-02 legs and feet**: legs are traced from the ground up through horizontal slices (legs.count_legs), paired
  left/right, a column much wider than a leg split into lobes; a leg ending over 3.5 % of the height above the
  ground is a stub; tails, sacks, hems and wing tips are counted apart as other ground contacts. More AND fewer legs
  than expected, stubs and spare leg-like parts are problems. On 22 batch models it gives the right verdict on 21
  (Rhino 6, Tortoise 6, Boar 3 reaching + 1 stub, the round-4 wolves; Alpha's shard fur still hides a leg).
- **MG-08 crumpled surfaces**: geomcheck.surface_quality (fold-edge share, thin-sheet share) flags the Vulture and
  the Tortoise; the Alpha's closed shard fur measures smoother than the Bison Chief's cloth, so it is left to the
  vision review.
- **MG-03 retries**: any failed check (legs wrong, a stub, a crumpled surface) starts one rebuild: the side redrawn
  in a neutral pose / redrawn again / left out for legs, the other refiner for a crumpled surface, another seed for
  one picture. Every check runs again on both builds (legs, surface, and the 16-view vision review when the vision
  model is ready); the build with fewer problems is kept, the other is glb_first_try / glb_retry, and the note gives
  both results.
- **MG-05 counting words**: expected_legs counts real legs only; new other_ground_contacts (wing tips, a tail tip, a
  cape hem). Counts and ground-contact wording ("(the wing tips rest on the ground, so four ground contacts)") are
  taken out of every text the picture models get (turnaround, fix_views, redraws) and only feed the checks.
- **MG-06 vision review** (qa3d.py, mesh_tools.review_renders): 16 views at 768 px framed tight (the model fills
  about 88 % of each tile): 8 turns, 4 low under-belly, top, bottom, 2 at ground level -> review_png; 12-15 s on the
  CPU. The vision model gets 4 tiles at a time at full size plus the drawing, with per-part counting questions
  (heads, tails, legs reaching the ground, stubs, horns, wings, ears, held items), the same questions for the
  drawing, and must name the view for each part. Verdict good / unsure (views disagree, a part not visible) / bad
  with the views that show each problem; qa_votes=true asks twice with other groupings and keeps problems seen both
  times. Hole reports on a closed model are left out. Every batch-1 defect in the brief is clearly visible in at
  least one 768 px tile (Alpha's plume, King's 2 tails, Bison's hump horns, the Crow's second glass, the Bat's
  wing-tip feet, Rhino/Tortoise 6 legs, the Boar's stub).
- **MG-04 duplicated parts**:
  - expected_parts ({"tails": 1, "horns": 2, "heads": 1, "wings": 0, "held_props": [...]}, else read from the
    description) is checked on the model by the review.
  - part_check (partcheck.py, default on): before building, the vision model places the named parts in each drawing
    as boxes, and code checks them against the outlines: a part seen past the body (Bison: horns beside the hump from
    behind -> the back drawing is left out; Alpha, King: a tail beside the body in front -> the front is redrawn with
    it hidden), a part on the wrong side (Crow: the glass drawn over the belly in the left view -> redrawn without
    it), or more copies than expected (-> redrawn). With recorded boxes it flags those four and none of Bear,
    Badger, Bunny, Owl, Wedgie (also with the boxes moved +-5 % at random).
- **MG-07 paint**: projection only onto faces turned within 60 degrees of a view that pass the depth test, 8 px
  inside the outline; views with outline match 0.70-0.80 paint only where model and drawing agree locally; colour
  differences in Lab with a hue check; where the drawing is plain and the model's texture busy, the drawing wins and
  the relief there is flattened (a print copied from the other side goes). Drifting part colours are reported. Found:
  the King's crown is mostly silver in concept-v2 (the model matches it); the Capo's striped sack comes from the
  texture model (not paint; his views fit at 0.73-0.76); the Wedgie's cap is cut off in the framed front; Gus's
  whistle on the back is geometry; the Bison Chief's single-view route has no paint step.
- **MG-09 out of GPU memory**: every 3D job unloads what other jobs left on the GPU and waits for the memory before
  it starts; a job that runs out of memory is freed and run once more. (The shape step can't go below 1024.)
- **MG-10 unlabelled sheets**: when no view label is found, the big drawings are grouped by row, size and colour;
  the best-mirrored pair is front and back (front = the one with a face), the rest the side; object= picks a group.
  BS-BARONESS: front, left, back. The 11 labelled batch-1 sheets read exactly as before.
- **MG-13**: file links use the host the client called (Host / X-Forwarded-Host; only hosts in ALLOWED_HOSTS when
  that is set; URLS_FROM_REQUEST=false turns it off), and those links are accepted back as references. 3D estimates
  come from the last finished jobs of the same kind on the server ("about 6-18 minutes (measured on the last N
  jobs ...)"), with the old fixed text until there are 3.
- MG-12 (lathe, extrude) is in 5.31.1.

## 5.31.1 (2026-12-05)
From round 5 on 5.31.0 (wolves, King, mirror and warhammer good; the oil cauldron failed with method="lathe"; the
extruded gate one flat slab; two vision-check false alarms). Rebuild media-mcp only. No new models.
- **`method="lathe"` (oil cauldron)**:
  - The round body is one continuous closed shape: it is found by colour and followed down its drawn outline from
    the rim (the stand, front plate and wood had joined it through thin shadow lines, which made the stacked
    discs); where the stand hides the outline it is filled in from the rows around and smoothed; the foot is closed
    where the front plate hides it. Heaped oil comes back as a low dome on the lid inside a rim lip.
  - The wall a device is drawn in (stone pillars at the edges, wall tops, the back panel) is found and left out of
    every view, with a note, so the sheet works directly. On the round-5 views it removes
    47-64 % of the drawing; on redrawn views without a wall, nothing.
  - The stand has real depth: uprights and pivots 0.3 of the pot's width, a front plate set in front of the pot or
    as a base under it, thin parts kept thin; no slab through the pot. Stand sides show the drawing's edge detail.
  - Cauldron from the sheet: 4,304 triangles, closed, CPU about 2 s.
- **`method="extrude"` (gate)**: posts at the ends (a long straight inner edge, at least as tall as the middle) get
  the side drawing's thickness, the part between them 0.45 of it (gate: posts 0.31, doors 0.14). Tops, bottoms and
  hidden sides show the drawing's detail folded across their depth instead of one stretched row. The mirror is
  unchanged.
- **`fix_views` with `method="extrude"` or `"lathe"`**: the views are redrawn first (e.g. a wall removed, a tipped
  side set upright), then the prop is built from the redrawn ones in the same job.
- Fixed: `fix_views` with `"all"` plus a per-view change crashed when the job also passed internal options
  ("dictionary update sequence element") - a loop variable shadowed them.
- **Vision check false alarms**:
  - It is told to compare each side of the model with the drawing of that side (the mirror's wooden back is right
    when the back drawing shows wood), and that a handle end, a base or an underside seen from below is not a hole.
  - "Hole", "gap" or "torn" reports are checked against the model's open edges and left out, with a note, when the
    model is closed there. The round-5 hammer, mirror, King, wolf and cauldron are closed (0.0); the round-4 torn
    gate (1.87) and hollow cauldron (1.25) are open, so those reports would stay.

## 5.31.0 (2026-12-05)
From the round-4 ten-angle review on 5.29.1 (wolf 8 legs in every variant; the side-drawing turnaround grew a second
head; mirror and oil cauldron failed; gate posts crumpled), chat-test round 18 (comics and films) and the router's
5.29 compatibility check. Includes 5.30.0. Rebuild media-mcp only (new files legs.py and lathe.py). No new models.
- **Extra legs (round 4: 8 paws on every wolf)**:
  - The cause is the drawings: the sheet's side view is mid-stride (four separate paws on the ground) while the front
    stands square (two), and the multi-view model keeps legs for both, 4 x 2 = 8.
  - Before building, the side drawing's paws on the ground are counted against the front's (legs.py). When the side
    shows 3 or more and more than the front, it is redrawn in a neutral stance first (legs straight under the body,
    front pair together, hind pair together) with a note. It fires on the wolf sheet, the wolf crops and the side
    crop, and not on Gus, the King, the mirror, the gate or a neutral wolf set. `fix_pose=false` turns it off.
  - After building, the game model's feet are counted from below at four heights (a lifted paw still counts; tails,
    hems and lumps on the centre line don't). On the round-4 models: wolves 8, 7 and 7, the turnaround wolf 6, Gus 2,
    King 2 (plus his tail and the lump), the hammer 1.
  - More feet than expected (from `description`, `expected_legs`, or the side drawing's count) by more than one
    starts one automatic rebuild: the side redrawn in a neutral stance, or redrawn again (a real drawing is never
    dropped), or left out. The model nearer the expected count is kept and the other is saved as glb_first_try /
    glb_retry. `leg_retry=false` turns it off. The estimate says the rebuild can double the time.
- **Drawing check (round 4: the side-crop turnaround was built from two drawn views only and grew a second head)**:
  - Separate pictures (views= and one-picture turnarounds) are scaled to the front's height first, and the side
    height test runs on sheets only: separate pictures share no scale, which is what dropped the real side.
  - **`image_view`** (front, left, right, back or auto): a one-picture turnaround uses your picture as the view it
    shows and Klein draws only the others; auto asks the vision model, else front. A side picture also gets the
    stance check.
  - A sheet turnaround keeps the real front and draws only the side and back.
  - Drawn views are checked against the real drawing before building; one that disagrees is drawn once more ("match
    the first image") instead of the real one being left out. `keep_views` protects any view from check_views.
  - The mirror's back is no longer left out (5.30.0); a rigid prop's back is only left out when drawn in perspective.
- **`method="extrude"` for props with separate parts (the mirror)**: each part of the front outline gets its own
  depth: the main part the side drawing's thickness (measured above a stand drawn behind it, which becomes a strut),
  compact parts boxes as deep as they are wide. A thin ground strip or drawn shadow line no longer joins parts. Back
  faces show the back drawing straightened onto the main part. Mirror: a 0.07-thick frame with brown wood behind,
  two crate planters, the strut; 332 triangles. Gate: clean straight posts from the sheet and from crops.
- **`method="lathe"` (new) for round props with a stand (the oil cauldron)**: the round body is turned from the front
  outline (closed, with a lid where the contents show over the rim), the stand and fittings extruded, coloured from
  the front and back drawings. Oil cauldron from the redrawn views: one closed pot with an oil lid on its blue stand,
  4,896 triangles, about 2 seconds on the CPU. Draw it without its wall first (a fix_views job), then pass the
  redrawn views as views=. Known: oil heaped above the rim is lost; the front plate becomes a solid block.
- **Comics, twice-drawn characters (round 18: 6 of 8 panels kept an extra)**:
  - A character the scene gives a big action (diving, flying, swooping, lunging, hanging, running, walking away) is
    asked for once, doing that, with no second copy sitting, standing or watching; in the cast line its action
    replaces its place among the others (a place plus an action drew it twice). The scene rewrite says the same.
  - The crop and the third drawing now run on every panel that still has an extra after the paint-out: refused,
    partial or with no box from the cast check (take 2 panel 2 had no third drawing).
  - The note lists each step and why it didn't remove the extra: "not painted out: ...; not cropped: cropping it
    off would cut into the Fox's head; a third drawing had it too". A crop may shave 12 % of a kept head's loose
    box.
- **Comics, blank balloons (round 18 take 2 panel 3)**:
  - The style's lettering words ("clearly lettered speech bubbles") are left out of the picture prompts and the
    character references, with a note: the page letters the bubbles.
  - The picture prompts ran 1,900-2,700 characters and were cut at 1,800, which dropped "no word balloons" and the
    no-text line from every panel. They are now shortened to fit (composition line, then the looks of characters
    with a reference picture, the style, the scene last), and the no-text wording ("no speech bubbles or word
    balloons, not even empty ones") is always kept.
  - Empty balloons are found before lettering (a pale, flat, unmarked, oval shape with an inked outline) and redrawn
    or painted out like drawn words. On the round 15-18 panels and keyframes it finds the two in f02da5dd360f panel
    3 and nothing in the other 17.
- **Films, a second character in a shot (round 18 shot 7)**:
  - Keyframes are checked against the characters on screen only. The Narrator was in the shot's cast, so the check
    expected him and turned down every fix for the second fox, which was already in the keyframe.
  - The keyframe prompt asks for the shot's first moment only ("opens the tin ... and walks away" drew the fox
    holding the tin and walking off).
  - Each clip's cast is counted on a late frame (vision model); a character drawn twice gets one remake, the take
    with fewer is kept, and the note says what happened.
  - A shot with one character on screen says "only one fox in the whole shot" in the clip prompt.
- **Tails (round 18)**:
  - An extra copy that stays in the picture counts as a character: a tail must not end in it or run across it.
  - A tail across another character's body for more than a short stretch, or ending short of its own speaker's
    head, is bad too; thought circles are judged the same way.
  - A bubble with no free place is tried again wrapped narrower (the hedgehog's thought in take 2 panel 4 now moves
    off the extra bat).
  - Each re-check is logged (which tail failed, why, whether it moved, what was left), and tails that still cross an
    extra copy or a body get their own note.
- **Smaller items (round 18)**:
  - Comic time estimate: panels whose cast flies, dives or lunges add 5 minutes each, and the estimate says "longer
    if panels are redrawn: about 5 more minutes each" (round 18's pages now get about 15-56 minutes; they took 47-49).
  - Voice lines are levelled by loudness (EBU R128, -20 LUFS) instead of mean volume, with a limiter when the peak
    would stop a line short; the three round-18 Narrator lines come out at -20.0 LUFS (were a 2.1 LU spread).
  - script.txt is written from the final plan: one block per shot with its scene, and its line under it.
- **Router findings (5.29 compatibility check)**:
  - The structured result now has `eta` (seconds) and `eta_text` while a job is queued or running.
  - The STOP line says "check again in about 5 minutes (after HH:MM UTC)".
  - File mimes: .ass/.ssa text/x-ssa, .srt application/x-subrip, .vtt text/vtt (and glb, lua, json, md, txt).
  - `media_list_jobs(before=...)` pages back by job id or time, and the reply says how to get older jobs.

## 5.30.0 (2026-12-05)
From the round-4 ten-angle review (wolf extra legs and a forked tail tip; gate crumpled posts and plain back; King
lump behind a foot; mirror back wrong) and a research pass on preparing multi-view input. The research found that
Pixal3D multi-view averages each voxel's features over the views with no visibility test (in ComfyUI 0.47 too), so
drawings that disagree (a mid-stride side view, a tail at a different angle, a perspective back) make chimeras:
the fix is upstream, in the drawings. Includes 5.29.1. Rebuild media-mcp (new Python packages: shapely,
mapbox_earcut). No new models.
- **`method="extrude"` for flat props** (gates, walls, doors, fences, signs, panels; new module flatprop.py):
  - The front drawing's outline (with its holes) is extruded to the thickness the side drawing shows; all views
    share one scale after framing.
  - The front faces show the front drawing; the back faces show the back drawing, straightened onto the front's
    outline when it is drawn in perspective (four-corner warp); the side faces show the side drawing.
  - The outline matches the drawing by construction, with no crumpled thin parts: the tier-2 gate came out at 316
    triangles in about 30 seconds on the CPU.
  - Not for props whose parts stand apart (the mirror's planters merge into the slab) or rounded objects.
- **Turnaround from a sheet** (`turnaround=true` with sheet or views): FLUX 3 Klein redraws front, left and back as
  one consistent set, with all the drawings as references (up to 4). Characters are drawn in a neutral standing
  pose: legs straight under the body, the tail straight back. Props are drawn upright and at rest. The same number
  of tails, ears, horns, wings and limbs is kept. The model is then built from the redrawn set.
- **`description`**: one line saying what the subject is and how many legs and tails it has. It goes into the
  redraw prompts (turnaround, fix_views) and the checks. The 3D models read pictures only.
- **`fix_views` "all" plus per-view changes**, e.g. `{"all": "remove the stone pillars", "side": "show it upright,
  not tipped"}`. Redraws no longer pass through the prompt rewriter (`enhance_prompt=false`), so the exact wording
  reaches Klein.
- **check_views rules from round 4**:
  - A character's back drawing over 15 % narrower than the front is left out: the King's tail is drawn at his side
    in front and centred behind, which made the lump.
  - The rule for props is now a perspective test (the back's top edge slopes over 3 % while the front's is level):
    it catches the gate's three-quarter back.
  - It no longer drops the mirror's back drawing just because that drawing leaves out the planters.
  - Measured on 12 sheets: only the wolf back, the King back, the cauldron's tipped side and the gate back are left
    out.
- **10-angle sheet on every 3D job** (`angles_png`): 8 turns every 45 degrees, plus top and bottom, from the same
  viewer as the turntable. `preview_3d_model` returns it too.
- **Ground contacts**: every game model reports how many separate places it stands on (a geometric count of the
  lowest 6 % of its height seen from above). With a description that says N legs, more than N+1 contacts becomes a
  WARNING (likely extra legs or a lump).
- **Vision check** (`qa`, when the vision model is ready): counts heads, tails, legs, arms and wings in the drawings
  and in the 10 renders, plus problems seen. It is advisory only: research shows vision models miscount legs badly.
  The expected counts are never put in the prompt.
- **`mv_fov`** (experiment): the multi-view camera's field of view, default 20. The drawings are orthographic; at 20
  degrees near and far parts project about 15 % off, and about 8 makes the cameras nearly flat.

## 5.29.1 (2026-12-04)
Fixes from the 5.29.0 retest (round 3: Gus, warhammer, mirror and the wolf without its back drawing good; the full
wolf sheet still two tail ends; King's crown silver and blotchier; the tier-2 gate and the oil cauldron failed).
Rebuild media-mcp only.
- **`check_views` (default on)**: before a sheet or multi-view model is built, drawings that disagree with the
  front are left out, with a note saying why and how to keep them (check_views=false, or fix_views to redraw them):
  - the back drawing is over 12 % wider than the front for its height (a tail or cape swung to one side in the back
    drawing only): the full wolf sheet's back is 26 % wider, which is what made its second tail end;
  - a side drawing's height differs from the front's by over 12 % (drawn tipped, opened or in another pose): the
    oil cauldron's pouring side view is 15 % taller;
  - for one object of a sheet of several props, a back whose outline doesn't mirror the front's (IoU under 0.80):
    the tier-2 gate's "back" is a perspective three-quarter drawing (0.70), and it caused the torn patches and
    shards.
  Measured on 12 sheets (bosses, heroes, NPCs, enemies, props): only those three views are left out; every other
  sheet keeps all its drawings.
- **`turnaround` for one picture**: FLUX 3 Klein first draws the subject from the front, its left side and behind,
  "keeping the same number of tails, ears, horns, wings and limbs: a single tail stays one single tail". The model
  is then built from those three views (Pixal3D multi-view) instead of a back guessed from one picture, which is
  where the fox's second tail came from. The drawn views come back as front_view_png, left_view_png and
  back_view_png. create_character_sheet's view prompt has the same one-tail rule.
- **paint_views**:
  - A drawing's background colour is never painted. The King's thin crown spikes picked up the sheet's grey
    background where model and drawing were a few pixels apart, which made the crown silver.
  - It now stays 8 px inside each drawing's outline (was 4).
  - Where the drawing and the model's own colours already agree, the drawing is blended at half strength, so the
    model's detail stays and fur and capes are less blotchy. Where they differ (a face on the back of a head, a grey
    panel drawn wood) it still replaces them; this is decided on a blurred difference map, by regions.
  - Checked on the synthetic duck: the grey texture comes back from the views, and a correct texture stays almost
    unchanged.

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
