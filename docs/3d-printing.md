# 3D printing with up to four filaments (5.70.0)

`create_3d_print`, `edit_3d_print` and `check_3d_print` make projects for a Snapmaker U1: four filaments, 270 x 270 x 270 mm. This page says how
they work, where the limits come from, and what is not known yet.

## How it works

1. **Two ways to the shape.** Signs, tags, stands, boxes and logos are built from exact parts. Characters, animals and objects are drawn in plain
   colours, built with `generate_3d_model`, and made solid.
2. **The language model writes a design, never code.** The design is a list of parts in JSON (`printshape.py`). It is checked, built with
   manifold3d, and drawn from ten sides for the vision model to look at. A design that cannot be built goes back with the reason.
3. **Words are always the font's own outlines.** A picture or mesh model does not spell reliably at this size. The words asked for are compared
   letter for letter with the words in the design.
4. **Colours.** Each part has one filament. The surface of a figure is matched to the filaments by how colours look (CIELAB, lightness counting
   less, so that shadows in a texture do not become black patches), smoothed, and specks too small for the nozzle are joined to their surroundings.
5. **Measured before slicing** (`printcheck.py`): size, loose pieces, contact with the plate, balance, overhangs, thin walls, colours that barely show.
6. **Sliced as a test** by Snapmaker Orca in the `slicer` container: print time, filament per colour, prime tower, supports, filament changes. The
   same step puts the printer's own settings into the .3mf.
7. **Supports are checked in the sliced file.** See below.
8. **The vision model looks twice**: at the design from ten sides (it can correct it, twice at most, and only when the correction measures no worse), and at
   the finished print with its supports beside the user's own picture. It is the model under Settings, Language model: the local one, or what
   Foundry-Router serves. The notes name it. When it sees something without a support the print is sliced again; anything else is a warning with the words
   for `edit_3d_print`. Without a model that sees pictures the notes say that nobody looked.
9. **Inspected before it is handed over** (`printreview.py`, 5.70.0). Holes that go right through a sculpture and are narrower than 2.5 mm are found on the solid
   and closed. Then the vision model goes through 20 large pictures (16 sides, upper and lower half of front and back). It is told which openings belong there. What it
   reports is asked again with that one picture. Faults in a design are repaired and inspected again; a sculpture with a hole, a broken, missing, floating or deformed part
   is made once more and the better one is taken. The first note says **READY TO PRINT**, **NOT READY TO PRINT** with the reasons, or **NOT FULLY CHECKED**.
10. **A person starts the print.** Nothing is sent to the printer.

## Filaments

### Time and filament by number of colours (5.72.0)

What a print costs hangs on how many layers change filament, not on how many colours there are, so it is not guessed: the finished print is sliced again in 1, 2, 3 and 4 plain colours,
with the mixed one beside them. The filaments kept are those that change the look least; a name or an eye counts for more than its surface. A crow of 80 mm: one colour 3 h 43 min and 49 g, two
4 h 34 min and 64 g, mixed colours 15 h 16 min and 119 g, 61 g of it waste. Without mixes the layers are 0.2 mm again, which is a good part of the difference. The job's page shows the table with
a picture and a .3mf for each. Calculated by the slicer; a real print can differ by some minutes.

### Mixed colours (5.71.0)

Snapmaker calls it Full Spectrum: whole layers of two or three filaments take turns, and the eye blends them. Nothing is melted together, so it shows on upright sides; a flat top shows the
last layer's filament. Snapmaker advises layers of about 0.1 mm, a nozzle of 0.4 mm or less, one kind of plastic and shares between 33% and 67%; translucent filament hides the stripes better
than ordinary PLA. The turns used here are 2 to 4 layers long. Every mix is a filament of its own behind the four real ones; the row format is in `mcp/build/printmix.py`.

What a mix looks like is a forecast, fitted to photos of Snapmaker's swatches (cyan, magenta, yellow, white, grey) and Orca's preview for yellow, black and red. Your spools can differ: print
the chart (`kind="color_chart"`) before a long print. Sources: [Full Spectrum](https://wiki.snapmaker.com/en/snapmaker_orca/snapmaker_orca_full_spectrum),
[colour reference](https://wiki.snapmaker.com/en/snapmaker_orca/full_spectrum_color_reference),
[getting started](https://www.snapmaker.com/blog/getting-started-with-full-spectrum-slicing/).

A print uses the spools that are loaded, each in its own slot, and its .3mf lists them all (5.70.2). A colour that is not loaded is named in the notes with the slot to put
it in. On a job's page the print can be turned in 3D in these colours, with its supports or in pieces.

Tell the chat once what is loaded ("I have red, white, black and yellow"): `set_3d_print_filaments` keeps it for every later print and chat until you say something else
("the yellow is now dissolvable support"). The Settings page shows and changes the same list. (5.70.1)

A spool is a colour with its plastic ("red", "white PETG") or the support ("dissolvable support", "BVOH", "support for PLA", "white PETG for supports"). Designs only
see the colours; the .3mf puts each on its own slot. What does not go together is said:

| Support | For | Removed by |
|---|---|---|
| PVA | PLA, PETG, TPU (Snapmaker's product page) | water |
| BVOH | PLA, PETG | water |
| Support for PLA | PLA | snapping it off |
| PETG under PLA, PLA under PETG | each other | snapping it off |

The U1's profiles have no PVA for a 0.2 mm nozzle, and BVOH only for 0.4.

## Supports

- Switched on when more than 25 mm2 hang over by over 45 degrees, or when any outline starts in the air (chins, fingertips).
- With a support filament the settings are the slicer's own advice for support material: no gap, a closed interlaced skin, support layers as high as the
  print's. A filament that dissolves makes the whole support, because users report that a PVA skin on a PLA support comes loose. `support_use="interface"`
  uses it only where it touches: the crow took 11 h 25 min instead of 13 h, and 190 g instead of 229 g.
- The slicer's G-code is read back and compared with every face flatter than 35 degrees and every spot that starts in the air. If one has nothing under
  it, the print is sliced again with ordinary supports, a lower threshold and small spots included; the better of the two is kept.

## Sizes

Sizes come from the fields, the words, or a drawing. A drawing is read twice, whole and in enlarged quarters; a number only one reading found is named.
A number that is not in the user's words is dropped. The design says for each size which part it is, and it is measured on the solids (0.2 mm). A wrong
one goes back to the language model, three tries in all; what stays wrong is a warning. `sizes_png` shows the result in three views.

## Ready-made parts (5.70.0)

`printparts.py` makes what a language model cannot draw from boxes:

| Part | How | Numbers from |
|---|---|---|
| QR code | modules let into a light part, 15% may wear off; read back with OpenCV before it is used; refused when a square is under two lines or there is no free border | 4 free modules around: Keyence's QR guide |
| Relief, lithophane | a photo as thickness, 0.8 to 3 mm; a lithophane stands upright and is printed solid | Tom's Hardware (2.5 to 4 mm, upright, white) |
| Screw thread | "print": 45 degree flanks, no supports; "metric": ISO depth, for bought screws. The nut is wider by the room between parts | Snapmaker's blog (coarse, trapezoidal rather than 60 degrees) |
| Gear | involute, 20 degrees | textbook |
| Gridfinity bin and plate | 42 mm, 7 mm, feet, stacking rim, magnets 6 x 2 mm, compartments | gridfinity-rebuilt-openscad (MIT) |

## Larger than the plate, and how it lies (5.70.0)

- What does not fit is cut into even pieces (262 x 262 x 262 mm, 198 deep with several filaments, because the prime tower needs its corner). Cuts move a little to
  miss lettering. Each joint gets 2 to 4 holes for pins of 4 to 8 mm; the pins lie flat in a file of their own. Every piece is sliced.
- `orient="best"` tries the six sides and the largest flat places and takes the one with the least room under overhangs, only when it saves a fifth or more.
- On a new figure, ears, tails and straps under 1.2 mm (three lines) are made thicker. The rest of the surface stays as it was.
- **Room between fitting parts** is a setting (0.3 mm on each side). `kind="fit_test"` prints five holes with 0.1 to 0.5 mm and a pin.

## Limits it works with (0.4 mm nozzle)

| What | Limit | From |
|---|---|---|
| Size | 270 x 270 x 270 mm | Snapmaker's specification |
| Thinnest wall and letter stroke | 0.8 mm (two lines) | maker guides, Hubs' FDM guide |
| Bold capitals | 6 mm high or more | maker guides (5 to 7 mm) |
| Raised letters / inlay / engraved | 0.8 / 0.8 / 0.6 mm deep | maker guides |
| Overhang without support | 45 degrees | maker guides |
| Contact with the plate | 20 mm2 or more, else a warning | common practice |
| Key ring hole | 5 mm, 3.5 mm of material round it | maker guides |
| Parts that slide into each other | 0.3 mm of room | Snapmaker (0.3 to 0.5) |
| Layer height | half the nozzle | the U1's profiles (0.08 to 0.28 for 0.4) |

A 0.2 mm nozzle roughly halves the letter sizes.

## What costs time and filament

Every layer with several colours costs filament changes and a slice of the prime tower. A flat tag with letters let into its top has 4 changes; a
painted figure 110 mm high had 986, and 84 of its 216 g went into the tower. Colours in few heights, fewer colours, or several copies at once help.

## Not known yet

- No file has been printed on a real U1. The files are sliced without errors by Snapmaker Orca 2.4.1, which is not the same thing.
- Dark plastic can show through a thin light layer; the limits above are from guides, not from test prints.
- How well the local vision model reads drawings and spots faults: not tried with the real one yet.
- Screw holes use the usual sizes for metric and inch screws, not measured on a U1.
- Clearances for the U1: no measured numbers were found. That is what the fit test is for.
- Snapmaker Orca's time estimate: users report real prints taking 15 to 40% longer.
- Two filaments of nearly the same colour give patches on a figure: choose colours that differ clearly.

## For whoever changes this

- `slicer/slicer_api.py` lists the traps of Snapmaker Orca's command line. Versions before 2.4.1 crash on a project with several colours.
- The painted triangles in a .3mf are `paint_color` codes: filament 1 = `4`, 2 = `8`, 3 = `0C`, 4 = `1C`.
- The spots of the supports come from the service as `supports.bin`; `printcheck.supported` compares them with the model.
- DitherForge (MIT) mixes more shades out of four filaments by dithering; not used, a possible next step.

## Looked at and left out (2026-12-29)

- **Reading the loaded filaments from the printer and sending files to it.** The U1 answers on the local network (Moonraker, port 7125, says Printago's
  documentation), but the names of its filament objects were in no page we found: it needs the real printer. Starting a print stays with a person.
- **STEP files** (build123d or CadQuery, Apache-2.0): useful for editing in CAD programs; brings a CAD kernel of hundreds of MB.
- **Shades by stacking thin layers** (HueForge, Kromacut, Lumina Studio): the last two are AGPL and run locally. Best used beside Media_Gen.
- **Print-in-place hinges and snap fits**: no clearances for the U1 were found; the fit test comes first.
- **Tweaker-3** (GPL-3.0) turns models too; ours is a few lines on the solids we already have.
