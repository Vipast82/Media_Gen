# 3D printing in up to four colours (5.69.0)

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
7. **A person starts the print.** Nothing is sent to the printer.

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
- Clearances for screws, magnets and snap fits: no numbers for the U1 were found. Print a small test piece first.
- Snapmaker Orca's time estimate: users report real prints taking 15 to 40% longer.
- Two filaments of nearly the same colour give patches on a figure: choose colours that differ clearly.

## For whoever changes this

- `slicer/slicer_api.py` lists the traps of Snapmaker Orca's command line. Versions before 2.4.1 crash on a project with several colours.
- The painted triangles in a .3mf are `paint_color` codes: filament 1 = `4`, 2 = `8`, 3 = `0C`, 4 = `1C`.
- DitherForge (MIT) mixes more shades out of four filaments by dithering; not used, a possible next step.
