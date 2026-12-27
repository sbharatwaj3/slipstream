# Slipstream

**Install** (from this folder, the one with `pyproject.toml` in it):

```sh
pipx install .
```

**Launch** (from any folder):

```sh
slipstream
```

No `pipx` yet, or want the first launch to be quick? On Mac or Linux run `sh install.sh`
instead. It does the same install, then gets the solver ready. On Windows, get pipx with
`py -m pip install --user pipx`, then run `slipstream --warmup` after installing.

![The wind tunnel screen](docs/tunnel.png)

Slipstream is a wind tunnel and race car game that lives in your terminal. A real 2D fluid
solver runs live, drawn with colour and braille dots, so you can watch air rush round shapes
you design. Then you turn what you learned into a race car.

You need Python 3.11 or newer and a terminal with 24-bit colour. A window of 120 x 40 or
bigger looks best; 80 x 24 works. Nothing ever goes online. Your saves live in
`~/.slipstream`.

New here? Open **Tutorial** in the menu: nine short lessons, about five minutes.

## Controls

The keys that work are always listed along the bottom of the screen, and you can click them.

| Key | What it does |
| --- | --- |
| `?` or `F1` | Help for the screen you are on |
| `Ctrl+P` | Search every screen and action |
| `Esc` | Go back |
| `Enter` | Do the main thing on this screen |
| Arrow keys | Move, tilt, or turn a dial |

The main screens:

| Screen | What you do there |
| --- | --- |
| Wind tunnel | Watch the air. `v` changes the view, `Space` pauses, `.` steps, `←` `→` tilt, `g` changes the floor, `w` writes a report. Click to read the air at a spot, scroll to zoom. |
| Shape designer | Drag dots with the mouse, or use `Tab` and the arrow keys. `n` types a wing code, `i` imports a file, `s` saves. |
| Angle sweep | Tries one shape at many angles and finds where it stalls. |
| Shape optimizer | The computer improves your shape while you watch. |
| Design library | Saved shapes with tags, a best trade-offs chart, and STL files for 3D printing. |
| 3D slices | A simple 3D wing made of 2D cuts. |
| Smoke photo | Your photo of real smoke next to the simulation. |
| Garage | Seven dials shape your race car. `t` runs a real tunnel test. |
| Tracks | Grow a track from a number, or draw one. |
| Campaign | Twelve challenges with stars. |
| Season | Eight races against six rival teams. |
| Slipstream chase | Hide behind the car in front, then pass it. |
| Daily challenge | A new one each day, picked by the date. |

Files you export (CSV, PNG, HTML, STL) go to `~/.slipstream/exports`.

Three helper commands: `slipstream --bench` tests your computer's speed, `slipstream --where`
prints the save folder, and `slipstream --warmup` gets the solver ready.

## How the solver works, in plain words

Imagine the tunnel as graph paper, 400 squares wide and 160 tall. Every square holds a small
crowd of air. Each crowd is split into nine groups: one stands still, and eight are about to
walk to a neighbouring square.

Thousands of times a second, two things happen:

1. **Everybody walks.** Each group moves to the square it was heading for. If there is a wall
   in the way, it bounces straight back.
2. **Everybody bumps.** The groups in each square jostle and settle toward an even mix.

That is all. Swirls, wakes, suction and stall are not programmed in. They appear by themselves,
because that is what air does. The method is called **lattice Boltzmann** (D2Q9).

**Drag and lift** come from counting bounces. Every group that bounces off your shape gives it
a tiny push. Adding up all the pushes gives the force.

**Small swirls** that are too tiny for the graph paper are handled by a turbulence model
(Smagorinsky): where the air is being sheared hard, it acts a little thicker.

There are two versions of the "bump" step: BGK, the simple one, and MRT, which is calmer in
thin air and is the default.

### Is it right?

The tests check it against textbook flows:

| Case | Textbook | Slipstream | Allowed error |
| --- | --- | --- | --- |
| Pipe flow profile | a parabola | within 0.1 % | 0.5 % |
| Lid-driven box, Re 100 | Ghia et al., 1982 | within 0.006 of lid speed | 0.015 |
| Round pole, Re 100: swirl rate | 0.165 | 0.168 | 4 % |
| Round pole, Re 100: drag | 1.33 to 1.40 | 1.42 | 10 % |

The pole's drag reads a few percent high because a circle drawn on square graph paper has
bumpy edges.

### What it cannot do

- It is **2D**. Real cars are 3D, and air leaks round their sides. Use the numbers to compare
  shapes, not to predict a real car. The 3D slices screen estimates tip losses with a textbook
  rule; it does not simulate them.
- Wheels float a hair above the road. In a 2D world a wheel touching the road would be a dam.
- Air speeds are model-car speeds (Reynolds numbers in the thousands). Full-size cars are in
  the millions.
- The race game turns tunnel numbers into full-size forces with scale factors chosen to feel
  right, not worked out from theory. They are explained in `race/car.py`.

### The fast model

Running the tunnel takes a few seconds, which is too slow for a game. So the game also has a
quick guesser, trained on 240 real tunnel runs of different cars. On 40 cars it had never seen,
its drag guess was off by 4 % on average. Your own tunnel tests are added to what it knows.

## Add a track

**The easy way:** open **Tracks**, press `d`, click some points in driving order, press
`Enter`, then `s` to save.

**With a file:** put a `.json` file in `~/.slipstream/tracks`, then press `o` on the Tracks
screen. Points are in metres, in driving order, and the loop closes itself:

```json
{
  "name": "Back Garden Ring",
  "points": [[0, 0], [900, 60], [1100, 420], [600, 380], [250, 640], [-150, 300]],
  "altitude": 0,
  "laps": 20
}
```

**In the code:** tracks grown from a seed come from `generate()` in `src/slipstream/race/track.py`.
Campaign tracks are the `TrackPlan(...)` entries in `race/campaign.py`.

## Add a shape

**The easy way:** open **Shape designer**, drag the dots, press `s`.

**With a file:** press `i` in the designer and type the path to one of these:

- a `.csv` with `x,y` on each line, going round the outline;
- a `.svg` whose first path is made of lines and curves (not arcs).

Any size is fine. It is scaled to length 1, with the nose on the left.

**In the code:** add a function to `src/slipstream/shapes/library.py` and list it in `BUILTIN`.

## For developers

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -n auto                 # everything
pytest -m "not validation"     # skip the slower textbook checks
pytest -m perf                 # speed checks only; best on a quiet computer
ruff check . && mypy
```

| Folder | What is in it |
| --- | --- |
| `solver/` | The fluid solver and textbook cases |
| `shapes/` | Outlines, wing codes, importers, placing shapes in the tunnel |
| `viz/` | Colour maps, braille drawing, flow pictures |
| `aero/` | Tunnel runs, sweeps, the fast model, explanations, 3D slices |
| `race/` | Car, tracks, lap simulator, campaign, season, chase, daily |
| `optimize/` | CMA-ES search and trade-off charts |
| `store/` | Saves, settings and save-file upgrades |
| `export/` | CSV, PNG, HTML and STL files |
| `ui/` | Every screen |

If you change the car's geometry or the solver, retrain the fast model with
`python scripts/build_surrogate.py` (about ten minutes on four cores).

Numba makes the solver fast. Without it the app still works, just more slowly.

All teams, drivers, tracks and cars are made up. MIT licence.
