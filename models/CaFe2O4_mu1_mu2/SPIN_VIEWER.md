# CaFe₂O₄ spin viewer

From the `CaFe2O4_mu1_mu2` model directory, open a saved microstate in 3D.

```bash
conda activate viz
file=6x6x6/MicrostateNo_0_LocalObs_TemperatureSet5TemperatureValue0.0100000000.txt
python plot_spins.py "$file"
```

If you are already inside `6x6x6`, use the snapshot filename directly and run the script from the parent directory.

```bash
conda activate viz
file=MicrostateNo_0_LocalObs_TemperatureSet5TemperatureValue0.0100000000.txt
python ../plot_spins.py "$file"
```

The remaining examples use the model directory and the first `file` assignment. The viewer looks for `generate_inputs.py` and `basis.dat` beside the script and then in its parent directories. Keep `unit_cell_bonds.dat` with those files.

The starting view looks from the positive b side, with a pointing nearly up and c nearly right. The slight tilt shows the depth along b. PNG output uses the same orientation. Drag to rotate, scroll to zoom and press **q** to close. This machine's `viz` environment already has the packages. On another machine, install them with `python -m pip install numpy pyvista`.

## Inspect a cell or layer

In the full lattice, the gray outline marks the entire simulation volume. The green box marks the eight-Fe crystallographic unit cell at (0, 0, 0). Its edges measure 9.230 × 3.024 × 10.705 Å along a, b and c. Use `--box ia ib ic` to move it while keeping all spins visible, or `--no-box` to hide it. Cell indices start at zero.

```bash
python plot_spins.py "$file" --box 1 2 3
python plot_spins.py "$file" --cell 1 2 3
python plot_spins.py "$file" --layer b 0 --bonds all
python plot_spins.py "$file" --output full.png --csv spins.csv
python plot_spins.py "$file" --cell 0 0 0 --output cell.png
```

- `--cell ia ib ic` labels the eight Fe sites with their Fe number and global site ID. The cell indices start at zero. For the 6 × 6 × 6 run, cell (1, 2, 3) contains sites 968–975.
- `--layer b 0` shows all cells with ib = 0, including both Fe planes within those cells. You can also select along a or c. Add `--labels` to display IDs outside the single-cell view.
- `--bonds active` draws exchanges with nonzero coefficients from `Bonds.dat` by default. Use `all` for every geometric bond or `none` for spins alone. If the bond file is missing, the viewer reconstructs all geometric bonds. Bonds leaving the displayed volume are omitted, including periodic links to images outside the box.
- `--output` saves a PNG without opening a window. `--csv` exports the selected site IDs, cell indices, Fe labels, families, positions in Å and unscaled crystal spin components.
- `--length 2.25` sets the longest arrow in the full snapshot to 2.25 Å. All arrows use the same scale, even when viewing a subset. Red marks a large positive b projection, blue a large negative one and grey a small projection. A zero moment is shown as a sphere alone.

## How each spin is placed

Use a `LocalObs` file or an O3/O2 `ThetaPhi` file. For CP2 use `LocalObs` to display the magnetic dipole. The viewer reads the site ID from the first column, so rearranging the rows does not change the mapping.

```text
site = (Fe - 1) + 8 * (ia + La * (ib + Lb * ic))
Fe   = site % 8 + 1
cell = site // 8
ia   = cell % La
ib   = (cell // La) % Lb
ic   = cell // (La * Lb)
```

Each site's position is the cell origin plus the Fe1–Fe8 offset from `basis.dat`, scaled by the orthorhombic lattice constants (9.230, 3.024, 10.705) Å. The viewer checks the indices, family and Cartesian position against `Coordinates.dat` when present. The simulation's spin z axis points along b and y points along −c, so the plotted components are **(Sa, Sb, Sc) = (Sx, Sz, −Sy)**.

The viewer determines the size from `Coordinates.dat` or `model_summary.json` beside the snapshot. For a standalone microstate give the original cell counts in a, b, c order. For example, a 6 × 8 × 4 snapshot has 1,536 spins.

```bash
python plot_spins.py /path/to/Microstate.txt --size 6 8 4
```

Use the original shape even if another shape has the same site count. Run `python -m unittest -v test_plot_spins` to check the mapping on a 2 × 3 × 2 lattice.

## Example views for 4 × 4 × 4 at T = 0.01, state 0

[Full lattice](spin_views/T0.01_state0_full.png) · [Layer ib = 0](spin_views/T0.01_state0_layer_b0.png) · [Labeled cell (0, 0, 0)](spin_views/T0.01_state0_cell000.png)
