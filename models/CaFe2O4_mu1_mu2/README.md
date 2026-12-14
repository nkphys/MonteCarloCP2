# CaFe2O4: eight-site unit cell, two single-ion anisotropies

This directory prepares and runs the classical O3 model in **CaFe2O4_two_anisotropies.pdf**, specifically the two-anisotropy Hamiltonian on page 6. The exchange matrices are on page 2. The exact source PDF and VESTA structure are preserved in [source/](source/SOURCES.md).

Choose any positive integer cell counts along a, b and c. The system has **8 × La × Lb × Lc Fe spins**. The supplied 4 × 4 × 4 example uses 512 spins and periodic boundaries along all three axes.

**The numerical couplings are examples.** The source document defines all couplings symbolically. Supply your fitted values for a material prediction.

## Generate inputs without running Monte Carlo

From this directory, run the following example for 6 × 8 × 4 cells (1,536 spins).

```bash
python3 generate_inputs.py --size 6 8 4 --S 2.5 \
    --J 1 --J11 0.15 --J22 0.25 --J1b -0.1 --J2b 0 \
    --mu1 0.05 --mu2 -0.02 --output generated/my_model
```

The generator reads [model_parameters.inp](model_parameters.inp) or the file given by `--config`. Command-line options replace only the specified settings. To use just the file, edit it and run `python3 generate_inputs.py`. Each invocation without `--output` or `--force` creates a fresh folder under `generated/` and prints its path.

- Use `--La 12`, `--Lb 6` or `--Lc 3` to change individual dimensions. The order for `--size` and `--boundaries` is a, b, c.
- The five exchanges and two anisotropies accept positive, zero and negative values. For negative scientific notation, use the equals sign, such as `--mu1=-2e-3`. Specify the physical μ directly. The generator includes the minus sign in the Hamiltonian.
- Set one temperature with `--temperatures 0.4` or provide a sequence such as `--temperatures 2.0 1.0 0.5 0.1`. Standard MC follows the order you enter. Use `--set KEY=VALUE` for any other entry in the parameter file. Run `python3 generate_inputs.py --help` for the options.

For a slab with a single cell along c, open the c boundary to omit couplings to periodic images.

```bash
python3 generate_inputs.py --size 8 6 1 --boundaries PBC PBC OBC \
    --temperatures 0.8 0.5 0.3 --set NProcessors=3 --set RandomSeed=42
```

The output contains `input.inp`, the seven interaction files, site tags, coordinates, a bond list and `model_summary.json`. The file `parameters_used.inp` records the effective values including overrides. Use it to reproduce the first example in a fresh simulation directory.

```bash
./run.sh runs/my_model_run generated/my_model/parameters_used.inp
```

Calling `./run.sh` without arguments uses the base parameter file. To refresh the bundled example, use `python3 generate_inputs.py --force`. With no explicit `--output`, that flag targets `input_files/`.

## Run later

From this directory:

```bash
./run.sh
```

Or, from anywhere:

```bash
/home/nitin/Documents/Codes/MonteCarloCP2/models/CaFe2O4_mu1_mu2/run.sh
```

The script generates a fresh directory under `runs/run_YYYYMMDD_HHMMSS/`, builds `MC_CP2` if needed, copies the executable and complete inputs into that directory, and starts the simulation. The output appears on screen and in `run.log`. It analyzes the saved snapshots after the simulation finishes. Run in a terminal or a persistent terminal session if you want to leave the calculation running.

To choose a directory or use a separate parameter file:

```bash
./run.sh runs/my_first_run
./run.sh runs/another_parameter_set my_parameters.inp
```

Choose a fresh run directory for each calculation to keep existing inputs and results intact.

Requirements: Python 3 (standard library only), g++, make, and OpenMP for multiple CPU threads. The launcher uses the main code two directories above this folder. After a run starts, its copied executable and inputs are sufficient to run that saved configuration again.

## Tune the system

All routine settings are in [model_parameters.inp](model_parameters.inp).

```text
La=4
Lb=4
Lc=4
Boundary_a=PBC
Boundary_b=PBC
Boundary_c=PBC
S=1.0
```

La, Lb and Lc count **unit cells**, not Fe sites. There are always eight Fe sites per cell. Each boundary can independently be `PBC` or `OBC`. S is the common classical spin length. If your fitted couplings use S=5/2, set `S=2.5`; the energies then acquire the corresponding S-squared factor. Do not rescale J or mu a second time unless your fitted parameter convention requires it.

The editable Hamiltonian coefficients are:

| Parameter | Meaning | Prepared example value |
| --- | --- | ---: |
| J | Green bonds | 1.0 |
| J11 | Cyan bonds | 0.2 |
| J22 | Red bonds | 0.3 |
| J1b | Same-basis-site links along b for family 1 | -0.1 |
| J2b | Same-basis-site links along b for family 2 | -0.15 |
| mu1 | Easy-axis coefficient for Fe1, Fe3, Fe6, Fe8 | 0.05 |
| mu2 | Easy-axis coefficient for Fe2, Fe4, Fe5, Fe7 | 0.08 |

Positive exchange is antiferromagnetic in this convention. The chosen example J1b/J2b values are ferromagnetic; these signs are illustrative, not extracted from the document. Positive mu favors the b axis because the Hamiltonian contains **-mu*(Sz)^2**. Negative mu gives easy-plane anisotropy. Setting mu1=mu2 recovers the document's uniform-anisotropy model.

Set `ParameterStatus` to a descriptive label when you supply your own values. `Energy_units` is a label, not a unit converter. J and mu must be in the same energy units. With `Boltzman_constant=1`, the temperatures are in energy units; if you instead use Kelvin, supply kB in your chosen energy unit per Kelvin.

### Standard MC cooling

The default [model_parameters.inp](model_parameters.inp) and `./run.sh` use the cooling schedule from the 4 × 4 × 4 run.

```text
Replica_Info=6 1 10
Temperatures=2.0 1.0 0.5 0.2 0.1 0.01
Parallel_Mode=sites
```

The three integers in `Replica_Info` give the number of sets, replicas per set and swap interval. For standard MC, set the first number to the number of temperature points, keep the second at 1 and edit `Temperatures` to match. For example, to cool through four points, use

```text
Replica_Info=4 1 10
Temperatures=2.0 1.0 0.5 0.1
```

The generator checks the temperature count before writing files. If you use `--temperatures` on the command line, it updates the count for you. The six-point default produces these engine settings in [input_files/input.inp](input_files/input.inp).

```text
Cooling=3
Replica_Info=6 1 10
Replica_Temperatures=2.0 1.0 0.5 0.2 0.1 0.01
```

The six sets run in sequence with one replica. Each temperature starts from the final spin configuration at the preceding temperature. With one replica there are no exchange attempts. The engine still requires a positive swap interval and writes progress to `ReplicaExchange.txt`.

Four CPU threads update independent sites. At each temperature the run performs 10,000 sweeps and collects 200 measurements, with ten unmeasured sweeps between measurements. The first measurement is at sweep 7,811. Check equilibration and autocorrelation for your chosen couplings.

### Optional parallel tempering

For parallel tempering, use one set with multiple replicas and an increasing temperature ladder. This example generates one set of four replicas with an exchange interval of ten sweeps.

```bash
python3 generate_inputs.py --set "Replica_Info=1 4 10" --set Parallel_Mode=replicas \
    --temperatures 0.1 0.2 0.5 1.0
```

`Parallel_Mode` controls how CPU threads share the work. The generator still reads older files with `MC_Mode` and `SwappingSweepGap`. When converting one to the new template, replace those settings with the single `Replica_Info` line.

The bundled [input_files/input.inp](input_files/input.inp) uses the original 4 × 4 × 4 example. The generator writes each cell directly to disk, so larger input sets need more disk space while generator memory stays nearly constant.

## Hamiltonian and coordinates

The implemented model is

`H = sum_(bonds) J_type S_i . S_j - mu1 sum_(family 1) (Sz_i)^2 - mu2 sum_(family 2) (Sz_i)^2`.

The crystallographic axes and spin axes are different:

- Cell coordinates are along a, b, c, with lengths 9.230, 3.024 and 10.705 Angstrom.
- Spin z is parallel to b; spin x is parallel to a.
- A right-handed choice is spin y parallel to -c. For plotting in crystal Cartesian coordinates, `(S_a,S_b,S_c)=(Sx,Sz,-Sy)`.

Fe labels 1-8 follow the source VESTA file exactly. Site IDs in the simulation are zero-based:

`site = (Fe_label-1) + 8*(ia + La*(ib + Lb*ic))`.

Family 1 is Fe1/Fe3/Fe6/Fe8; family 2 is Fe2/Fe4/Fe5/Fe7. Coordinates are written explicitly in `Coordinates.dat`, including the cell index, Fe label, family, fractional position in crystal-cell units, and Cartesian position in Angstrom.

The explicit 32-row bond template is [unit_cell_bonds.dat](unit_cell_bonds.dat). Every row specifies `Fe_alpha Fe_beta delta_a delta_b delta_c coupling`. The generator expands it over all cells, wrapping targets for PBC or omitting out-of-range targets for OBC. The b-direction diagonal Db terms are already present: **do not add Hb again**. No reverse bond or extra factor of two/one-half is added.

For the prepared periodic system:

| Term | Bonds / sites | Operator rows |
| --- | ---: | ---: |
| J | 1,024 bonds | 3,072 |
| J11 | 256 bonds | 768 |
| J22 | 256 bonds | 768 |
| J1b | 256 bonds | 768 |
| J2b | 256 bonds | 768 |
| mu1 | 256 sites | 256 |
| mu2 | 256 sites | 256 |
| Total | 2,048 exchange bonds + 512 site terms | 6,656 |

Each exchange bond has Sx-Sx, Sy-Sy and Sz-Sz rows. Anisotropy is written as `1 Sz2 site -mu_family`. `Bonds.dat` lists expanded bonds, offsets, coefficients and physical bond lengths for inspection. Terms with zero coefficients remain in the generated files for bookkeeping and are skipped by the engine.

Odd periodic Lb is permitted, but the document's period-two states D/G then do not fit the boundary. Very short periodic dimensions retain the multiplicities of the periodic Hamiltonian; links that wrap to the same pair are not silently deleted. The requested 4x4x4 system has no duplicate/reversed exchange pairs.

## Plot spins in 3D

From the `CaFe2O4_mu1_mu2` directory, open microstate 0 at T = 0.01 in the `6x6x6` run with [plot_spins.py](plot_spins.py).

```bash
conda activate viz
file=6x6x6/MicrostateNo_0_LocalObs_TemperatureSet5TemperatureValue0.0100000000.txt
python plot_spins.py "$file"
```

If you are already **inside `6x6x6`**, use the script one directory above. You can leave the script in the model directory.

```bash
conda activate viz
file=MicrostateNo_0_LocalObs_TemperatureSet5TemperatureValue0.0100000000.txt
python ../plot_spins.py "$file"
```

Drag to rotate, scroll to zoom and press **q** to close. Red and blue indicate positive and negative projections along b (spin z). The green box outlines one eight-Fe unit cell. Cell indices start at zero.

From the model directory, use the first `file` assignment above with any of these commands.

```bash
# Highlight a cell while keeping the full lattice visible
python plot_spins.py "$file" --box 1 2 3

# Isolate the same cell and label its eight Fe sites
python plot_spins.py "$file" --cell 1 2 3

# Show the layer of cells with ib = 0
python plot_spins.py "$file" --layer b 0

# Save a PNG and a table of positions and crystal spin components
python plot_spins.py "$file" --output spins.png --csv spins.csv
```

For another temperature or run, point `file` to its `MicrostateNo_*_LocalObs_*.txt` or O3 `ThetaPhi` file. The viewer reads the lattice size from `Coordinates.dat` or `model_summary.json` beside the snapshot. For a standalone snapshot add `--size La Lb Lc`, for example `--size 6 6 6`.

The `viz` environment has NumPy and PyVista. On another machine, install them with `python -m pip install numpy pyvista`. See the [spin viewer guide](SPIN_VIEWER.md) for bond options, the site mapping and example images.

## Static spin structure factor

Each new CaFe₂O₄ run computes the equal-time spin structure factor during the MC measurements. The generated [input.inp](input_files/input.inp) includes

```text
File_Coordinates=Coordinates.dat
StructureFactor_Range=-1 1 -1 1 -4 4
```

The six limits are Hmin, Hmax, Kmin, Kmax, Lmin, Lmax in reciprocal lattice units. To change them, add or edit `StructureFactor_Range` in `model_parameters.inp` before generating inputs. Each axis includes all allowed grid points within the limits, with spacing 1/La, 1/Lb, 1/Lc. A 4 × 4 × 4 crystal gives 9 × 9 × 33 = 2,673 points at each temperature. For an open direction the same grid samples the Fourier transform of the finite sample.

The generator reads the eight Fe offsets from [basis.dat](basis.dat) and writes the translated positions to `Coordinates.dat`. The engine reads the site IDs, cell indices, Fe labels and **total fractional coordinates** (columns 7–9). These coordinates already include the cell translation. File rows may be reordered. Every cell must contain each basis label once with the same offset. The Cartesian columns in Å are for plotting.

For every measurement the code sums the complex amplitudes over all N Fe sites. For the x component,

```text
Fx(H,K,L) = sum_j Sx[j] exp(2πi (H u[j] + K v[j] + L w[j]))
Sxx       = mean(|Fx|²) / N
S_total   = Sxx + Syy + Szz
```

Here (u,v,w) are the fractional coordinates. The engine first Fourier transforms the cells separately for each basis label, then adds the basis amplitudes with their full phase at (H,K,L). This preserves the differences between (100), (101) and (102). The calculation is independent of `Correlation_Mode` and microstate saving. It includes thermal fluctuations and uses the simulation spin axes x along a, y along −c and z along b. It applies no magnetic form factor, neutron polarization correction or division by the squared spin length.

Each `StaticStructureFactor_Set*_Ti*_T*.txt` has a header with the set, temperature index, temperature, measurement count and site count. The columns are

```text
H K L S_total Sxx Syy Szz
```

H varies fastest. There is one file per temperature, including every temperature of a PTMC ladder. For the default cooling run, extract the full (1,0,L) cut at T = 0.01 from the run directory with

```bash
awk '$1 == 1 && $2 == 0 {print $3, $4, $7}' StaticStructureFactor_Set5_Ti0_T0.0100000000.txt
```

This prints L, S_total and Szz. For a single cut in a future run, set `StructureFactor_Range=1 1 0 0 -4 4`. Older runs that did not save the full correlations or all measured states require a new run to recover the full measurement average.

### Plot a 2D momentum slice

Run [plot_structure_factor.py](plot_structure_factor.py) from this model directory with NumPy and Matplotlib installed. The `viz` environment has both. Use the text file for the temperature you want.

```bash
conda activate viz
file=runs/structure_factor_4x4x4_mu0.2/StaticStructureFactor_Set5_Ti0_T0.0100000000.txt
python plot_structure_factor.py "$file" --fix K 0 --component zz --log
python plot_structure_factor.py "$file" --fix H 1 --component total
python plot_structure_factor.py "$file" --fix L 1.5 --component xx -o HK.png
```

With the combined CSV, specify the temperature explicitly.

```bash
python plot_structure_factor.py runs/structure_factor_4x4x4_mu0.2/StructureFactor_components.csv \
    -T 0.01 --fix K 0 -c yy -o H0L.pdf
```

The axes follow H < K < L, with the later of the two free coordinates on the vertical axis.

| Fixed coordinate | Horizontal axis | Vertical axis |
| --- | --- | --- |
| H | K | L |
| K | H | L |
| L | H | K |

The default plot shows `total` at K = 0. The other components are `xx`, `yy` and `zz` in the simulation spin frame. Each tile shows one saved grid point. Move the pointer over the interactive plot to read the intensity. Use `--log` for weak features, `--vmin` and `--vmax` for a common color scale, and `-o` to save a PNG, PDF or SVG.

You can round the fixed coordinate to six decimal places. For example, on a 6 × 6 × 6 lattice, `--fix H 0.833333` selects the measured H = 5/6 plane. If the requested value is farther than 0.0000005 r.l.u. from the grid, the script reports the nearest available plane.

## Files and results

| File | Purpose |
| --- | --- |
| model_parameters.inp | Edit sizes, boundaries, spin length, couplings, temperatures and MC controls |
| basis.dat | Eight Fe basis positions and family labels |
| unit_cell_bonds.dat | Exact exchange template from the document |
| generate_inputs.py | Explicit-loop expansion into numerical input files |
| input_files/ | Prepared 512-spin input set |
| run.sh | Generate, build and run in a fresh results directory |
| analyze_snapshots.py | A/B/G/FM order magnitudes and family-resolved Sz-squared values |
| [plot_spins.py](plot_spins.py) | View a microstate in 3D or export a PNG and CSV |
| [plot_structure_factor.py](plot_structure_factor.py) | Plot a 2D momentum slice at fixed H, K or L |
| validate.py / validate_engine.cpp | Geometry and reference-energy checks using the real MC engine |
| VALIDATION.txt | Results of the completed checks |
| source/ | Unmodified source document and VESTA file, with provenance hashes |

Each run produces `Thermodynamics.txt` for all temperatures. Energy and heat capacity are **per Fe site**; multiply by eight for per-unit-cell values. The model omits the common DFT offset E0 because it has no effect on Monte Carlo probabilities.

Snapshots and optional pair correlations use temperature index 0 of each set. Standard MC saves the first two measured snapshots at **each temperature** by default, giving 12 snapshots over six temperatures. PTMC saves snapshots at the lowest temperature of its ladder. The launcher writes `Snapshot_order_parameters.csv` with the magnitudes of

`m_pattern = sum_i sign_pattern(i) S_i / (N*S)`

for the A, B, G and FM patterns, plus each family's mean `(Sz)^2/S^2`. The normalization is one for a perfect corresponding order. These are per-snapshot diagnostics, not averaged order parameters with Monte Carlo error bars. G uses `(-1)^ib`; A and B use the eight-site signs in the PDF. Uniform magnetization alone cannot distinguish antiferromagnetic A and B order.

Rerun snapshot analysis with:

```bash
python3 analyze_snapshots.py runs/my_first_run
```

`Correlation_Mode=none` keeps the default memory cost linear. Change it to `full` if you need the complete pair-correlation file. This setup follows the document's classical fixed-length O3 model; switching to the engine's CP2 representation would change the local spin model and is not a direct replacement for classical Fe spins of arbitrary S.

## Verification

```bash
python3 validate.py
```

Validation uses temporary directories. It checks bond counts, eight neighbours per spin, the VESTA bond-length ranges, anisotropy signs and family assignments, all seven individual coefficient columns of the eight reference-state energies, and those energies in the actual C++ engine. It also tests non-cubic sizes, S=2.5, mu1=mu2, odd periodic sizes, open boundaries, short Monte Carlo trajectories, the exact run launcher and the snapshot-analysis normalizations.

The eight reference energies are from PDF equations (23)-(30), with E0=0. No fitted parameter values or predicted material phase have been inferred from the source.
