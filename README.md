# MonteCarloCP2: O3, O2 and CP2 on arbitrary interaction graphs

The active program is `main.cpp` + `src/PTMCEngine.h`. Geometry enters through numbered sites and interaction files. The same Monte Carlo engine runs 2D, 3D, irregular lattices, and mixtures of the supported site representations.

The implementation uses ordinary arrays/vectors, explicit loops and the existing `Parameters` / `PTMCEngine` classes. The older `MCEngine.h`, `MCEngine.cpp`, Hamiltonian and coordinate headers are not used by this executable.

## Build and generate a lattice

Requires a C++11 compiler; OpenMP is enabled by default. Python 3 is used for the input generator and tests. No external numerical library is needed by the active engine.

```bash
make
python3 Create_Lattice.py --lx 32 --ly 32 --representation O3 --threads 4 --output-dir square_O3
cd square_O3
../MC_CP2 input_lattice.inp
```

From the code directory, a 3D example is:

```bash
python3 Create_Lattice.py --lx 16 --ly 16 --lz 16 --representation O3 --threads 4 --output-dir cubic_O3
cd cubic_O3
../MC_CP2 input_lattice.inp
```

Use `--representation CP2` or `O2` with the same generator. `--lz 1` means 2D. Indexing is `site = x + Lx*(y + Ly*z)`; `Coordinates_lattice.dat` records the mapping. Boundary flags `--bc-x OBC --bc-y PBC --bc-z OBC` are independent. `--jx`, `--jy`, `--jz`, `--field-z` and `--single-ion` set the couplings in

`H = sum_<ij> J_ij <S_i>.<S_j> - h sum_i <Sz_i> + D sum_i <Sz_i^2>`.

Positive J is antiferromagnetic. Each positive-direction bond is written once. A periodic direction of length two has two periodic bonds between the same two sites; a length-one direction is omitted. Use OBC for a single bond along a length-two direction. The generator refuses to overwrite its files unless given `--force`.

For a single-temperature run, use e.g. `--temperatures 0.8 --parallel-mode sites --threads 4`. For several temperatures, the default `replicas` mode distributes replicas across threads. Very small lattices may run faster with one thread.

To build without OpenMP, use `make OPENMP=0 EXENAME=MC_serial`. When changing compiler flags on an existing target, force rebuilding with `make -B`.

## What changed for performance

- Interactions are parsed once into operator numbers and flat site/operator arrays. Each site stores only the indices of interactions involving it. Building these lists no longer scans every site for every interaction.
- All local operator expectations are cached. A proposal recomputes only the changed site's values. Rejected proposals restore the saved values.
- Local energies use short serial loops. Parallel work is over whole replicas or independent groups of sites, rather than over a handful of terms for every proposal.
- Accepted energy differences maintain each replica's total energy. Replica exchanges and energy measurements no longer rescan the Hamiltonian. Periodic and final full-energy checks verify this bookkeeping.
- Pair correlations are optional. The default stores no N-by-N arrays. Ordinary measurements and updates use memory proportional to system size for fixed-range interactions and a fixed number of replicas. Selected pairs cost O(number of requested pairs); full correlations still cost O(N^2).

## Main input options

Existing site-tag and interaction-file formats are retained. The generator writes a complete example input. In particular, the representation is spelled `O3` (letter O), not `03`.

| Key | Meaning / default |
| --- | --- |
| `Parallel_Mode` | `replicas` (default), `sites`, or `serial` |
| `NProcessors` | OpenMP threads; default 1 |
| `WindowSize` | Proposal size in (0,1]; default 0.2 |
| `Correlation_Mode` | `none` (default), `pairs`, or `full` |
| `File_CorrelationPairs` | For `pairs`: one `site_i site_j` row per pair |
| `EnergyCheckGap` | Recompute and check total energies every this many sweeps; default 1000; 0 disables periodic checks |
| `ProgressGap` | Console progress and replica-permutation logging interval; default 1000; 0 disables logging |
| `Last_n_sweeps_for_measurement` | Exact number of measured configurations per temperature |
| `Measurement_after_each_m_sweeps` | Number of unmeasured sweeps between measurements |
| `SavingMicroscopicStates` | 0/1; now honored; default 0 |

The measurement window ends at the final sweep. For n measurements separated by m unmeasured sweeps, its length is `1+(n-1)*(m+1)`. Earlier sweeps are warm-up. The generated schedule is an example, not a convergence criterion; check equilibration, autocorrelation and temperature-ladder exchanges for your model.

`Cooling=3` uses `Replica_Info=number_of_sets replicas_per_set swap_gap` and `Replica_Temperatures`. Each set has a fixed temperature ladder; exchanges move configurations between temperature indices. Ladder order follows the input. The number of replicas must be the same across sets. State configurations continue between sets, as in the original program.

`Cooling=0` uses `Temperature`. `Cooling=1` uses `Temperature_min`, `Temperature_max`, `dTemperature`. `Cooling=2` uses `Temperature_Values=count T1 T2 ...`. These modes now initialize the active engine correctly as consecutive single-replica temperature sets.

## Representations and proposals

O3 uses fixed-length classical spins and a uniform spherical-cap proposal about the current direction. The cap is symmetric in solid angle, so the Metropolis factor is just `exp(-beta*DeltaE)`. There is no polar `sin(theta)` correction or singularity. At `WindowSize=1`, the proposal covers the whole sphere. Initial O3 states are uniform on the sphere.

O2 retains the angular proposal in the equatorial plane. CP2 retains the original uniform Marsaglia coordinates, normalized three-component complex vector, and fixed overall phase. CP2 samples the existing product-state energy functional; it is not an exact quantum Monte Carlo thermal trace. The CP2 spin-1 operator normalization is independent of the spin-length column, which is used for O3/O2.

`Metropolis_Algo=0` retains the original two-state logistic acceptance rule, with overflow-safe evaluation. It is not an exact continuous-spin heat-bath draw.

Each replica owns a separate random generator. In `replicas` mode, results are reproducible across thread counts on the same compiler/library. `sites` mode uses separate worker generators and deterministic static scheduling; changing the thread count changes the trajectory. Its groups are constructed from all sites in every interaction, so longer-range and multi-site terms are supported, including odd periodic lattices.

## Generic interaction files

A site-tag row is `site O3 spin_length`, `site O2 spin_length`, or `site CP2 1`. Site IDs must cover 0 through Nsites-1 exactly once. Representations can be mixed in a single file.

An interaction row has the form:

`number_of_operators operator_1 ... operator_n site_1 ... site_n coefficient`

For example, one Heisenberg bond with J=1 can be written as:

```text
2 Sx Sx 0 1 1
2 Sy Sy 0 1 1
2 Sz Sz 0 1 1
```

The original `Sz Sz`, `Sp Sm`, `Sm Sp` form is also supported. Terms with any number of factors and repeated site IDs retain the original product-of-local-expectations convention. For CP2, use `Sx2` for the local expectation of Sx squared; `2 Sx Sx i i J` instead means J times the square of the local Sx expectation. Complex-valued factors must combine into a real total Hamiltonian. Unknown operators, unsupported representation/operator combinations, invalid sites and malformed input are rejected.

O3/O2 operators: `Sx Sy Sz Sp Sm Sx2 Sy2 Sz2`.
CP2 additionally supports: `iSy Qyz iQyz Qxz d1 d2 d3`.

## Outputs and compatibility

- `Thermodynamics.txt`: energy per site, fluctuation heat capacity per site, mean magnetization components per site, mean magnetization magnitude per site, and mean squared magnetization divided by N^2, for every input temperature. Heat capacity is `Var(E)/(N*kB*T^2)`.
- `Real_space_corr...txt`: optional spin and Tau-z correlations at **temperature index 0**, preserving the original choice. The reported standard deviations describe configuration fluctuations, not standard errors of the Monte Carlo mean.
- `StaticStructureFactor_Set*_Ti*_T*.txt` contains H, K, L, S_total, Sxx, Syy and Szz for each temperature. Each component is the mean squared spin Fourier amplitude divided by Nsites. For CP2 the spins are the local dipole expectations. `File_Coordinates` enables the measurement independently of pair correlation and snapshot output. Older inputs without this field keep their original behavior.

The simple lattice generator writes `File_Coordinates=Coordinates_lattice.dat` with rows `site ia ib ic` and one atom at the cell origin. A repeated basis uses `site ia ib ic label family u v w` with zero-based site and cell indices, one-based basis labels and total fractional positions including the translation. Additional Cartesian columns are ignored. The default grid contains all points (ha/La, kb/Lb, lc/Lc) with integer indices from zero through length minus one. Optional `StructureFactor_Range=Hmin Hmax Kmin Kmax Lmin Lmax` selects inclusive limits in reciprocal lattice units, including multiple zones. See the [eight-site example](models/CaFe2O4_mu1_mu2/README.md#static-spin-structure-factor).
- `MicrostateNo_...LocalObs...txt` and `...ThetaPhi...txt`: optional snapshots at temperature index 0. O2 angles and CP2 parameters are now included; snapshot numbering restarts for each temperature set.
- `ReplicaExchange.txt`: replica IDs at each temperature index at the configured logging interval.

Full pair-correlation output is now opt-in: add `Correlation_Mode=full` to an old input if you need it. The previous measurement loop took one fewer sample than requested; the new loop takes exactly the requested number. Random streams and O3 proposals changed, so old trajectories will not match bit for bit.

The previously ignored `Read_Seed_from_file=1` now gives an explicit error; restart loading has not been implemented. Use 0. The existing `EnergyAnsatz` utility remains specific to its two square sublattices; build it with `make EnergyAnsatz`. The older plotting script still assumes a 2D lattice; for 3D use the generated coordinate file when plotting snapshots.

## Plot CaFe₂O₄ spins in 3D

From the `MonteCarloCP2` directory, open a saved microstate in PyVista.

```bash
conda activate viz
cd models/CaFe2O4_mu1_mu2
file=6x6x6/MicrostateNo_0_LocalObs_TemperatureSet5TemperatureValue0.0100000000.txt
python plot_spins.py "$file"
```

See the [CaFe₂O₄ plotting instructions](models/CaFe2O4_mu1_mu2/README.md#plot-spins-in-3d) for running inside a simulation directory, selecting a cell or layer, and exporting PNG and CSV files.

## Validation

```bash
make test
MC_TEST_FLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie" python3 tests/test_mc.py
```

Tests run in temporary directories. They cover uncached reference energies and energy differences, local normalization, 2D/3D O3/O2/CP2, mixed representations, odd-periodic interaction coloring, repeated-site and multi-site terms, serial/OpenMP builds, replica reproducibility, pair/full correlations, sampling counts, file validation, analytic O3/CP2 single-site field averages, and interacting O3 dimer energies.

To reproduce the runtime comparison with a separately compiled original executable:

```bash
python3 tests/benchmark_mc.py --baseline /path/to/original/MC_CP2
```

See `PERFORMANCE.md` for the measured examples and their limits.
