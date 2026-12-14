#!/usr/bin/env python3
"""Generate the eight-Fe CaFe2O4 model with separate mu1 and mu2, using explicit bond loops."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
COUPLINGS = ["J", "J11", "J22", "J1b", "J2b", "mu1", "mu2"]
FAMILY1 = {1, 3, 6, 8}
LATTICE = (9.230, 3.024, 10.705)  # Angstrom; a, b, c.
INTEGER_KEYS = ["La", "Lb", "Lc", "RandomSeed", "NProcessors", "MaxMCsweeps",
                "Last_n_sweeps_for_measurement", "Measurement_after_each_m_sweeps", "EnergyCheckGap", "ProgressGap",
                "SavingMicroscopicStates", "NoOfMicroscopicStates"]
FLOAT_KEYS = COUPLINGS + ["S", "Boltzman_constant", "WindowSize"]
STRING_KEYS = ["ParameterStatus", "Energy_units", "Boundary_a", "Boundary_b", "Boundary_c",
               "Parallel_Mode", "Correlation_Mode", "StructureFactor_Range"]


def data_rows(path):
    for line in Path(path).read_text().splitlines():
        line = line.partition("#")[0].strip()
        if line:
            yield line.split()


def read_parameters(path, overrides=None):
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        key, equal, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not equal or key in values or not value:
            raise ValueError("Invalid or repeated parameter: " + line)
        values[key] = value
    overrides = overrides or {}
    values.update(overrides)
    values.setdefault("StructureFactor_Range", "-1 1 -1 1 -4 4")
    info = values.setdefault("Replica_Info", None)
    # Older parameter files specified the mode and swap interval separately.
    mode = values.pop("MC_Mode", None)
    gap = values.pop("SwappingSweepGap", None)
    expected = set(INTEGER_KEYS + FLOAT_KEYS + STRING_KEYS + ["Replica_Info", "Temperatures"])
    if set(values) != expected:
        raise ValueError(f"Missing keys: {sorted(expected-set(values))}; unknown keys: {sorted(set(values)-expected)}")
    for key in INTEGER_KEYS:
        values[key] = int(values[key])
    for key in FLOAT_KEYS:
        values[key] = float(values[key])
    values["Temperatures"] = [float(item) for item in values["Temperatures"].split()]
    if not all(math.isfinite(values[key]) for key in FLOAT_KEYS):
        raise ValueError("Numerical parameters must be finite")
    temperatures = values["Temperatures"]
    if not temperatures or any(not math.isfinite(T) or T <= 0 for T in temperatures):
        raise ValueError("Temperatures must be finite and positive")
    values["Replica_Info"] = read_replica_info(info, temperatures, mode, gap, overrides)
    if any(values[key] <= 0 for key in ["La", "Lb", "Lc", "S", "Boltzman_constant", "NProcessors",
                                       "MaxMCsweeps", "Last_n_sweeps_for_measurement"]):
        raise ValueError("Sizes, S, kB, thread count and sweep counts must be positive")
    if not 0 < values["WindowSize"] <= 1:
        raise ValueError("WindowSize must satisfy 0 < WindowSize <= 1")
    if any(values[key] < 0 for key in ["Measurement_after_each_m_sweeps", "EnergyCheckGap", "ProgressGap", "NoOfMicroscopicStates"]):
        raise ValueError("Gaps and snapshot counts must be nonnegative")
    if values["SavingMicroscopicStates"] not in [0, 1]:
        raise ValueError("SavingMicroscopicStates must be 0 or 1")
    for key in ["Boundary_a", "Boundary_b", "Boundary_c"]:
        if values[key] not in ["PBC", "OBC"]:
            raise ValueError(key + " must be PBC or OBC")
    if values["Parallel_Mode"] not in ["serial", "replicas", "sites"]:
        raise ValueError("Parallel_Mode must be serial, replicas, or sites")
    if values["Correlation_Mode"] not in ["none", "full"]:
        raise ValueError("This generator supports Correlation_Mode=none or full")
    limits = [float(x) for x in values["StructureFactor_Range"].split()]
    if len(limits) != 6 or not all(math.isfinite(x) for x in limits):
        raise ValueError("StructureFactor_Range needs Hmin Hmax Kmin Kmax Lmin Lmax")
    for d, key in enumerate(("La", "Lb", "Lc")):
        low, high = limits[2*d:2*d+2]
        if low > high or math.ceil(low*values[key]-1e-10) > math.floor(high*values[key]+1e-10):
            raise ValueError("StructureFactor_Range has no grid points along " + key)
    span = 1 + (values["Last_n_sweeps_for_measurement"]-1) * (values["Measurement_after_each_m_sweeps"]+1)
    if span > values["MaxMCsweeps"] or values["Measurement_after_each_m_sweeps"] >= values["MaxMCsweeps"]:
        raise ValueError("Measurement window exceeds total sweeps")
    return values


def read_replica_info(info, temperatures, mode, gap, overrides):
    count = len(temperatures)
    if mode not in (None, "standard", "PTMC"):
        raise ValueError("MC_Mode must be standard or PTMC")
    if info is None:
        # Legacy templates without MC_Mode used a single PTMC ladder.
        if gap is None:
            raise ValueError("Missing Replica_Info. For standard MC use Replica_Info=N 1 10.")
        sets, replicas = (count, 1) if mode == "standard" else (1, count)
        interval = int(gap)
    else:
        try:
            sets, replicas, interval = map(int, info.split())
        except ValueError:
            raise ValueError("Replica_Info needs three integers (sets, replicas per set, swap interval)") from None
        if "Replica_Info" in overrides:
            if "MC_Mode" in overrides or "SwappingSweepGap" in overrides:
                raise ValueError("Specify the mode and swap interval just once, in Replica_Info")
        else:
            # A CLI temperature list alone resizes a simple cooling run or PTMC ladder.
            if "MC_Mode" in overrides:
                sets, replicas = (count, 1) if mode == "standard" else (1, count)
            elif "Temperatures" in overrides and replicas == 1:
                sets = count
            elif "Temperatures" in overrides and sets == 1:
                replicas = count
            if "SwappingSweepGap" in overrides:
                interval = int(gap)
            if gap is not None and int(gap) != interval:
                raise ValueError("SwappingSweepGap disagrees with Replica_Info")
            if mode and count > 1 and (mode == "standard") != (replicas == 1):
                raise ValueError("MC_Mode disagrees with Replica_Info")
    if min(sets, replicas, interval) < 1:
        raise ValueError("Replica_Info needs three positive integers")
    if sets * replicas != count:
        raise ValueError(f"Replica_Info={sets} {replicas} {interval} needs {sets * replicas} temperatures, found {count}")
    for start in range(0, count, replicas):
        ladder = temperatures[start:start+replicas]
        if any(t >= u for t, u in zip(ladder, ladder[1:])):
            raise ValueError("PTMC needs increasing temperatures within each set. For cooling use Replica_Info=N 1 10.")
    return sets, replicas, interval


def read_basis():
    basis = {}
    for row in data_rows(HERE / "basis.dat"):
        if len(row) != 5:
            raise ValueError("Invalid basis row")
        label = int(row[0])
        if label in basis:
            raise ValueError("Repeated Fe label")
        xyz = tuple(float(item) for item in row[1:4])
        family = int(row[4])
        if any(not math.isfinite(x) or not 0 <= x < 1 for x in xyz):
            raise ValueError("Basis coordinates must be in [0,1)")
        if family != (1 if label in FAMILY1 else 2):
            raise ValueError("Basis family does not match the document")
        basis[label] = (xyz, family)
    if set(basis) != set(range(1, 9)):
        raise ValueError("Basis must contain Fe1 through Fe8")
    return basis


def read_bonds():
    bonds = []
    seen = set()
    for row in data_rows(HERE / "unit_cell_bonds.dat"):
        if len(row) != 6:
            raise ValueError("Invalid unit-cell bond row")
        alpha, beta, da, db, dc = map(int, row[:5])
        name = row[5]
        if alpha not in range(1, 9) or beta not in range(1, 9) or name not in COUPLINGS[:5]:
            raise ValueError("Invalid basis label or exchange name")
        bond = (alpha, beta, da, db, dc)
        reverse = (beta, alpha, -da, -db, -dc)
        if bond in seen or reverse in seen:
            raise ValueError("Duplicate or reversed unit-cell bond")
        seen.add(bond)
        bonds.append((*bond, name))
    counts = Counter(bond[-1] for bond in bonds)
    if counts != {"J": 16, "J11": 4, "J22": 4, "J1b": 4, "J2b": 4}:
        raise ValueError("Unit-cell bond counts do not match the PDF")
    return bonds


def site_index(ia, ib, ic, alpha, La, Lb):
    return (alpha-1) + 8*(ia + La*(ib + Lb*ic))


def generate(config, output, force=False, overrides=None):
    p = read_parameters(config, overrides)
    basis, bonds = read_basis(), read_bonds()
    La, Lb, Lc = p["La"], p["Lb"], p["Lc"]
    lengths = (La, Lb, Lc)
    boundaries = (p["Boundary_a"], p["Boundary_b"], p["Boundary_c"])
    cells, sites = La*Lb*Lc, 8*La*Lb*Lc
    if output is None:
        folder = HERE / "generated"
        folder.mkdir(exist_ok=True)
        output = tempfile.mkdtemp(prefix=f"{La}x{Lb}x{Lc}_", dir=folder)
        print("Input directory", output)
    output = Path(output)
    names = ["H_" + name + ".dat" for name in COUPLINGS]
    names += ["SiteTags.dat", "Coordinates.dat", "Bonds.dat", "input.inp", "parameters_used.inp", "model_summary.json"]
    output.mkdir(parents=True, exist_ok=True)
    if ((output/"Thermodynamics.txt").exists() or (output/"run.log").exists()
            or any(output.glob("MicrostateNo_*")) or any(output.glob("StaticStructureFactor_*.txt"))):
        raise ValueError("This directory contains simulation results. Generate into a new directory.")
    if not force and any((output / name).exists() for name in names):
        raise ValueError("Generated input files already exist; use --force or a new output directory")
    # The 32 distances and coefficients are the same in every unit cell.
    template = []
    for alpha, beta, da, db, dc, name in bonds:
        shift = (da, db, dc)
        distance = math.sqrt(sum(((basis[beta][0][k]+shift[k]-basis[alpha][0][k])*LATTICE[k])**2 for k in range(3)))
        template.append((alpha, beta, da, db, dc, name, distance))

    counts = Counter({name: 0 for name in COUPLINGS})
    # Write each cell directly so memory use stays small for large lattices.
    with ExitStack() as files:
        tags = files.enter_context((output / "SiteTags.dat").open("w"))
        coords = files.enter_context((output / "Coordinates.dat").open("w"))
        links = files.enter_context((output / "Bonds.dat").open("w"))
        tags.write("# site representation spin_length\n")
        coords.write("# site ia ib ic Fe_label family fractional_a fractional_b fractional_c a_A b_A c_A\n")
        links.write("# site_i site_j coupling Fe_alpha Fe_beta da db dc distance_A coefficient\n")
        terms = {}
        for name in COUPLINGS:
            terms[name] = files.enter_context((output / f"H_{name}.dat").open("w"))
            terms[name].write(f"# {name} = {p[name]:.17g}; {p['ParameterStatus']} parameters; units: {p['Energy_units']}\n")
        for ic in range(Lc):
            for ib in range(Lb):
                for ia in range(La):
                    for alpha in range(1, 9):
                        site = site_index(ia, ib, ic, alpha, La, Lb)
                        xyz, family = basis[alpha]
                        fractional = [ia+xyz[0], ib+xyz[1], ic+xyz[2]]
                        cartesian = [fractional[k]*LATTICE[k] for k in range(3)]
                        tags.write(f"{site} O3 {p['S']:.17g}\n")
                        positions = " ".join(f"{x:.12g}" for x in fractional+cartesian)
                        coords.write(f"{site} {ia} {ib} {ic} {alpha} {family} {positions}\n")
                        name = "mu1" if family == 1 else "mu2"
                        terms[name].write(f"1 Sz2 {site} {-p[name]:.17g}\n")
                        counts[name] += 1
                    for alpha, beta, da, db, dc, name, distance in template:
                        target = [ia+da, ib+db, ic+dc]
                        allowed = True
                        for k in range(3):
                            if boundaries[k] == "PBC":
                                target[k] %= lengths[k]
                            elif not 0 <= target[k] < lengths[k]:
                                allowed = False
                        if not allowed:
                            continue
                        i = site_index(ia, ib, ic, alpha, La, Lb)
                        j = site_index(*target, beta, La, Lb)
                        for op in ["Sx", "Sy", "Sz"]:
                            terms[name].write(f"2 {op} {op} {i} {j} {p[name]:.17g}\n")
                        links.write(f"{i} {j} {name} {alpha} {beta} {da} {db} {dc} {distance:.12g} {p[name]:.17g}\n")
                        counts[name] += 1
    if all(bc == "PBC" for bc in boundaries):
        for name, number in [("J", 16), ("J11", 4), ("J22", 4), ("J1b", 4), ("J2b", 4), ("mu1", 4), ("mu2", 4)]:
            if counts[name] != number*cells:
                raise ValueError("Incorrect periodic bond/anisotropy count for " + name)
    # Cooling=3 accepts either successive one-replica sets or one PTMC ladder.
    temperatures = p["Temperatures"]
    sets, replicas, interval = p["Replica_Info"]
    input_lines = [
        "# CaFe2O4, two independent single-ion anisotropies, O3 representation",
        f"# {La} x {Lb} x {Lc} cells; {sites} Fe sites; {p['ParameterStatus']} parameters",
        "# Spin axes: x || a, z || b, y || -c. Positive mu is easy-axis.",
        f"Nsites={sites}", "File_SiteTags=SiteTags.dat",
        "File_Coordinates=Coordinates.dat",
        "# Hmin Hmax Kmin Kmax Lmin Lmax in reciprocal lattice units",
        "StructureFactor_Range=" + p["StructureFactor_Range"],
        "GenericConnectionsFiles=7 " + " ".join("H_"+name+".dat" for name in COUPLINGS),
        "Metropolis_Algo=1", "Cooling=3", "Read_Seed_from_file=0",
        "# Replica_Info gives the number of sets, replicas per set and swap interval.",
        f"Replica_Info={sets} {replicas} {interval}",
        "Replica_Temperatures=" + " ".join(map(str, temperatures)),
    ]
    mc_keys = ["RandomSeed", "Boltzman_constant", "NProcessors", "Parallel_Mode", "WindowSize", "MaxMCsweeps",
               "Last_n_sweeps_for_measurement", "Measurement_after_each_m_sweeps", "EnergyCheckGap", "ProgressGap",
               "SavingMicroscopicStates", "NoOfMicroscopicStates", "Correlation_Mode"]
    input_lines += [f"{key}={p[key]}" for key in mc_keys]
    (output / "input.inp").write_text("\n".join(input_lines)+"\n")
    if overrides:
        lines = []
        for key, value in p.items():
            if key in ("Replica_Info", "Temperatures"):
                value = " ".join(map(str, value))
            lines.append(f"{key}={value}")
        snapshot = "\n".join(lines)+"\n"
    else:
        snapshot = Path(config).read_text()
    (output / "parameters_used.inp").write_text(snapshot)
    summary = {"shape_cells": lengths, "number_of_cells": cells, "number_of_sites": sites,
               "representation": "O3", "spin_length": p["S"], "parameter_status": p["ParameterStatus"],
               "energy_units": p["Energy_units"], "boundaries": boundaries, "counts": dict(counts),
               "exchange_bonds": sum(counts[name] for name in COUPLINGS[:5]),
               "connection_terms": 3*sum(counts[name] for name in COUPLINGS[:5])+sites,
               "couplings": {name: p[name] for name in COUPLINGS}, "temperatures": temperatures,
               "mc_mode": "standard" if replicas == 1 else "PTMC", "replica_sets": sets, "replicas_per_set": replicas,
               "basis_sha256": hashlib.sha256((HERE/"basis.dat").read_bytes()).hexdigest(),
               "unit_cell_bonds_sha256": hashlib.sha256((HERE/"unit_cell_bonds.dat").read_bytes()).hexdigest()}
    (output / "model_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=HERE/"model_parameters.inp",
                        help="base parameters (default model_parameters.inp)")
    parser.add_argument("--output", type=Path, help="destination (default a fresh generated/LaXLbXLc_* directory)")
    parser.add_argument("--force", action="store_true", help="replace generated inputs, but never a directory containing run results")
    parser.add_argument("--size", nargs=3, metavar=("La", "Lb", "Lc"), help="unit cells along a, b, c")
    parser.add_argument("--boundaries", nargs=3, choices=["PBC", "OBC"], help="boundaries along a, b, c")
    parser.add_argument("--temperatures", nargs="+", metavar="T",
                        help="standard MC visits temperatures in order. PTMC requires an increasing ladder")
    for key in ["La", "Lb", "Lc", "S"] + COUPLINGS:
        parser.add_argument("--"+key, metavar="VALUE", help=f"override {key}")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override any config entry, e.g. --set NProcessors=8 (repeatable)")
    args = parser.parse_args()
    changes = {}
    if args.size:
        changes.update(zip(["La", "Lb", "Lc"], args.size))
    if args.boundaries:
        changes.update(zip(["Boundary_a", "Boundary_b", "Boundary_c"], args.boundaries))
    if args.temperatures:
        changes["Temperatures"] = " ".join(args.temperatures)
    for key in ["La", "Lb", "Lc", "S"] + COUPLINGS:
        value = getattr(args, key)
        if value is not None:
            changes[key] = value
    for entry in args.set:
        key, equal, value = entry.partition("=")
        key, value = key.strip(), value.strip()
        if not equal or not key or not value or any(char in value for char in "#\r\n"):
            parser.error(f"Expected --set KEY=VALUE, received {entry!r}")
        if key in changes:
            parser.error(f"Multiple overrides for {key}")
        changes[key] = value
    # Retain the original command for refreshing the supplied example.
    if args.force and args.output is None:
        args.output = HERE / "input_files"
    try:
        summary = generate(args.config, args.output, args.force, changes)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Prepared {summary['number_of_cells']} unit cells, {summary['number_of_sites']} O3 spins, "
          f"{summary['exchange_bonds']} exchange bonds, {summary['connection_terms']} operator terms.")
    print(f"Parameter status: {summary['parameter_status']}")
    if args.output is not None:
        print("Input directory", args.output.resolve())


if __name__ == "__main__":
    main()
