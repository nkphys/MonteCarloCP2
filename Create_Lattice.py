#!/usr/bin/env python3
"""Write nearest-neighbour 2D/3D inputs for the generic MonteCarloCP2 engine."""
import argparse
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lx", type=int, required=True)
    parser.add_argument("--ly", type=int, required=True)
    parser.add_argument("--lz", type=int, default=1, help="1 for a 2D lattice")
    for axis in "xyz":
        parser.add_argument("--bc-" + axis, choices=["PBC", "OBC"], default="PBC")
        parser.add_argument("--j" + axis, type=float, default=1.0)
    parser.add_argument("--representation", choices=["O3", "O2", "CP2"], default="O3")
    parser.add_argument("--spin", type=float, default=1.0, help="O3/O2 spin length; CP2 uses normalized spin-1 states")
    parser.add_argument("--field-z", type=float, default=0.0, help="coefficient h in -h Sz")
    parser.add_argument("--single-ion", type=float, default=0.0, help="coefficient D in D Sz2")
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.5, 0.8, 1.2, 1.8])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--parallel-mode", choices=["serial", "sites", "replicas"], default="replicas")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true", help="replace existing generated input files")
    args = parser.parse_args()
    lengths = [args.lx, args.ly, args.lz]
    couplings = [args.jx, args.jy, args.jz]
    boundaries = [args.bc_x, args.bc_y, args.bc_z]
    if any(length <= 0 for length in lengths) or args.threads <= 0:
        parser.error("Lengths and threads must be positive")
    numbers = couplings + args.temperatures + [args.spin, args.field_z, args.single_ion]
    if not all(math.isfinite(number) for number in numbers):
        parser.error("All numerical parameters must be finite")
    if args.spin <= 0 or any(T <= 0 for T in args.temperatures):
        parser.error("Spin length and temperatures must be positive")
    if args.representation == "CP2" and args.spin != 1:
        parser.error("CP2 uses spin-1 operator expectations; use --spin 1")
    # A length-two periodic direction has two distinct periodic bonds between a pair.
    # Keep both: this is the usual positive-direction periodic lattice sum.
    names = ["H_lattice.dat", "SiteTags_lattice.dat", "Coordinates_lattice.dat", "input_lattice.inp"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (args.output_dir / name).exists() and not args.force:
            parser.error(str(args.output_dir / name) + " exists; choose another directory or use --force")

    def site_index(x, y, z):
        return x + args.lx * (y + args.ly * z)

    bond_count = 0
    with (args.output_dir / names[0]).open("w") as bonds, \
         (args.output_dir / names[1]).open("w") as tags, \
         (args.output_dir / names[2]).open("w") as coords:
        coords.write("#site x y z\n")
        for z in range(args.lz):
            for y in range(args.ly):
                for x in range(args.lx):
                    site = site_index(x, y, z)
                    tags.write(f"{site} {args.representation} {args.spin:.17g}\n")
                    coords.write(f"{site} {x} {y} {z}\n")
                    for axis in range(3):
                        if lengths[axis] == 1 or couplings[axis] == 0:
                            continue
                        neighbour = [x, y, z]
                        neighbour[axis] += 1
                        if neighbour[axis] == lengths[axis]:
                            if boundaries[axis] == "OBC":
                                continue
                            neighbour[axis] = 0
                        other = site_index(*neighbour)
                        for op in ["Sx", "Sy", "Sz"]:
                            bonds.write(f"2 {op} {op} {site} {other} {couplings[axis]:.17g}\n")
                        bond_count += 1
                    if args.field_z != 0:
                        bonds.write(f"1 Sz {site} {-args.field_z:.17g}\n")
                    if args.single_ion != 0:
                        bonds.write(f"1 Sz2 {site} {args.single_ion:.17g}\n")
    nsites = args.lx * args.ly * args.lz
    temperatures = " ".join(f"{T:.17g}" for T in args.temperatures)
    text = f"""# Generated {args.lx} x {args.ly} x {args.lz}, {args.representation}
# H = sum_<ij> J_ij <S_i>.<S_j> - h sum_i <Sz_i> + D sum_i <Sz_i^2>
# CP2 samples product-state energies, not an exact quantum thermal trace.
Nsites={nsites}
File_SiteTags=SiteTags_lattice.dat
File_Coordinates=Coordinates_lattice.dat
GenericConnectionsFiles=1 H_lattice.dat
RandomSeed=1
Boltzman_constant=1.0
Metropolis_Algo=1
Cooling=3
Replica_Info=1 {len(args.temperatures)} 10
Replica_Temperatures={temperatures}
NProcessors={args.threads}
Parallel_Mode={args.parallel_mode}
WindowSize=0.2
MaxMCsweeps=20000
Last_n_sweeps_for_measurement=1000
Measurement_after_each_m_sweeps=5
Correlation_Mode=none
EnergyCheckGap=1000
ProgressGap=1000
SavingMicroscopicStates=1
NoOfMicroscopicStates=2
Read_Seed_from_file=0
"""
    (args.output_dir / names[3]).write_text(text)
    print(f"Wrote {nsites} sites and {bond_count} bonds to {args.output_dir}")
    print("Run MC_CP2 input_lattice.inp from that directory.")


if __name__ == "__main__":
    main()
