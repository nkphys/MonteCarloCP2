#!/usr/bin/env python3
"""Report A/B/G/FM order and the two family Sz^2 values in saved O3 snapshots."""
import argparse
import csv
import math
from pathlib import Path

from generate_inputs import data_rows, read_parameters


def analyze(directory):
    directory=Path(directory)
    p=read_parameters(directory/"parameters_used.inp")
    coordinates={int(row[0]):row for row in data_rows(directory/"Coordinates.dat")}
    expected=8*p["La"]*p["Lb"]*p["Lc"]
    if set(coordinates)!=set(range(expected)):
        raise ValueError("Coordinate site IDs do not cover the lattice")
    snapshots=sorted(directory.glob("MicrostateNo_*_LocalObs_*.txt"))
    if not snapshots:
        raise ValueError("No saved LocalObs snapshots in this directory")
    path=directory/"Snapshot_order_parameters.csv"
    with path.open("w",newline="") as output:
        writer=csv.writer(output)
        writer.writerow(["snapshot","abs_m_A","abs_m_B","abs_m_G","abs_m_FM","family1_mean_Sz2_over_S2","family2_mean_Sz2_over_S2"])
        for snapshot in snapshots:
            sums={name:[0.0,0.0,0.0] for name in ["A","B","G","FM"]}
            q={1:0.0,2:0.0}
            count={1:0,2:0}
            seen=set()
            for row in data_rows(snapshot):
                site=int(row[0])
                if site in seen or site not in coordinates or len(row)!=13:
                    raise ValueError("Invalid O3 snapshot row: "+str(snapshot))
                seen.add(site)
                coord=coordinates[site]
                alpha=int(coord[4]); family=int(coord[5]); ib=int(coord[2])
                spin=[float(row[1]),float(row[3]),float(row[5])]
                if not all(math.isfinite(value) for value in spin+[float(row[11])]):
                    raise ValueError("Nonfinite snapshot value")
                weights={"A":[1,-1,1,-1,-1,1,-1,1][alpha-1],
                         "B":[1,-1,1,-1,1,-1,1,-1][alpha-1],"G":(-1)**ib,"FM":1}
                for name in sums:
                    for k in range(3):
                        sums[name][k]+=weights[name]*spin[k]
                q[family]+=float(row[11])
                count[family]+=1
            if len(seen)!=expected:
                raise ValueError("Incomplete snapshot: "+str(snapshot))
            order=[math.sqrt(sum(v*v for v in sums[name]))/(expected*p["S"]) for name in ["A","B","G","FM"]]
            writer.writerow([snapshot.name]+order+[q[family]/(count[family]*p["S"]**2) for family in [1,2]])
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory",type=Path)
    args=parser.parse_args()
    try:
        path=analyze(args.run_directory)
    except (ValueError,OSError,KeyError,IndexError) as error:
        parser.error(str(error))
    print("Wrote",path)


if __name__=="__main__":
    main()
