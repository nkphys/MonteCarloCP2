#!/usr/bin/env python3
"""Compare end-to-end runtime against a separately compiled original executable."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--baseline", type=Path, required=True)
parser.add_argument("--updated", type=Path, default=ROOT / "MC_CP2")
parser.add_argument("--repeats", type=int, default=3)
args = parser.parse_args()
if args.repeats < 1:
    parser.error("--repeats must be positive")
executables = {"original": args.baseline.resolve(), "updated": args.updated.resolve()}
for binary in executables.values():
    if not binary.is_file():
        parser.error(str(binary) + " does not exist")
results = []
with tempfile.TemporaryDirectory(prefix="mc-benchmark-") as temp:
    for dimension, shape in [(2, (16, 16, 1)), (3, (8, 8, 8))]:
        for rep in ["O3", "CP2"]:
            directory = Path(temp) / f"{dimension}_{rep}"
            subprocess.run(["python3", str(ROOT / "Create_Lattice.py"), "--lx", str(shape[0]), "--ly", str(shape[1]),
                            "--lz", str(shape[2]), "--representation", rep, "--temperatures", "0.5", "0.8", "1.2", "1.8",
                            "--output-dir", str(directory)], check=True, stdout=subprocess.DEVNULL)
            text = (directory / "input_lattice.inp").read_text()
            text = text.replace("MaxMCsweeps=20000", "MaxMCsweeps=100")
            text = text.replace("Last_n_sweeps_for_measurement=1000", "Last_n_sweeps_for_measurement=3")
            text = text.replace("SavingMicroscopicStates=1", "SavingMicroscopicStates=0")
            text = text.replace("NoOfMicroscopicStates=2", "NoOfMicroscopicStates=0")
            text = text.replace("Correlation_Mode=none", "Correlation_Mode=full") + "\nSeed_file_name=unused\n"
            for threads in [1, 4]:
                (directory / "input_lattice.inp").write_text(text.replace("NProcessors=1", f"NProcessors={threads}"))
                entry = dict(dimension=dimension, shape=shape, representation=rep, threads=threads)
                for name, binary in executables.items():
                    timings = []
                    for repeat in range(args.repeats):
                        start = time.perf_counter()
                        subprocess.run([str(binary), "input_lattice.inp"], cwd=directory, check=True,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=300)
                        timings.append(time.perf_counter() - start)
                    entry[name] = statistics.median(timings)
                entry["speedup"] = entry["original"] / entry["updated"]
                results.append(entry)
print(json.dumps(results, indent=2))
