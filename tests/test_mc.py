#!/usr/bin/env python3
"""Numerical, parallel, geometry, and equilibrium checks; all runs use temporary directories."""
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def run(command, cwd):
    result = subprocess.run([str(item) for item in command], cwd=cwd, text=True, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"{command} failed:\n{result.stdout}\n{result.stderr}")
    return result


def change_input(directory, **values):
    file = directory / "input_lattice.inp"
    text = file.read_text()
    for key, value in values.items():
        lines = text.splitlines()
        lines = [line for line in lines if line.partition("=")[0].strip() != key]
        text = "\n".join(lines) + f"\n{key}={value}\n"
    file.write_text(text)


def table(path):
    return [[float(value) for value in line.split()] for line in path.read_text().splitlines() if line and not line.startswith("#")]


class MonteCarloTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="mc-check-")
        cls.work = Path(cls.temp.name)
        cls.binary = cls.work / "MC_CP2"
        cls.check = cls.work / "check_engine"
        cls.serial = cls.work / "MC_serial"
        compiler = os.environ.get("CXX", "g++")
        flags = os.environ.get("MC_TEST_FLAGS", "-O2").split()
        for source, binary, omp in [("main.cpp", cls.binary, True), ("tests/check_engine.cpp", cls.check, True), ("main.cpp", cls.serial, False)]:
            command = [compiler, "-std=c++11", *flags, "-I", ROOT]
            if omp:
                command += ["-fopenmp"]
            run(command + [ROOT / source, "-o", binary], ROOT)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def generate(self, name, representation="O3", shape=(4, 3, 1), mode="sites", temperatures=(0.5, 1.2)):
        directory = self.work / name
        run(["python3", ROOT / "Create_Lattice.py", "--lx", shape[0], "--ly", shape[1], "--lz", shape[2],
             "--representation", representation, "--parallel-mode", mode, "--threads", 4,
             "--temperatures", *temperatures, "--output-dir", directory], ROOT)
        change_input(directory, MaxMCsweeps=30, Last_n_sweeps_for_measurement=3,
                     EnergyCheckGap=1, ProgressGap=10, SavingMicroscopicStates=1, NoOfMicroscopicStates=1)
        return directory

    def test_reference_energies_2d_3d(self):
        for rep in ["O3", "O2", "CP2"]:
            for dimension, shape in [(2, (4, 3, 1)), (3, (3, 3, 3))]:
                for mode in ["sites", "replicas"]:
                    with self.subTest(rep=rep, dimension=dimension, mode=mode):
                        directory = self.generate(f"reference_{rep}_{dimension}_{mode}", rep, shape, mode)
                        with (directory / "H_lattice.dat").open("a") as terms:
                            terms.write("3 Sx Sz Sy 0 0 1 0.12\n4 Sx Sy Sz Sx 0 1 2 3 -0.04\n")
                            terms.write("2 Sp Sm 0 2 0.3\n2 Sm Sp 0 2 0.3\n1 Sz2 1 0.1\n")
                            if rep == "CP2":
                                terms.write("2 Qyz Qxz 0 2 0.17\n2 iSy iQyz 0 1 0.2\n1 d3 1 0.1\n")
                        run([self.check, "input_lattice.inp"], directory)
                        self.assertEqual([row[3] for row in table(directory / "Thermodynamics.txt")], [3, 3])
                        self.assertFalse(list(directory.glob("Real_space_corr*")))

    def test_mixed_sites(self):
        directory = self.generate("mixed", shape=(3, 3, 3))
        with (directory / "SiteTags_lattice.dat").open("w") as tags:
            for site in range(27):
                tags.write(f"{site} {['O3', 'CP2', 'O2'][site % 3]} 1\n")
        run([self.check, "input_lattice.inp"], directory)

    def test_boundary_and_bond_counts(self):
        directory = self.work / "boundaries"
        run(["python3", ROOT / "Create_Lattice.py", "--lx", 3, "--ly", 4, "--lz", 5,
             "--bc-x", "OBC", "--bc-z", "OBC", "--output-dir", directory], ROOT)
        # x: (3-1)*4*5, y: 3*4*5, z: 3*4*(5-1), three components per bond.
        rows = (directory / "H_lattice.dat").read_text().splitlines()
        self.assertEqual(len(rows), 3 * (40 + 60 + 48))
        coords = table(directory / "Coordinates_lattice.dat")
        self.assertEqual(coords[-1], [59, 2, 3, 4])
        for row in rows:
            _, _, _, i, j, _ = row.split()
            xi, yi, zi = coords[int(i)][1:]
            xj, yj, zj = coords[int(j)][1:]
            distance = abs(xi-xj) + min(abs(yi-yj), 4-abs(yi-yj)) + abs(zi-zj)
            self.assertEqual(distance, 1)
        thin = self.generate("length_two", shape=(2, 1, 1))
        self.assertEqual(len((thin / "H_lattice.dat").read_text().splitlines()), 6)
        duplicate = subprocess.run(["python3", str(ROOT / "Create_Lattice.py"), "--lx", "2", "--ly", "1", "--output-dir", str(thin)], capture_output=True)
        self.assertNotEqual(duplicate.returncode, 0)

    def test_replica_reproducibility(self):
        directory = self.generate("reproducible", representation="CP2", mode="replicas")
        run([self.binary, "input_lattice.inp"], directory)
        original = (directory / "Thermodynamics.txt").read_bytes()
        change_input(directory, NProcessors=1)
        run([self.binary, "input_lattice.inp"], directory)
        self.assertEqual(original, (directory / "Thermodynamics.txt").read_bytes())
        run([self.serial, "input_lattice.inp"], directory)
        self.assertEqual(original, (directory / "Thermodynamics.txt").read_bytes())

    def test_correlations_and_cooling(self):
        directory = self.generate("correlations", shape=(3, 2, 1), mode="serial", temperatures=(0.7,))
        change_input(directory, Correlation_Mode="full", Cooling=2, Temperature_Values="2 0.7 0.4")
        run([self.binary, "input_lattice.inp"], directory)
        full = [table(path) for path in sorted(directory.glob("Real_space_corr*"))]
        self.assertEqual(len(full), 2)
        self.assertEqual(len(list(directory.glob("MicrostateNo_0_LocalObs*"))), 2)
        for rows in full:
            self.assertEqual(len(rows), 36)
            for i in range(6):
                self.assertAlmostEqual(rows[i * 6 + i][2], 1, places=10)
        stats = (directory / "Thermodynamics.txt").read_bytes()
        (directory / "pairs.dat").write_text("0 0\n0 2\n4 5\n")
        change_input(directory, Correlation_Mode="pairs", File_CorrelationPairs="pairs.dat")
        run([self.binary, "input_lattice.inp"], directory)
        self.assertEqual(stats, (directory / "Thermodynamics.txt").read_bytes())
        for old, path in zip(full, sorted(directory.glob("Real_space_corr*"))):
            self.assertEqual(table(path), [old[0], old[2], old[29]])
        change_input(directory, Cooling=0, Temperature=0.7, Correlation_Mode="none", SavingMicroscopicStates=0)
        for path in directory.glob("Microstate*"):
            path.unlink()
        run([self.binary, "input_lattice.inp"], directory)
        self.assertFalse(list(directory.glob("Microstate*")))
        self.assertEqual(len(table(directory / "Thermodynamics.txt")), 1)

    def test_validation(self):
        directory = self.generate("invalid")
        original = (directory / "input_lattice.inp").read_text()
        for key, value in [("WindowSize", 0), ("NProcessors", 0), ("Replica_Temperatures", "0 1"),
                           ("Last_n_sweeps_for_measurement", 300), ("Read_Seed_from_file", 1)]:
            with self.subTest(key=key):
                (directory / "input_lattice.inp").write_text(original)
                change_input(directory, **{key: value})
                result = subprocess.run([self.binary, "input_lattice.inp"], cwd=directory, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
        (directory / "input_lattice.inp").write_text(original)
        for term in ["2 Sx Sx 0 999 1\n", "1 Unknown 0 1\n", "1 Qyz 0 1\n", "1 Sp 0 1\n"]:
            (directory / "H_lattice.dat").write_text(term)
            result = subprocess.run([self.binary, "input_lattice.inp"], cwd=directory, capture_output=True)
            self.assertNotEqual(result.returncode, 0)

    def test_field_equilibrium(self):
        # Exact classical single-site results, averaged over independent sites and time.
        # O3: Z is proportional to sinh(a)/a. CP2 Haar measure: Z proportional to (cosh(a)-1)/a^2.
        a = 1.3 / 0.7
        expected = {"O3": 1 / math.tanh(a) - 1/a, "CP2": 1 / math.tanh(a/2) - 2/a}
        for rep in ["O3", "CP2"]:
            with self.subTest(rep=rep):
                directory = self.generate("field_" + rep, representation=rep, shape=(16, 16, 1), mode="serial", temperatures=(0.7,))
                (directory / "H_lattice.dat").write_text("".join(f"1 Sz {i} -1.3\n" for i in range(256)))
                change_input(directory, WindowSize=1, MaxMCsweeps=4000, Last_n_sweeps_for_measurement=1000,
                             Measurement_after_each_m_sweeps=1, EnergyCheckGap=500, SavingMicroscopicStates=0)
                run([self.binary, "input_lattice.inp"], directory)
                row = table(directory / "Thermodynamics.txt")[0]
                self.assertAlmostEqual(row[8], expected[rep], delta=0.015)
                self.assertAlmostEqual(row[4], -1.3 * row[8], places=9)
                self.assertAlmostEqual(row[6], 0, delta=0.015)
                self.assertAlmostEqual(row[7], 0, delta=0.015)
                print(f"{rep} field: measured <Sz>={row[8]:.6f}, exact={expected[rep]:.6f}")

    def test_o3_dimer_equilibrium(self):
        directory = self.generate("dimers", shape=(8, 8, 1), mode="sites", temperatures=(0.7,))
        with (directory / "H_lattice.dat").open("w") as terms:
            for i in range(0, 64, 2):
                for op in ["Sx", "Sy", "Sz"]:
                    terms.write(f"2 {op} {op} {i} {i+1} 1.0\n")
        change_input(directory, WindowSize=1, MaxMCsweeps=6000, Last_n_sweeps_for_measurement=2000,
                     Measurement_after_each_m_sweeps=1, EnergyCheckGap=500, SavingMicroscopicStates=0)
        run([self.binary, "input_lattice.inp"], directory)
        measured = table(directory / "Thermodynamics.txt")[0][4]
        expected = -0.5 * (1/math.tanh(1/0.7) - 0.7)
        self.assertAlmostEqual(measured, expected, delta=0.015)
        print(f"O3 dimers: measured E/N={measured:.6f}, exact={expected:.6f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
