"""Run with python -m unittest -v test_plot_spins in the model directory."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

import generate_inputs as model
from plot_spins import read_lattice, read_spins, visible_bonds


class SpinViewerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_non_cubic_lattice(self):
        # Place a distinct spin on Fe6 of cell (1, 1, 1), with file rows reversed.
        snapshot = self.folder / "LocalObs.txt"
        with snapshot.open("w") as stream:
            for site in reversed(range(96)):
                xyz = "1 0 2 0 3 0" if site == 77 else "0 0 0 0 1 0"
                stream.write(f"{site} {xyz} 0 0 0 0 0 0\n")
        spins = read_spins(snapshot)
        shape, indices, positions, moments = read_lattice(self.folder, (2, 3, 2), spins)
        np.testing.assert_array_equal(indices[77], [1, 1, 1, 6, 1])
        np.testing.assert_allclose(positions[77], [1.420*9.230, 1.750*3.024, 1.892*10.705])
        np.testing.assert_array_equal(moments[77], [1, 3, -2])
        np.testing.assert_array_equal(moments[0], [0, 1, 0])
        np.testing.assert_array_equal(indices[95], [1, 2, 1, 8, 1])

        # Compare the reconstructed sites with all 96 positions from the input generator.
        model.generate(model.HERE / "model_parameters.inp", self.folder,
                       overrides={"La": "2", "Lb": "3", "Lc": "2", "J22": "0", "J1b": "1",
                                  "Boundary_b": "PBC"})
        saved = read_lattice(self.folder, None, spins)
        self.assertEqual(saved[0], shape)
        np.testing.assert_array_equal(saved[1], indices)
        np.testing.assert_allclose(saved[2], positions)
        np.testing.assert_array_equal(saved[3], moments)
        active = set(visible_bonds(self.folder, indices, set(spins), "active"))
        self.assertIn((0, 16), active)
        self.assertNotIn((32, 0), active)  # periodic image along b
        self.assertNotIn((1, 6), active)  # J22 is zero
        self.assertIn((1, 6), set(visible_bonds(self.folder, indices, set(spins), "all")))

        path = self.folder / "Coordinates.dat"
        lines = path.read_text().splitlines()
        lines[1] = lines[1].replace("0 0 0 0 1 1 ", "0 0 0 0 6 1 ")
        path.write_text("\n".join(reversed(lines)))
        with self.assertRaisesRegex(ValueError, "Site 0 disagrees"):
            read_lattice(self.folder, None, spins)

    def test_angles_and_invalid_ids(self):
        path = self.folder / "ThetaPhi.txt"
        path.write_text(f"0 {math.pi/2} {math.pi/2} 2.5\n" + "".join(
            f"{i} 0 0 1\n" for i in range(1, 8)))
        spins = read_spins(path)
        moments = read_lattice(self.folder, (1, 1, 1), spins)[3]
        np.testing.assert_allclose(moments[0], [0, 0, -2.5], atol=1e-14)
        with self.assertRaisesRegex(ValueError, "Need site IDs"):
            read_lattice(self.folder, (1, 1, 2), spins)
        path.write_text("0 0 0 1\n0 0 0 1\n")
        with self.assertRaisesRegex(ValueError, "duplicate site"):
            read_spins(path)


if __name__ == "__main__":
    unittest.main()
