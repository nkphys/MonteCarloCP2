#!/usr/bin/env python3
"""Plot a CaFe2O4 LocalObs or O3 ThetaPhi microstate on the eight-Fe crystal lattice."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

# The viewer can also be copied into a run directory below the model.
for folder in Path(__file__).resolve().parents:
    if (folder / "generate_inputs.py").is_file() and (folder / "basis.dat").is_file():
        sys.path.insert(0, str(folder))
        break
else:
    raise SystemExit("Keep plot_spins.py in the CaFe2O4 model directory or one of its "
                     "subdirectories so it can find generate_inputs.py and basis.dat.")

from generate_inputs import LATTICE, read_basis, read_bonds


def rows(path):
    with path.open() as stream:
        for line in stream:
            fields = line.partition("#")[0].split()
            if fields:
                yield fields


def read_spins(path):
    # Use the site ID even when a file has been sorted into a different order.
    spins = {}
    for row in rows(path):
        site = int(row[0])
        if site < 0 or site in spins:
            raise ValueError(f"Invalid or duplicate site {site} in {path.name}")
        if len(row) in (13, 19):  # LocalObs, real parts of Sx, Sy, Sz
            sx, sy, sz = float(row[1]), float(row[3]), float(row[5])
        elif len(row) == 4:  # O3/O2 ThetaPhi, angles in radians
            theta, phi, moment = map(float, row[1:])
            if moment < 0 or not all(map(math.isfinite, (theta, phi, moment))):
                raise ValueError(f"Invalid angles or moment at site {site}")
            sx = moment * math.sin(theta) * math.cos(phi)
            sy = moment * math.sin(theta) * math.sin(phi)
            sz = moment * math.cos(theta)
        else:
            raise ValueError(f"Site {site} needs a LocalObs row or an O3 ThetaPhi row. For CP2 use LocalObs.")
        if not all(map(math.isfinite, (sx, sy, sz))):
            raise ValueError(f"Nonfinite spin at site {site}")
        spins[site] = (sx, sy, sz)
    if not spins:
        raise ValueError(f"No spins in {path}")
    return spins


def read_lattice(directory, size, spins):
    """Return rows ordered by simulation site, with crystal positions and moments."""
    coords = {}
    path = directory / "Coordinates.dat"
    if path.exists():
        for row in rows(path):
            if len(row) != 12:
                raise ValueError(f"Expected twelve columns in {path}")
            site, ia, ib, ic, fe, family = map(int, row[:6])
            if site in coords or min(site, ia, ib, ic) < 0:
                raise ValueError(f"Duplicate or invalid coordinate at site {site}")
            coords[site] = (ia, ib, ic, fe, family, *map(float, row[9:12]))
        if not coords:
            raise ValueError(f"No coordinates in {path}")
        shape = tuple(1 + max(r[k] for r in coords.values()) for k in range(3))
        if size is not None and tuple(size) != shape:
            raise ValueError(f"--size disagrees with Coordinates.dat {shape}")
        size = shape
    elif size is None:
        summary = directory / "model_summary.json"
        if not summary.exists():
            raise ValueError("Supply --size La Lb Lc or place Coordinates.dat beside the microstate")
        size = json.loads(summary.read_text())["shape_cells"]

    if len(size) != 3 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError("Expected three positive integer cell counts")
    La, Lb, Lc = size
    count = 8 * La * Lb * Lc
    if len(spins) != count or max(spins) >= count:
        raise ValueError(f"Need site IDs 0 to {count-1} for {La} x {Lb} x {Lc} cells. Found {len(spins)} spins.")
    if coords and (len(coords) != count or max(coords) >= count):
        raise ValueError("Coordinates.dat does not cover exactly the required site IDs")

    basis = read_basis()
    indices = np.empty((count, 5), dtype=int)
    positions = np.empty((count, 3))
    moments = np.empty((count, 3))
    for site in range(count):
        # Invert site = (Fe-1) + 8*(ia + La*(ib + Lb*ic)).
        cell = site // 8
        fe = site % 8 + 1
        ia = cell % La
        ib = (cell // La) % Lb
        ic = cell // (La * Lb)
        (fa, fb, fc), family = basis[fe]
        index = (ia, ib, ic, fe, family)
        xyz = ((ia+fa)*LATTICE[0], (ib+fb)*LATTICE[1], (ic+fc)*LATTICE[2])
        if coords:
            saved = coords[site]
            if saved[:5] != index or not all(math.isclose(x, y, abs_tol=1e-7)
                                             for x, y in zip(saved[5:], xyz)):
                raise ValueError(f"Site {site} disagrees with the Fe basis or unit-cell numbering in {path}")
            xyz = saved[5:]
        indices[site] = index
        positions[site] = xyz
        sx, sy, sz = spins[site]
        moments[site] = (sx, sz, -sy)  # spin x || a, z || b, y || -c
    return tuple(size), indices, positions, moments


def visible_bonds(directory, indices, selected, mode):
    # Only draw endpoints in the displayed crystal. Never connect opposite faces
    # with a long line when a periodic bond goes to an image outside the box.
    path = directory / "Bonds.dat"
    if path.exists():
        for row in rows(path):
            i, j = int(row[0]), int(row[1])
            if not (0 <= i < len(indices) and 0 <= j < len(indices)):
                raise ValueError(f"Invalid bond endpoints {i}, {j} in {path}")
            if i not in selected or j not in selected:
                continue
            if mode == "active" and float(row[9]) == 0:
                continue
            shift = tuple(map(int, row[5:8]))
            if tuple(indices[j, :3] - indices[i, :3]) == shift:
                yield i, j
    else:
        # Recreate the finite network when the snapshot was copied without Bonds.dat.
        sites = {tuple(indices[i, :4]): i for i in selected}
        bonds = read_bonds()
        for (ia, ib, ic, fe), i in sites.items():
            for alpha, beta, da, db, dc, name in bonds:
                if alpha == fe:
                    j = sites.get((ia+da, ib+db, ic+dc, beta))
                    if j is not None:
                        yield i, j


def draw(args, shape, indices, positions, moments, ids):
    import pyvista as pv

    p = pv.Plotter(window_size=(1400, 1100), off_screen=bool(args.output))
    p.set_background("#fafbfd")
    p.enable_parallel_projection()
    points = positions[ids]
    vectors = moments[ids]
    low = indices[ids, :3].min(axis=0) * LATTICE
    high = (indices[ids, :3].max(axis=0) + 1) * LATTICE
    box = pv.Box(bounds=np.column_stack((low, high)).ravel())
    p.add_mesh(box.extract_all_edges(), color="#8191a7", line_width=1.5, opacity=0.7)

    # The cell starts at the crystal translation, not at the first Fe position.
    if args.cell is None and args.layer is None and not args.no_box:
        cell = tuple(args.box) if args.box is not None else (0, 0, 0)
        origin = np.array(cell) * LATTICE
        bounds = np.column_stack((origin, origin + LATTICE)).ravel()
        edges = pv.Box(bounds=bounds).extract_all_edges()
        p.add_mesh(edges, color="#008368", line_width=4, lighting=False)
        dimensions = " x ".join(f"{x:.3f}" for x in LATTICE)
        p.add_text(f"Unit cell {cell}    |    {dimensions} Å",
                   position=(270, 44), font_size=11, color="#00765e")

    if args.bonds != "none":
        selected = set(ids)
        bonds = list(visible_bonds(args.file.parent, indices, selected, args.bonds))
        if bonds:
            lines = pv.PolyData()
            lines.points = positions
            lines.lines = np.array([[2, i, j] for i, j in bonds])
            p.add_mesh(lines, color="#738599", line_width=1.6, opacity=0.45, lighting=False)

    # One common scale preserves the relative lengths of unequal moments.
    max_spin = np.linalg.norm(moments, axis=1).max()
    scale = args.length / max_spin if max_spin else 0
    sites = pv.PolyData(points)
    atom = pv.Sphere(radius=0.19, theta_resolution=14, phi_resolution=14)
    p.add_mesh(sites.glyph(geom=atom, orient=False, scale=False), color="#374961", ambient=0.48)
    lengths = np.linalg.norm(vectors, axis=1)
    nonzero = lengths > 0
    if nonzero.any():
        # Center each arrow on its Fe position. The tail and tip are half a vector away.
        arrows = pv.PolyData(points[nonzero] - 0.5 * scale * vectors[nonzero])
        arrows["direction"] = vectors[nonzero]
        arrows["magnitude"] = lengths[nonzero]
        arrows["b_projection"] = vectors[nonzero, 1] / max_spin
        arrow = pv.Arrow(tip_length=0.32, tip_radius=0.129, shaft_radius=0.049,
                         tip_resolution=16, shaft_resolution=12)
        glyphs = arrows.glyph(geom=arrow, orient="direction", scale="magnitude", factor=scale)
        p.add_mesh(glyphs, scalars="b_projection", clim=(-1, 1), show_scalar_bar=False,
                   cmap=["#175dbe", "#6f819b", "#d8422b"], ambient=0.50, diffuse=0.55,
                   smooth_shading=True)
    # Match the saved PyVista orientation in (a,b,c). Keep the slight roll about b.
    view = np.array([0.15030845, 0.96689951, 0.20618611])
    up = np.array([0.98781346, -0.15540237, 0.00864157])
    view /= np.linalg.norm(view)
    right = np.cross(up, view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    center = (high + low) / 2
    span = high - low
    if args.labels or args.cell is not None:
        labels = [f"Fe{indices[i, 3]}  /  {i}" for i in ids]
        p.add_point_labels(points + 0.72*up - 0.48*right, labels, always_visible=True, show_points=False,
                           text_color="#1d314b", font_size=18, shape_color="white", shape_opacity=0.85)
    p.camera_position = [center + view * 3 * np.linalg.norm(span), center, up]
    # Scale with the projected size so other lattice dimensions also fit.
    p.camera.parallel_scale = 0.842025 * max(abs(up) @ span, (abs(right) @ span)*1100/1400)
    p.reset_camera_clipping_range()
    # Label each positive crystal axis with its direction in the spin frame.
    axes = p.add_axes(xlabel="a (x)", ylabel="b (z)", zlabel="c (-y)", color="#263751",
                      viewport=(0, 0, 0.19, 0.24))
    axes.GetYAxisCaptionActor2D().SetPosition(-48, -20)
    title = "CaFe2O4    |    " + " x ".join(map(str, shape)) + " cells"
    match = re.search(r"MicrostateNo_(\d+).*TemperatureValue([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)\.txt$",
                      args.file.name)
    if match:
        title += f"    |    T = {float(match[2]):g}    |    State {match[1]}"
    if args.cell is not None:
        title += f"    |    Cell {tuple(args.cell)}"
    if args.layer:
        title += f"    |    {args.layer[0]} = {args.layer[1]}"
    p.add_text(title, position=(0.027, 0.936), viewport=True, font_size=16, color="#182d49")
    subtitle = f"{len(ids)} Fe spins"
    if args.labels or args.cell is not None:
        subtitle += "    |    Fe label / global site ID"
    p.add_text(subtitle, position=(0.027, 0.898), viewport=True, font_size=11, color="#536a84")
    p.add_text("-b", position=(1060, 42), font_size=14, color="#175dbe")
    p.add_text("Spin projection", position=(1115, 44), font_size=11, color="#536a84")
    p.add_text("+b", position=(1305, 42), font_size=14, color="#d8422b")
    if args.output:
        p.show(screenshot=str(args.output))
        print("Saved", args.output)
    else:
        p.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="MicrostateNo_*_LocalObs_* or O3 _ThetaPhi_*.txt")
    parser.add_argument("--size", nargs=3, type=int, metavar=("La", "Lb", "Lc"),
                        help="full lattice dimensions if the coordinates and summary are missing")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--box", nargs=3, type=int, metavar=("IA", "IB", "IC"),
                           help="outline this unit cell in the full lattice (default 0 0 0)")
    selection.add_argument("--no-box", action="store_true", help="hide the unit cell outline")
    selection.add_argument("--cell", nargs=3, type=int, metavar=("IA", "IB", "IC"), help="show one labeled cell")
    selection.add_argument("--layer", nargs=2, metavar=("AXIS", "INDEX"), help="show a layer of cells, e.g. b 0")
    parser.add_argument("--labels", action="store_true", help="show Fe label and global site ID")
    parser.add_argument("--bonds", choices=["active", "all", "none"], default="active",
                        help="show nonzero exchange bonds, all geometric bonds, or no bonds")
    parser.add_argument("--length", type=float, default=2.25, help="maximum arrow length in angstroms")
    parser.add_argument("--output", type=Path, help="save a PNG instead of opening the interactive view")
    parser.add_argument("--csv", type=Path, help="also export the displayed positions and crystal spin components")
    args = parser.parse_args()
    if not math.isfinite(args.length) or args.length <= 0:
        parser.error("Use a positive arrow length")
    if args.output and args.output.suffix.lower() != ".png":
        parser.error("--output requires a .png path")
    if args.csv and args.csv.suffix.lower() != ".csv":
        parser.error("--csv requires a .csv path")
    try:
        spins = read_spins(args.file)
        shape, indices, positions, moments = read_lattice(args.file.parent, args.size, spins)
        if args.box is not None and any(i < 0 or i >= n for i, n in zip(args.box, shape)):
            parser.error(f"Box outside {shape} cells. Indices start at zero.")
        ids = np.arange(len(spins))
        if args.cell is not None:
            ids = ids[np.all(indices[:, :3] == args.cell, axis=1)]
        elif args.layer:
            axis, number = args.layer
            if axis not in ("a", "b", "c"):
                parser.error("Layer axis must be a, b or c")
            ids = ids[indices[:, "abc".index(axis)] == int(number)]
        if not len(ids):
            parser.error(f"Selection outside {shape} cells. Indices start at zero.")
        if args.csv:
            with args.csv.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow("site ia ib ic Fe family a_A b_A c_A Sa Sb Sc".split())
                for i in ids:
                    writer.writerow([i, *indices[i], *positions[i], *moments[i]])
        if args.bonds == "active" and not (args.file.parent / "Bonds.dat").exists():
            print("No Bonds.dat found. Showing all geometric bonds.")
            args.bonds = "all"
        print(f"Showing {len(ids)} of {len(spins)} sites on {shape} cells")
        draw(args, shape, indices, positions, moments, ids)
    except ImportError as error:
        parser.error(f"{error}. Use the viz environment or install pyvista and numpy.")
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
