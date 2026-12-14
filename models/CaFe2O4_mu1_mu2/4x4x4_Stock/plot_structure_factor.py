#!/usr/bin/env python3
"""Plot one H, K or L plane from the MC structure factor text file or combined CSV."""
import argparse
import math
from pathlib import Path

import numpy as np


# (x, y) for each fixed coordinate, with the later axis in H < K < L on y.
PLANES = {"H": ("K", "L"), "K": ("H", "L"), "L": ("H", "K")}
COLUMNS = {"total": "S_total", "xx": "Sxx", "yy": "Syy", "zz": "Szz"}


def read_slice(path, axis, value, component, temperature=None):
    """Read only the requested plane. Both file formats label their columns."""
    xaxis, yaxis = PLANES[axis]
    column = COLUMNS[component]
    points = {}
    available = set()
    temps = set()
    selected_T = None
    selected_q = None
    with path.open() as stream:
        first = stream.readline().strip()
        if first.startswith("#"):
            header = first.split()
            file_T = float(header[header.index("T")+1])
            names = stream.readline().lstrip("#").split()
            delimiter = None
        else:
            names = first.split(",")
            delimiter = ","
            tcol = names.index("T")
        fixed, ix, iy, ic = [names.index(key) for key in (axis, xaxis, yaxis, column)]
        for line in stream:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = line.split(delimiter)
            T = file_T if delimiter is None else float(row[tcol])
            temps.add(T)
            if temperature is not None and not math.isclose(T, temperature, abs_tol=1e-12):
                continue
            if selected_T is not None and selected_T != T:
                raise ValueError("Several temperatures found. Select one with --temperature, e.g. --temperature 0.01")
            selected_T = T
            q = float(row[fixed])
            available.add(q)
            # Accept a grid coordinate rounded to six decimal places (e.g. 5/6).
            if not math.isclose(q, value, rel_tol=0, abs_tol=5e-7 + 1e-14):
                continue
            if selected_q is not None and q != selected_q:
                raise ValueError(f"Several {axis} planes match. Specify more decimal places.")
            selected_q = q
            x, y, intensity = float(row[ix]), float(row[iy]), float(row[ic])
            if not all(map(math.isfinite, (x, y, intensity))) or intensity < 0:
                raise ValueError("Invalid momentum or intensity in " + path.name)
            if (x, y) in points:
                raise ValueError(f"Duplicate point at {xaxis}={x}, {yaxis}={y}")
            points[x, y] = intensity

    if not temps:
        raise ValueError("No structure factor data found")
    if selected_T is None:
        raise ValueError("Choose --temperature from " + ", ".join(map(str, sorted(temps))))
    if not points:
        nearest = min(available, key=lambda q: abs(q-value))
        raise ValueError(f"{axis}={value:.15g} is off the grid. Nearest saved plane is {axis}={nearest:.15g}")
    if abs(selected_q-value) > 1e-10:
        print(f"Using saved plane {axis}={selected_q:.15g} for rounded input {value:.15g}")
    xs = np.array(sorted({x for x, y in points}))
    ys = np.array(sorted({y for x, y in points}))
    if min(len(xs), len(ys)) < 2:
        raise ValueError(f"Need at least two values of both {xaxis} and {yaxis} for a 2D plot")
    if len(points) != len(xs)*len(ys):
        raise ValueError("Incomplete momentum grid in selected plane")
    grid = np.array([[points[x, y] for x in xs] for y in ys])
    return xs, ys, grid, selected_T


def plot_slice(args):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.ticker import MaxNLocator

    axis, value = args.fix
    axis, value = axis.upper(), float(value)
    if axis not in PLANES or not math.isfinite(value):
        raise ValueError("Use --fix H, K or L followed by a finite number")
    xaxis, yaxis = PLANES[axis]
    x, y, data, T = read_slice(args.file, axis, value, args.component, args.temperature)

    low, high = args.vmin, args.vmax
    if args.log:
        if not np.any(data > 0):
            raise ValueError("All intensities are zero. Omit --log for this plane.")
        if low is None:
            low = data[data > 0].min()
        if low <= 0:
            raise ValueError("--log requires a positive --vmin")
    elif low is None:
        low = 0
    if high is None:
        high = data.max()
        if high == low:
            high = 10*low if low else 1
    if not math.isfinite(low) or not math.isfinite(high) or low >= high:
        raise ValueError("The color limits must be finite with vmin < vmax")
    norm = LogNorm(low, high, clip=True) if args.log else Normalize(low, high, clip=True)

    # Each colored tile is centered on one measured momentum. No smoothing.
    size = (7.8, 6.3)
    if len(x) > 2*len(y):
        size = (10, 4.9)
    elif len(y) > 2*len(x):
        size = (7.8, 9.5)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.18, h_pad=0.18)
    image = ax.pcolormesh(x, y, data, cmap=args.cmap, norm=norm, shading="nearest", rasterized=True)
    label = r"$S_{\mathrm{total}}$" if args.component == "total" else r"$S^{"+args.component+"}$"
    ax.set_title(f"Static spin structure factor    {label}", loc="left", fontsize=15, pad=15)
    ax.set_title(f"{axis} = {value:g}    |    T = {T:g}", loc="right", fontsize=12, pad=15)
    ax.set_xlabel(f"{xaxis} (r.l.u.)", fontsize=12)
    ax.set_ylabel(f"{yaxis} (r.l.u.)", fontsize=12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(direction="out", length=5)
    bar = fig.colorbar(image, ax=ax, pad=0.025, aspect=28)
    bar.set_label(label + ("  (log scale)" if args.log else ""), fontsize=12)
    def show_point(a, b):
        i = np.argmin(abs(x-a))
        j = np.argmin(abs(y-b))
        return f"{xaxis}={x[i]:g}  {yaxis}={y[j]:g}  {COLUMNS[args.component]}={data[j,i]:.7g}"

    ax.format_coord = show_point
    print(f"{axis}={value:g}, T={T:g}, {len(x)} x {len(y)} points, {COLUMNS[args.component]} maximum = {data.max():.8g}")
    if args.output:
        fig.savefig(args.output, dpi=200)
        print("Saved", args.output)
    else:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="StaticStructureFactor_*.txt or StructureFactor_components.csv")
    parser.add_argument("--fix", nargs=2, metavar=("AXIS", "VALUE"), default=("K", "0"),
                        help="fixed coordinate in r.l.u., may be rounded to six decimal places (default K 0)")
    parser.add_argument("--temperature", "-T", type=float, help="choose a temperature for combined CSV files")
    parser.add_argument("--component", "-c", choices=COLUMNS, default="total", help="default total")
    parser.add_argument("--log", action="store_true", help="use a logarithmic color scale")
    parser.add_argument("--vmin", type=float, help="lower color limit")
    parser.add_argument("--vmax", type=float, help="upper color limit")
    parser.add_argument("--cmap", default="inferno", help="Matplotlib colormap")
    parser.add_argument("--output", "-o", type=Path, help="save a PNG, PDF or SVG instead of opening a window")
    args = parser.parse_args()
    if args.output:
        if args.output.suffix.lower() not in (".png", ".pdf", ".svg"):
            parser.error("Use .png, .pdf or .svg for the plot")
        import matplotlib
        matplotlib.use("Agg")
    try:
        plot_slice(args)
    except (OSError, ValueError, IndexError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
