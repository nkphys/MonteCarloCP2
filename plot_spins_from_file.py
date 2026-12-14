import numpy as np
import pyvista as pv

filename = "MicrostateNo_0_LocalObs_TemperatureSet0TemperatureValue0.0000100000.txt"

Lx = 8
# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
data = np.loadtxt(filename, comments="#", dtype=str)
#print(data)

# coordinates
pos = data[:, 0].astype(float)
x = (data[:, 0].astype(float))%Lx
y = (pos - x)/Lx
z = np.zeros_like(x, dtype=float)

print(pos)


# spin components from file
Sz = data[:, 5].astype(float)
Sx = data[:, 1].astype(float)
Sy = data[:, 3].astype(float)
Smag = Sz*Sz + Sx*Sx  +Sy*Sy

# Cartesian vectors for plotting: (Sx, Sy, Sz)
vectors = np.column_stack([Sx, Sy, Sz]).astype(float)

# --------------------------------------------------
# FIND THE SPIN AT (0,0) AND ROTATE IT TO +x
# --------------------------------------------------
mask00 = np.isclose(x, 0.0) & np.isclose(y, 0.0)
if not np.any(mask00):
    raise ValueError("No lattice point found at (0,0).")

s0 = vectors[mask00][0].copy()
n0 = np.linalg.norm(s0)
if n0 == 0.0:
    raise ValueError("Spin at (0,0) has zero magnitude, cannot define rotation.")

s0 = s0 / n0
target = np.array([1.0/np.sqrt(2), 1.0/np.sqrt(2), 0.0])

cross = np.cross(s0, target)
dot = np.dot(s0, target)
cross_norm = np.linalg.norm(cross)

if np.isclose(dot, 1.0):
    R = np.eye(3)

elif np.isclose(dot, -1.0):
    axis = np.array([0.0, 1.0, 0.0])
    if np.allclose(np.abs(s0), axis):
        axis = np.array([0.0, 0.0, 1.0])
    axis = axis - np.dot(axis, s0) * s0
    axis = axis / np.linalg.norm(axis)

    K = np.array([
        [0.0,      -axis[2],  axis[1]],
        [axis[2],   0.0,     -axis[0]],
        [-axis[1],  axis[0],  0.0]
    ])
    R = np.eye(3) + 2.0 * (K @ K)

else:
    axis = cross / cross_norm
    angle = np.arccos(np.clip(dot, -1.0, 1.0))

    K = np.array([
        [0.0,      -axis[2],  axis[1]],
        [axis[2],   0.0,     -axis[0]],
        [-axis[1],  axis[0],  0.0]
    ])
    R = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)

# rotate all spins
rotated_vectors = vectors @ R.T

# normalize directions, keep arrow lengths equal to |S|
norms = np.linalg.norm(rotated_vectors, axis=1)
norms[norms == 0.0] = 1.0
unit_vectors = rotated_vectors / norms[:, None]
scaled_vectors = unit_vectors * Smag[:, None]

# --------------------------------------------------
# RGB COLOR FROM ROTATED SPINS
# Requested mapping:
#   R <- Sz
#   G <- Sx
#   B <- Sy
# --------------------------------------------------
max_s = np.max(Smag)
if max_s == 0.0:
    max_s = 1.0

Sz_rot = rotated_vectors[:, 2] / max_s
Sx_rot = rotated_vectors[:, 0] / max_s
Sy_rot = rotated_vectors[:, 1] / max_s

rgb = np.column_stack([
    0.5 * (Sz_rot + 1.0),   # R from Sz
    0.5 * (Sx_rot + 1.0),   # G from Sx
    0.5 * (Sy_rot + 1.0)    # B from Sy
])
rgb = np.clip(rgb, 0.0, 1.0)

# --------------------------------------------------
# PLOT 1: ORIGINAL LATTICE POSITIONS
# --------------------------------------------------
points_lattice = np.column_stack([x, y, z]).astype(float)

mesh1 = pv.PolyData(points_lattice)
mesh1["spin"] = scaled_vectors
mesh1["Smag"] = Smag
mesh1["colors"] = rgb

glyphs1 = mesh1.glyph(
    orient="spin",
    scale="Smag",
    factor=1.0
)

# --------------------------------------------------
# PLOT 2: ALL SPINS PLACED AT (0,0,0)
# --------------------------------------------------
points_origin = np.zeros((len(x), 3), dtype=float)

mesh2 = pv.PolyData(points_origin)
mesh2["spin"] = scaled_vectors
mesh2["Smag"] = Smag
mesh2["colors"] = rgb

glyphs2 = mesh2.glyph(
    orient="spin",
    scale="Smag",
    factor=2.0
)

# --------------------------------------------------
# CREATE TWO-PANEL FIGURE
# --------------------------------------------------
p = pv.Plotter(shape=(1, 2), window_size=(1600, 700))

# ---------- Left panel ----------
p.subplot(0, 0)
p.add_text("Spins on original lattice", font_size=12)

p.add_mesh(
    glyphs1,
    scalars="colors",
    rgb=True,
    smooth_shading=True,
    specular=0.7,
    specular_power=25,
    ambient=0.15,
    diffuse=0.85
)

p.add_points(
    points_lattice,
    point_size=10,
    render_points_as_spheres=True,
    color="black"
)

light1 = pv.Light(
    position=(30, 30, 40),
    focal_point=(np.mean(x), np.mean(y), 0.0)
)
p.add_light(light1)

p.show_grid()
p.view_xy()
p.camera.zoom(1.2)

# ---------- Right panel ----------
p.subplot(0, 1)
p.add_text("All spins placed at (0,0)", font_size=12)

p.add_mesh(
    glyphs2,
    scalars="colors",
    rgb=True,
    smooth_shading=True,
    specular=0.7,
    specular_power=25,
    ambient=0.15,
    diffuse=0.85
)

# show the common origin point
p.add_points(
    np.array([[0.0, 0.0, 0.0]]),
    point_size=14,
    render_points_as_spheres=True,
    color="black"
)

light2 = pv.Light(
    position=(10, 10, 20),
    focal_point=(0.0, 0.0, 0.0)
)
p.add_light(light2)

p.show_grid()
p.view_xy()
p.camera.zoom(1.5)

p.show()
