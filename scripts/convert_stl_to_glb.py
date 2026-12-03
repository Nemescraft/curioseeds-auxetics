"""Convert binary STL meshes into centered, normalized, royal-blue GLB 2.0 files."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

# #1B5EBE in sRGB -> linear RGB for glTF 2.0 baseColorFactor
ROYAL_BLUE_SRGB = (0x1B / 255.0, 0x5E / 255.0, 0xBE / 255.0)


def srgb_to_linear(c: float) -> float:
    """Convert a single sRGB channel in [0, 1] to linear RGB."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


BASE_COLOR_LINEAR = [
    round(srgb_to_linear(ROYAL_BLUE_SRGB[0]), 6),
    round(srgb_to_linear(ROYAL_BLUE_SRGB[1]), 6),
    round(srgb_to_linear(ROYAL_BLUE_SRGB[2]), 6),
    1.0,
]

CONVERSIONS = [
    ("assets/antichiral.STL", "assets/unit_cell.glb", 0.0),
    ("assets/3D-antitetrachiral-5x5x5_compact.stl", "assets/lattice_5x5x5.glb", -90.0),
]


def _convert_with_trimesh(src: Path, dst: Path, rot_x_deg: float = 0.0) -> bool:
    """Try converting via trimesh if installed; return False if unavailable."""
    try:
        import numpy as np
        import trimesh
    except ImportError:
        return False

    mesh = trimesh.load(str(src), file_type="stl", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) * 0.5
    extents = bounds[1] - bounds[0]
    max_extent = float(np.max(extents))
    scale = 1.0 / max_extent if max_extent > 0 else 1.0

    mesh.apply_translation(-center)
    mesh.apply_scale(scale)
    if rot_x_deg:
        rot = trimesh.transformations.rotation_matrix(math.radians(rot_x_deg), [1, 0, 0])
        mesh.apply_transform(rot)

    material = trimesh.visual.material.PBRMaterial(
        name="RoyalBlue",
        baseColorFactor=BASE_COLOR_LINEAR,
        metallicFactor=0.12,
        roughnessFactor=0.42,
        doubleSided=True,
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=material)

    glb_bytes = mesh.export(file_type="glb")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(glb_bytes)
    print(f"[trimesh] {src} -> {dst} ({len(glb_bytes):,} bytes)")
    return True


def _read_binary_stl_triangles(src: Path) -> list[tuple[tuple[float, float, float], ...]]:
    """Read raw triangle vertex triples from a binary STL file."""
    data = src.read_bytes()
    if len(data) < 84:
        raise ValueError(f"{src} is too small to be a binary STL")
    tri_count = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + tri_count * 50
    if len(data) != expected:
        raise ValueError(f"{src} size {len(data)} != expected binary STL size {expected}")

    triangles = []
    offset = 84
    for _ in range(tri_count):
        rec = struct.unpack_from("<12fH", data, offset)
        offset += 50
        v0 = (rec[3], rec[4], rec[5])
        v1 = (rec[6], rec[7], rec[8])
        v2 = (rec[9], rec[10], rec[11])
        triangles.append((v0, v1, v2))
    return triangles


def _face_normal(
    v0: tuple[float, float, float],
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Compute unit cross-product normal for a triangle."""
    ax, ay, az = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
    bx, by, bz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
    nx = ay * bz - az * by
    ny = az * bx - ax * bz
    nz = ax * by - ay * bx
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length < 1e-12:
        return (0.0, 0.0, 1.0)
    return (nx / length, ny / length, nz / length)


def _rotate_x(vec: tuple[float, float, float], cos_a: float, sin_a: float) -> tuple[float, float, float]:
    """Rotate a 3D vector around the X axis."""
    return (vec[0], vec[1] * cos_a - vec[2] * sin_a, vec[1] * sin_a + vec[2] * cos_a)


def _convert_pure_python(src: Path, dst: Path, rot_x_deg: float = 0.0) -> None:
    """Convert binary STL to GLB 2.0 without external dependencies."""
    triangles = _read_binary_stl_triangles(src)
    if not triangles:
        raise ValueError(f"{src} has no triangles")

    mins = [float("inf")] * 3
    maxs = [float("-inf")] * 3
    for tri in triangles:
        for v in tri:
            for i in range(3):
                if v[i] < mins[i]:
                    mins[i] = v[i]
                if v[i] > maxs[i]:
                    maxs[i] = v[i]

    center = [(mins[i] + maxs[i]) * 0.5 for i in range(3)]
    max_extent = max(maxs[i] - mins[i] for i in range(3))
    scale = 1.0 / max_extent if max_extent > 0.0 else 1.0

    rad = math.radians(rot_x_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    pos_buf = bytearray()
    nrm_buf = bytearray()
    pos_min = [float("inf")] * 3
    pos_max = [float("-inf")] * 3
    vertex_count = len(triangles) * 3

    for v0, v1, v2 in triangles:
        n = _rotate_x(_face_normal(v0, v1, v2), cos_a, sin_a)
        for v in (v0, v1, v2):
            cx = (v[0] - center[0]) * scale
            cy = (v[1] - center[1]) * scale
            cz = (v[2] - center[2]) * scale
            rx, ry, rz = _rotate_x((cx, cy, cz), cos_a, sin_a)
            pos_buf += struct.pack("<3f", rx, ry, rz)
            nrm_buf += struct.pack("<3f", n[0], n[1], n[2])
            for i, coord in enumerate((rx, ry, rz)):
                if coord < pos_min[i]:
                    pos_min[i] = coord
                if coord > pos_max[i]:
                    pos_max[i] = coord

    bin_data = bytes(pos_buf) + bytes(nrm_buf)
    bin_pad = (-len(bin_data)) % 4
    bin_chunk_data = bin_data + (b"\x00" * bin_pad)

    pos_byte_len = len(pos_buf)
    nrm_byte_len = len(nrm_buf)

    gltf = {
        "asset": {"version": "2.0", "generator": "structopt-web stl2glb"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": dst.stem}],
        "materials": [
            {
                "name": "RoyalBlue",
                "doubleSided": True,
                "pbrMetallicRoughness": {
                    "baseColorFactor": BASE_COLOR_LINEAR,
                    "metallicFactor": 0.12,
                    "roughnessFactor": 0.42,
                },
            }
        ],
        "meshes": [
            {
                "name": dst.stem,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1},
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": 0,
                "byteLength": pos_byte_len,
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": pos_byte_len,
                "byteLength": nrm_byte_len,
                "target": 34962,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": vertex_count,
                "type": "VEC3",
                "min": [round(x, 6) for x in pos_min],
                "max": [round(x, 6) for x in pos_max],
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": vertex_count,
                "type": "VEC3",
            },
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_chunk_data = json_bytes + (b" " * json_pad)

    total_length = 12 + 8 + len(json_chunk_data) + 8 + len(bin_chunk_data)
    header = struct.pack("<III", 0x46546C67, 2, total_length)
    json_header = struct.pack("<II", len(json_chunk_data), 0x4E4F534A)
    bin_header = struct.pack("<II", len(bin_chunk_data), 0x004E4942)

    glb_bytes = header + json_header + json_chunk_data + bin_header + bin_chunk_data
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(glb_bytes)
    print(f"[pure-python] {src} -> {dst} ({len(glb_bytes):,} bytes, {len(triangles)} tris)")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    for src_rel, dst_rel, rot_x_deg in CONVERSIONS:
        src = root / src_rel
        dst = root / dst_rel
        if not src.exists():
            raise FileNotFoundError(f"Missing STL file: {src}")
        if not _convert_with_trimesh(src, dst, rot_x_deg):
            _convert_pure_python(src, dst, rot_x_deg)


if __name__ == "__main__":
    main()
