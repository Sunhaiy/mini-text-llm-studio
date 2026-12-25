"""
Native 3D Modality Engine for Mini Text LLM Studio:
- Loads real uploaded .glb / .obj / .stl / .ply 3D files via trimesh (or 5 built-in 3D shapes)
- Samples 3D surface point cloud & clusters into K=6 local 3D Patches: PatchFeat [6 x 6] = [cx, cy, cz, sx, sy, sz]
- Encodes into the Transformer via W_3d_in [6 x D], decodes from Transformer via W_3d_out [D x 6]
- Exports neural-network predicted 3D geometry directly to real .obj and .glb files!
"""
from __future__ import annotations

import io
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


# 5 super-recognizable built-in 6-part 3D objects: each part = [cx, cy, cz, sx, sy, sz] in [-1, 1]
BUILTIN_3D_MODELS: Dict[str, dict] = {
    "chair": {
        "key": "chair",
        "name": "椅子",
        "prompt": "椅子",
        "caption": "这是一把四条腿的木头靠背椅子。",
        "part_names": ["椅座", "靠背", "左前腿", "右前腿", "左后腿", "右后腿"],
        "colors": ["#B88454", "#9E6B3E", "#7D522D", "#7D522D", "#7D522D", "#7D522D"],
        "parts": [
            [0.00,  0.05,  0.00,  0.90, 0.14, 0.85],  # seat
            [0.00,  0.55, -0.36,  0.90, 0.90, 0.14],  # backrest
            [-0.36, -0.45,  0.34, 0.14, 0.90, 0.14],  # front-left leg
            [ 0.36, -0.45,  0.34, 0.14, 0.90, 0.14],  # front-right leg
            [-0.36, -0.45, -0.34, 0.14, 0.90, 0.14],  # back-left leg
            [ 0.36, -0.45, -0.34, 0.14, 0.90, 0.14],  # back-right leg
        ],
    },
    "rocket": {
        "key": "rocket",
        "name": "火箭",
        "prompt": "火箭",
        "caption": "这是一枚带尖头和四片尾翼的红色火箭。",
        "part_names": ["箭体", "尖头", "左尾翼", "右尾翼", "前尾翼", "尾焰"],
        "colors": ["#E2E8F0", "#EF4444", "#EF4444", "#EF4444", "#EF4444", "#F59E0B"],
        "parts": [
            [ 0.00,  0.05,  0.00, 0.42, 1.15, 0.42],  # body
            [ 0.00,  0.80,  0.00, 0.28, 0.42, 0.28],  # nose
            [-0.36, -0.38,  0.00, 0.32, 0.48, 0.10],  # left fin
            [ 0.36, -0.38,  0.00, 0.32, 0.48, 0.10],  # right fin
            [ 0.00, -0.38,  0.34, 0.10, 0.48, 0.30],  # front fin
            [ 0.00, -0.74,  0.00, 0.24, 0.36, 0.24],  # flame
        ],
    },
    "house": {
        "key": "house",
        "name": "房子",
        "prompt": "房子",
        "caption": "这是一栋带红色屋顶和烟囱的小房子。",
        "part_names": ["墙体", "下屋顶", "上屋顶", "烟囱", "大门", "地基"],
        "colors": ["#FDE68A", "#EF4444", "#DC2626", "#9CA3AF", "#78350F", "#64748B"],
        "parts": [
            [ 0.00, -0.10,  0.00, 1.05, 0.78, 0.90],  # main wall
            [ 0.00,  0.42,  0.00, 1.24, 0.26, 1.06],  # lower roof
            [ 0.00,  0.68,  0.00, 0.80, 0.26, 0.72],  # upper roof
            [ 0.36,  0.74, -0.18, 0.20, 0.48, 0.20],  # chimney
            [ 0.00, -0.26,  0.47, 0.28, 0.46, 0.08],  # door
            [ 0.00, -0.56,  0.00, 1.25, 0.14, 1.12],  # base
        ],
    },
    "car": {
        "key": "car",
        "name": "汽车",
        "prompt": "汽车",
        "caption": "这是一辆带四个车轮的蓝色小汽车。",
        "part_names": ["底盘车身", "驾驶舱", "左前轮", "右前轮", "左后轮", "右后轮"],
        "colors": ["#3B82F6", "#60A5FA", "#1E293B", "#1E293B", "#1E293B", "#1E293B"],
        "parts": [
            [ 0.00, -0.12,  0.00, 1.45, 0.34, 0.74],  # body
            [-0.08,  0.22,  0.00, 0.78, 0.34, 0.64],  # cabin
            [ 0.48, -0.34,  0.38, 0.32, 0.32, 0.16],  # fl wheel
            [ 0.48, -0.34, -0.38, 0.32, 0.32, 0.16],  # fr wheel
            [-0.48, -0.34,  0.38, 0.32, 0.32, 0.16],  # rl wheel
            [-0.48, -0.34, -0.38, 0.32, 0.32, 0.16],  # rr wheel
        ],
    },
    "table": {
        "key": "table",
        "name": "桌子",
        "prompt": "桌子",
        "caption": "这是一张宽大的棕色四腿书桌。",
        "part_names": ["桌面", "抽屉层", "左前腿", "右前腿", "左后腿", "右后腿"],
        "colors": ["#A16207", "#854D0E", "#713F12", "#713F12", "#713F12", "#713F12"],
        "parts": [
            [ 0.00,  0.38,  0.00, 1.40, 0.14, 0.86],  # tabletop
            [ 0.00,  0.22,  0.00, 1.15, 0.16, 0.68],  # apron/drawer
            [-0.58, -0.22,  0.32, 0.14, 1.04, 0.14],  # leg 1
            [ 0.58, -0.22,  0.32, 0.14, 1.04, 0.14],  # leg 2
            [-0.58, -0.22, -0.32, 0.14, 1.04, 0.14],  # leg 3
            [ 0.58, -0.22, -0.32, 0.14, 1.04, 0.14],  # leg 4
        ],
    },
}


def sample_points_from_boxes(parts: List[List[float]], n_points: int = 96) -> List[List[float]]:
    """Sample visible surface points [x, y, z] from box parts for point-cloud display."""
    rng = np.random.default_rng(42)
    pts = []
    per = max(8, n_points // max(1, len(parts)))
    for cx, cy, cz, sx, sy, sz in parts:
        hx, hy, hz = abs(sx) / 2.0, abs(sy) / 2.0, abs(sz) / 2.0
        for _ in range(per):
            face = int(rng.integers(0, 6))
            u, v = rng.uniform(-1, 1, size=2)
            if face == 0:
                p = [cx + hx, cy + u * hy, cz + v * hz]
            elif face == 1:
                p = [cx - hx, cy + u * hy, cz + v * hz]
            elif face == 2:
                p = [cx + u * hx, cy + hy, cz + v * hz]
            elif face == 3:
                p = [cx + u * hx, cy - hy, cz + v * hz]
            elif face == 4:
                p = [cx + u * hx, cy + v * hy, cz + hz]
            else:
                p = [cx + u * hx, cy + v * hy, cz - hz]
            pts.append([round(float(x), 3) for x in p])
    return pts[:n_points]


def _fps_cluster_6(points: np.ndarray, k: int = 6) -> List[List[float]]:
    """Farthest Point Sampling (FPS) + nearest-center grouping into K=6 local 3D patches [cx,cy,cz,sx,sy,sz]."""
    n = len(points)
    if n == 0:
        return [[0.0, 0.0, 0.0, 0.4, 0.4, 0.4] for _ in range(k)]

    # Normalize points into [-0.85, 0.85]^3
    pmin = points.min(axis=0)
    pmax = points.max(axis=0)
    center = (pmin + pmax) / 2.0
    scale = float(np.max(pmax - pmin)) or 1.0
    pts = (points - center) / (scale / 1.7)

    # FPS to choose k well-spread anchor centers
    chosen = [0]
    dists = np.full(n, np.inf)
    for _ in range(1, min(k, n)):
        last = pts[chosen[-1]]
        d = np.sum((pts - last) ** 2, axis=1)
        dists = np.minimum(dists, d)
        chosen.append(int(np.argmax(dists)))
    centers = pts[chosen]

    # Run 4 fast Lloyd k-means steps so clusters align cleanly with geometric parts
    for _ in range(4):
        diff = pts[:, None, :] - centers[None, :, :]
        labels = np.argmin(np.sum(diff ** 2, axis=2), axis=1)
        for ci in range(len(centers)):
            mask = labels == ci
            if np.any(mask):
                centers[ci] = pts[mask].mean(axis=0)

    diff = pts[:, None, :] - centers[None, :, :]
    labels = np.argmin(np.sum(diff ** 2, axis=2), axis=1)

    patches = []
    for ci in range(k):
        mask = labels == (ci % len(centers))
        sub = pts[mask] if np.any(mask) else pts[:1]
        bmin, bmax = sub.min(axis=0), sub.max(axis=0)
        c = (bmin + bmax) / 2.0
        s = np.maximum(0.10, bmax - bmin)
        patches.append([round(float(v), 3) for v in (*c, *s)])
    # Sort deterministically by Y descending so patch order is consistent
    patches.sort(key=lambda r: (-round(r[1], 1), round(r[0], 1)))
    return patches


def parse_uploaded_3d_mesh(filename: str, raw_bytes: bytes) -> dict:
    """Parse any uploaded .glb / .obj / .stl / .ply 3D file using trimesh into K=6 native 3D patches."""
    import trimesh

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "obj"
    loaded = trimesh.load(io.BytesIO(raw_bytes), file_type=ext)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        if not geoms:
            raise ValueError("该 3D 文件中没有找到有效的三角网格")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValueError(f"无法解析 3D 文件格式: {filename}")

    if len(mesh.faces) > 0:
        pts, _ = trimesh.sample.sample_surface(mesh, 384)
    else:
        pts = np.asarray(mesh.vertices)

    # Normalize original preview points
    pmin, pmax = pts.min(axis=0), pts.max(axis=0)
    center = (pmin + pmax) / 2.0
    scale = float(np.max(pmax - pmin)) or 1.0
    pts_norm = (pts - center) / (scale / 1.7)

    patches = _fps_cluster_6(pts, k=6)
    palette = ["#38BDF8", "#60A5FA", "#34D399", "#FBBF24", "#A78BFA", "#F472B6"]
    return {
        "key": f"upload:{filename}",
        "name": filename,
        "prompt": filename.rsplit(".", 1)[0][:8],
        "caption": f"这是上传的3D模型「{filename}」，共{len(mesh.vertices)}个顶点、{len(mesh.faces)}个三角面。",
        "part_names": [f"3D块{i}" for i in range(6)],
        "colors": palette,
        "parts": patches,
        "sample_points": [[round(float(x), 3) for x in p] for p in pts_norm[:120]],
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
    }


def get_builtin_3d(key: str) -> dict:
    item = dict(BUILTIN_3D_MODELS.get(key, BUILTIN_3D_MODELS["chair"]))
    item["sample_points"] = sample_points_from_boxes(item["parts"], 96)
    item["vertex_count"] = len(item["parts"]) * 8
    item["face_count"] = len(item["parts"]) * 12
    return item


def parts_to_obj_text(parts: List[List[float]], part_names: Optional[List[str]] = None) -> str:
    """Convert predicted [K x 6] 3D boxes [cx,cy,cz,sx,sy,sz] into a real downloadable Wavefront .obj mesh!"""
    lines = ["# Mini Text LLM Studio - Native 3D Neural Output (.obj)"]
    v_offset = 1
    # Unit cube local vertices & 12 triangle faces
    cube_v = [
        (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
        (-0.5, -0.5,  0.5), (0.5, -0.5,  0.5), (0.5, 0.5,  0.5), (-0.5, 0.5,  0.5),
    ]
    cube_f = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
    ]
    for idx, row in enumerate(parts):
        cx, cy, cz, sx, sy, sz = row[:6]
        sx, sy, sz = max(0.05, abs(sx)), max(0.05, abs(sy)), max(0.05, abs(sz))
        gname = part_names[idx] if (part_names and idx < len(part_names)) else f"part_{idx}"
        lines.append(f"g {gname}")
        for vx, vy, vz in cube_v:
            lines.append(f"v {cx + vx * sx:.4f} {cy + vy * sy:.4f} {cz + vz * sz:.4f}")
        for a, b, c in cube_f:
            lines.append(f"f {v_offset + a} {v_offset + b} {v_offset + c}")
        v_offset += 8
    return "\n".join(lines) + "\n"


def parts_to_glb_bytes(parts: List[List[float]], colors: Optional[List[str]] = None) -> bytes:
    """Export predicted [K x 6] 3D boxes to real colored binary .glb bytes via trimesh."""
    import trimesh

    palette = colors or ["#38BDF8", "#60A5FA", "#34D399", "#FBBF24", "#A78BFA", "#F472B6"]
    meshes = []
    for idx, row in enumerate(parts):
        cx, cy, cz, sx, sy, sz = row[:6]
        sx, sy, sz = max(0.05, min(3.0, abs(sx))), max(0.05, min(3.0, abs(sy))), max(0.05, min(3.0, abs(sz)))
        m = trimesh.creation.box(extents=[sx, sy, sz])
        m.apply_translation([cx, cy, cz])
        hex_c = palette[idx % len(palette)].lstrip("#")
        rgba = [int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16), 255]
        m.visual.vertex_colors = np.tile(np.array(rgba, dtype=np.uint8), (len(m.vertices), 1))
        meshes.append(m)
    scene = trimesh.util.concatenate(meshes)
    return scene.export(file_type="glb")
