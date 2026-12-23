"""
Chinese Text-to-3D Dataset Generator & Trimesh .GLB Compiler for Mini LLM!
Format emitted by the Transformer inside <3d> ... </3d> (compact ~80-220 tokens, fits max_seq_len=512!):
  box    x,y,z  sx,sy,sz  rx,ry,rz  #RRGGBB
  cyl    x,y,z  r,h       rx,ry,rz  #RRGGBB
  sphere x,y,z  rx,ry,rz  0,0,0     #RRGGBB   (ellipsoid radii rx,ry,rz)
  cone   x,y,z  r,h       rx,ry,rz  #RRGGBB
  torus  x,y,z  R,r       rx,ry,rz  #RRGGBB

Compile straight to real colored .glb 3D models via pure-Python trimesh + numpy (100% Python 3.13 & Colab safe!).
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import List, Optional, Tuple


COLORS = [
    ("红色", "#E53935"), ("深红", "#B71C1C"), ("粉色", "#EC407A"), ("橙色", "#FB8C00"),
    ("黄色", "#FDD835"), ("金色", "#D4AF37"), ("绿色", "#43A047"), ("翠绿", "#26A69A"),
    ("蓝色", "#1E88E5"), ("天蓝", "#29B6F6"), ("深蓝", "#283593"), ("紫色", "#8E24AA"),
    ("白色", "#ECEFF1"), ("银色", "#B0BEC5"), ("灰色", "#78909C"), ("黑色", "#263238"),
    ("木色", "#8D6E63"), ("棕色", "#6D4C41"), ("米色", "#D7CCC8"), ("青色", "#00ACC1"),
]

PROMPT_TEMPLATES = [
    "生成一个{desc}",
    "帮我做一个{desc}",
    "请生成3D模型：{desc}",
    "画一个3D的{desc}",
    "做一个{desc}的3D模型",
    "给我来一个{desc}",
    "3D建模：{desc}",
    "创建{desc}",
]

SIZE_MODS = [
    ("", 1.0, 1.0),
    ("小巧的", 0.78, 0.78),
    ("高大的", 1.0, 1.32),
    ("宽大的", 1.28, 0.95),
    ("巨大的", 1.35, 1.35),
    ("修长的", 0.85, 1.35),
    ("迷你", 0.68, 0.68),
]


def _f(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _p_box(x, y, z, sx, sy, sz, rx=0, ry=0, rz=0, col="#1E88E5"):
    return f"box {_f(x)},{_f(y)},{_f(z)} {_f(sx)},{_f(sy)},{_f(sz)} {_f(rx)},{_f(ry)},{_f(rz)} {col}"


def _p_cyl(x, y, z, r, h, rx=0, ry=0, rz=0, col="#B0BEC5"):
    return f"cyl {_f(x)},{_f(y)},{_f(z)} {_f(r)},{_f(h)} {_f(rx)},{_f(ry)},{_f(rz)} {col}"


def _p_sph(x, y, z, rx, ry=None, rz=None, col="#ECEFF1"):
    if ry is None:
        ry = rx
    if rz is None:
        rz = rx
    return f"sphere {_f(x)},{_f(y)},{_f(z)} {_f(rx)},{_f(ry)},{_f(rz)} 0,0,0 {col}"


def _p_cone(x, y, z, r, h, rx=0, ry=0, rz=0, col="#E53935"):
    return f"cone {_f(x)},{_f(y)},{_f(z)} {_f(r)},{_f(h)} {_f(rx)},{_f(ry)},{_f(rz)} {col}"


def _p_torus(x, y, z, R, r, rx=0, ry=0, rz=0, col="#263238"):
    return f"torus {_f(x)},{_f(y)},{_f(z)} {_f(R)},{_f(r)} {_f(rx)},{_f(ry)},{_f(rz)} {col}"


def _rand_color(rng: random.Random, preferred: Optional[List[str]] = None) -> Tuple[str, str]:
    if preferred and rng.random() < 0.65:
        name = rng.choice(preferred)
        for n, h in COLORS:
            if n == name:
                return n, h
    return rng.choice(COLORS)


def _scale_parts(parts: List[str], sw: float, sh: float) -> List[str]:
    if abs(sw - 1.0) < 1e-3 and abs(sh - 1.0) < 1e-3:
        return parts
    out = []
    for line in parts:
        toks = line.split()
        kind = toks[0]
        x, y, z = [float(v) for v in toks[1].split(",")]
        dims = [float(v) for v in toks[2].split(",")]
        x, y, z = x * sw, y * sh, z * sw
        if kind in ("box", "sphere"):
            dims = [dims[0] * sw, dims[1] * sh, dims[2] * sw]
        elif kind in ("cyl", "cone"):
            dims = [dims[0] * sw, dims[1] * sh]
        elif kind == "torus":
            dims = [dims[0] * sw, dims[1] * sw]
        toks[1] = ",".join(_f(v) for v in (x, y, z))
        toks[2] = ",".join(_f(v) for v in dims)
        out.append(" ".join(toks))
    return out


# ---------------- 28+ RICH PROCEDURAL 3D OBJECT FAMILIES ----------------
def gen_rocket(rng: random.Random):
    cn, c1 = _rand_color(rng, ["白色", "银色", "蓝色", "红色", "金色"])
    _, c2 = _rand_color(rng, ["红色", "橙色", "蓝色", "金色"])
    parts = [
        _p_cyl(0, 0.75, 0, 0.24, 1.1, col=c1),
        _p_cone(0, 1.55, 0, 0.25, 0.52, col=c2),
        _p_sph(0, 0.92, 0.22, 0.1, 0.1, 0.05, col="#29B6F6"),
        _p_cyl(0, 0.12, 0, 0.18, 0.22, col="#455A64"),
        _p_box(-0.28, 0.25, 0, 0.16, 0.35, 0.05, 0, 0, 20, col=c2),
        _p_box(0.28, 0.25, 0, 0.16, 0.35, 0.05, 0, 0, -20, col=c2),
        _p_box(0, 0.25, -0.28, 0.05, 0.35, 0.16, -20, 0, 0, col=c2),
        _p_box(0, 0.25, 0.28, 0.05, 0.35, 0.16, 20, 0, 0, col=c2),
        _p_cone(0, -0.05, 0, 0.12, 0.25, 180, 0, 0, col="#FB8C00"),
    ]
    return rng.choice([f"{cn}火箭", f"{cn}太空火箭", f"{cn}宇宙飞船"]), parts


def gen_house(rng: random.Random):
    cn, wall = _rand_color(rng, ["米色", "白色", "木色", "粉色", "天蓝", "黄色"])
    rn, roof = _rand_color(rng, ["红色", "深红", "棕色", "蓝色", "绿色", "灰色"])
    parts = [
        _p_box(0, 0.45, 0, 1.1, 0.9, 0.9, col=wall),
        _p_cone(0, 1.18, 0, 0.92, 0.62, 0, 45, 0, col=roof),
        _p_box(0, 0.25, 0.46, 0.26, 0.5, 0.04, col="#5D4037"),
        _p_box(-0.32, 0.55, 0.46, 0.22, 0.22, 0.04, col="#81D4FA"),
        _p_box(0.32, 0.55, 0.46, 0.22, 0.22, 0.04, col="#81D4FA"),
        _p_box(0.32, 1.15, -0.18, 0.16, 0.45, 0.16, col="#795548"),
    ]
    label = rng.choice([f"{cn}小房子", f"{rn}屋顶的{cn}房子", f"{cn}木屋", f"{rn}屋顶小屋"])
    return label, parts


def gen_castle(rng: random.Random):
    cn, stone = _rand_color(rng, ["灰色", "米色", "白色", "粉色", "蓝色", "金色"])
    rn, roof = _rand_color(rng, ["蓝色", "红色", "紫色", "金色"])
    parts = [
        _p_box(0, 0.45, 0, 1.3, 0.9, 1.0, col=stone),
        _p_cyl(-0.65, 0.65, 0.5, 0.22, 1.3, col=stone),
        _p_cyl(0.65, 0.65, 0.5, 0.22, 1.3, col=stone),
        _p_cyl(-0.65, 0.65, -0.5, 0.22, 1.3, col=stone),
        _p_cyl(0.65, 0.65, -0.5, 0.22, 1.3, col=stone),
        _p_cone(-0.65, 1.48, 0.5, 0.26, 0.4, col=roof),
        _p_cone(0.65, 1.48, 0.5, 0.26, 0.4, col=roof),
        _p_cone(-0.65, 1.48, -0.5, 0.26, 0.4, col=roof),
        _p_cone(0.65, 1.48, -0.5, 0.26, 0.4, col=roof),
        _p_cyl(0, 1.15, 0, 0.28, 0.7, col=stone),
        _p_cone(0, 1.72, 0, 0.34, 0.5, col=roof),
        _p_box(0, 0.28, 0.51, 0.34, 0.56, 0.05, col="#4E342E"),
    ]
    return rng.choice([f"{cn}城堡", f"{rn}尖顶的{cn}城堡", f"{cn}魔法城堡"]), parts


def gen_car(rng: random.Random):
    cn, body = _rand_color(rng, ["红色", "蓝色", "黄色", "黑色", "白色", "绿色", "橙色", "银色"])
    parts = [
        _p_box(0, 0.32, 0, 1.45, 0.32, 0.72, col=body),
        _p_box(-0.08, 0.6, 0, 0.76, 0.28, 0.62, col=body),
        _p_box(0.32, 0.58, 0, 0.08, 0.22, 0.56, 0, 0, -22, col="#81D4FA"),
        _p_cyl(-0.46, 0.18, 0.38, 0.18, 0.12, 90, 0, 0, col="#263238"),
        _p_cyl(0.46, 0.18, 0.38, 0.18, 0.12, 90, 0, 0, col="#263238"),
        _p_cyl(-0.46, 0.18, -0.38, 0.18, 0.12, 90, 0, 0, col="#263238"),
        _p_cyl(0.46, 0.18, -0.38, 0.18, 0.12, 90, 0, 0, col="#263238"),
        _p_sph(0.73, 0.34, 0.22, 0.06, 0.06, 0.06, col="#FFEE58"),
        _p_sph(0.73, 0.34, -0.22, 0.06, 0.06, 0.06, col="#FFEE58"),
    ]
    return rng.choice([f"{cn}汽车", f"{cn}跑车", f"{cn}小轿车"]), parts


def gen_airplane(rng: random.Random):
    cn, body = _rand_color(rng, ["白色", "红色", "蓝色", "银色", "黄色", "绿色"])
    _, accent = _rand_color(rng, ["蓝色", "红色", "橙色", "金色"])
    parts = [
        _p_cyl(0, 0.5, 0, 0.16, 1.4, 0, 0, 90, col=body),
        _p_cone(0.85, 0.5, 0, 0.16, 0.34, 0, 0, -90, col=accent),
        _p_box(0.05, 0.5, 0, 0.38, 0.05, 1.55, col=accent),
        _p_box(-0.62, 0.54, 0, 0.2, 0.04, 0.56, col=accent),
        _p_box(-0.62, 0.72, 0, 0.24, 0.36, 0.05, col=accent),
        _p_sph(0.36, 0.62, 0, 0.18, 0.1, 0.11, col="#29B6F6"),
    ]
    return rng.choice([f"{cn}飞机", f"{cn}小飞机", f"{cn}战斗机", f"{cn}客机"]), parts


def gen_robot(rng: random.Random):
    cn, c1 = _rand_color(rng, ["银色", "蓝色", "红色", "白色", "金色", "绿色", "灰色"])
    _, eye = _rand_color(rng, ["天蓝", "红色", "绿色", "黄色"])
    parts = [
        _p_box(0, 0.85, 0, 0.56, 0.62, 0.34, col=c1),
        _p_box(0, 1.38, 0, 0.4, 0.36, 0.34, col=c1),
        _p_sph(-0.1, 1.41, 0.18, 0.055, col=eye),
        _p_sph(0.1, 1.41, 0.18, 0.055, col=eye),
        _p_cyl(0, 1.65, 0, 0.025, 0.2, col="#78909C"),
        _p_sph(0, 1.78, 0, 0.055, col=eye),
        _p_box(-0.4, 0.84, 0, 0.16, 0.54, 0.16, col="#78909C"),
        _p_box(0.4, 0.84, 0, 0.16, 0.54, 0.16, col="#78909C"),
        _p_box(-0.16, 0.28, 0, 0.18, 0.54, 0.18, col="#546E7A"),
        _p_box(0.16, 0.28, 0, 0.18, 0.54, 0.18, col="#546E7A"),
    ]
    return rng.choice([f"{cn}机器人", f"{cn}机甲", f"{cn}小机器人"]), parts


def gen_snowman(rng: random.Random):
    hn, hat = _rand_color(rng, ["黑色", "红色", "蓝色", "紫色", "绿色"])
    parts = [
        _p_sph(0, 0.38, 0, 0.4, col="#ECEFF1"),
        _p_sph(0, 0.92, 0, 0.28, col="#ECEFF1"),
        _p_sph(0, 1.32, 0, 0.2, col="#ECEFF1"),
        _p_cone(0, 1.32, 0.24, 0.045, 0.2, 90, 0, 0, col="#FB8C00"),
        _p_sph(-0.07, 1.38, 0.17, 0.028, col="#263238"),
        _p_sph(0.07, 1.38, 0.17, 0.028, col="#263238"),
        _p_cyl(0, 1.5, 0, 0.22, 0.04, col=hat),
        _p_cyl(0, 1.64, 0, 0.14, 0.26, col=hat),
        _p_cyl(-0.36, 0.96, 0, 0.025, 0.4, 0, 0, 55, col="#6D4C41"),
        _p_cyl(0.36, 0.96, 0, 0.025, 0.4, 0, 0, -55, col="#6D4C41"),
    ]
    return rng.choice(["雪人", f"戴{hn}帽子的雪人", f"{hn}礼帽雪人"]), parts


def gen_chair(rng: random.Random):
    cn, c = _rand_color(rng, ["木色", "棕色", "白色", "红色", "蓝色", "黑色"])
    parts = [
        _p_box(0, 0.48, 0, 0.56, 0.07, 0.54, col=c),
        _p_box(0, 0.84, -0.24, 0.56, 0.66, 0.06, col=c),
        _p_box(-0.23, 0.24, -0.22, 0.06, 0.48, 0.06, col=c),
        _p_box(0.23, 0.24, -0.22, 0.06, 0.48, 0.06, col=c),
        _p_box(-0.23, 0.24, 0.22, 0.06, 0.48, 0.06, col=c),
        _p_box(0.23, 0.24, 0.22, 0.06, 0.48, 0.06, col=c),
    ]
    return rng.choice([f"{cn}椅子", f"{cn}靠背椅", f"{cn}餐椅"]), parts


def gen_table(rng: random.Random):
    cn, c = _rand_color(rng, ["木色", "棕色", "白色", "黑色", "米色"])
    parts = [
        _p_box(0, 0.72, 0, 1.3, 0.08, 0.75, col=c),
        _p_box(-0.56, 0.36, -0.3, 0.08, 0.72, 0.08, col=c),
        _p_box(0.56, 0.36, -0.3, 0.08, 0.72, 0.08, col=c),
        _p_box(-0.56, 0.36, 0.3, 0.08, 0.72, 0.08, col=c),
        _p_box(0.56, 0.36, 0.3, 0.08, 0.72, 0.08, col=c),
    ]
    return rng.choice([f"{cn}桌子", f"{cn}书桌", f"{cn}餐桌", f"{cn}办公桌"]), parts


def gen_tree(rng: random.Random):
    cn, leaf = _rand_color(rng, ["绿色", "翠绿", "粉色", "白色", "黄色", "金色"])
    parts = [
        _p_cyl(0, 0.25, 0, 0.11, 0.5, col="#6D4C41"),
        _p_cone(0, 0.72, 0, 0.56, 0.65, col=leaf),
        _p_cone(0, 1.12, 0, 0.44, 0.56, col=leaf),
        _p_cone(0, 1.48, 0, 0.3, 0.46, col=leaf),
        _p_sph(0, 1.75, 0, 0.08, col="#FDD835"),
    ]
    return rng.choice([f"{cn}圣诞树", f"{cn}松树", f"{cn}大树"]), parts


def gen_sword(rng: random.Random):
    cn, blade = _rand_color(rng, ["银色", "金色", "天蓝", "红色", "紫色", "黑色"])
    _, hilt = _rand_color(rng, ["金色", "棕色", "黑色", "红色"])
    parts = [
        _p_box(0, 1.05, 0, 0.14, 1.15, 0.04, col=blade),
        _p_cone(0, 1.74, 0, 0.09, 0.26, col=blade),
        _p_box(0, 0.45, 0, 0.52, 0.08, 0.09, col=hilt),
        _p_cyl(0, 0.22, 0, 0.045, 0.38, col="#4E342E"),
        _p_sph(0, 0.04, 0, 0.08, col=hilt),
    ]
    return rng.choice([f"{cn}宝剑", f"{cn}长剑", f"{cn}大剑", f"{cn}圣剑"]), parts


def gen_cup(rng: random.Random):
    cn, c = _rand_color(rng, ["白色", "蓝色", "粉色", "绿色", "黄色", "红色", "黑色"])
    parts = [
        _p_cyl(0, 0.36, 0, 0.28, 0.72, col=c),
        _p_cyl(0, 0.71, 0, 0.23, 0.04, col="#4E342E"),
        _p_torus(0.28, 0.38, 0, 0.16, 0.045, 0, 0, 0, col=c),
    ]
    return rng.choice([f"{cn}杯子", f"{cn}咖啡杯", f"{cn}马克杯", f"{cn}茶杯"]), parts


def gen_lamp(rng: random.Random):
    cn, shade = _rand_color(rng, ["黄色", "白色", "粉色", "绿色", "蓝色", "橙色", "红色"])
    parts = [
        _p_cyl(0, 0.04, 0, 0.26, 0.08, col="#546E7A"),
        _p_cyl(0, 0.45, 0, 0.04, 0.76, col="#B0BEC5"),
        _p_cone(0, 0.92, 0, 0.36, 0.38, col=shade),
        _p_sph(0, 0.78, 0, 0.09, col="#FFEE58"),
    ]
    return rng.choice([f"{cn}台灯", f"{cn}小台灯", f"{cn}灯具"]), parts


def gen_trophy(rng: random.Random):
    cn, c = _rand_color(rng, ["金色", "银色", "蓝色", "红色"])
    parts = [
        _p_box(0, 0.12, 0, 0.48, 0.24, 0.48, col="#3E2723"),
        _p_cyl(0, 0.42, 0, 0.07, 0.38, col=c),
        _p_cyl(0, 0.82, 0, 0.28, 0.48, col=c),
        _p_torus(-0.3, 0.84, 0, 0.14, 0.035, 0, 0, 0, col=c),
        _p_torus(0.3, 0.84, 0, 0.14, 0.035, 0, 0, 0, col=c),
    ]
    return rng.choice([f"{cn}奖杯", f"{cn}冠军奖杯"]), parts


def gen_cat(rng: random.Random):
    cn, c = _rand_color(rng, ["橙色", "白色", "黑色", "灰色", "黄色", "棕色", "粉色"])
    parts = [
        _p_sph(0, 0.38, 0, 0.26, 0.22, 0.38, col=c),
        _p_sph(0, 0.62, 0.32, 0.2, col=c),
        _p_cone(-0.12, 0.84, 0.3, 0.07, 0.18, 0, 0, 15, col=c),
        _p_cone(0.12, 0.84, 0.3, 0.07, 0.18, 0, 0, -15, col=c),
        _p_sph(-0.07, 0.65, 0.49, 0.032, col="#263238"),
        _p_sph(0.07, 0.65, 0.49, 0.032, col="#263238"),
        _p_cyl(-0.14, 0.14, 0.2, 0.055, 0.28, col=c),
        _p_cyl(0.14, 0.14, 0.2, 0.055, 0.28, col=c),
        _p_cyl(-0.14, 0.14, -0.2, 0.055, 0.28, col=c),
        _p_cyl(0.14, 0.14, -0.2, 0.055, 0.28, col=c),
        _p_cyl(0, 0.56, -0.44, 0.04, 0.42, -35, 0, 0, col=c),
    ]
    return rng.choice([f"{cn}小猫", f"{cn}猫咪", f"{cn}猫"]), parts


def gen_mushroom(rng: random.Random):
    cn, cap = _rand_color(rng, ["红色", "粉色", "紫色", "橙色", "蓝色", "黄色"])
    parts = [
        _p_cyl(0, 0.34, 0, 0.16, 0.68, col="#EFEBE9"),
        _p_sph(0, 0.72, 0, 0.48, 0.32, 0.48, col=cap),
        _p_sph(-0.22, 0.86, 0.22, 0.07, col="#FFFFFF"),
        _p_sph(0.24, 0.84, -0.18, 0.07, col="#FFFFFF"),
        _p_sph(0.05, 0.98, 0.1, 0.065, col="#FFFFFF"),
    ]
    return rng.choice([f"{cn}蘑菇", f"{cn}大蘑菇", f"{cn}毒蘑菇"]), parts


def gen_planet(rng: random.Random):
    cn, body = _rand_color(rng, ["蓝色", "金色", "橙色", "红色", "紫色", "青色"])
    _, ring = _rand_color(rng, ["金色", "米色", "天蓝", "银色", "白色"])
    parts = [
        _p_sph(0, 0.6, 0, 0.46, col=body),
        _p_torus(0, 0.6, 0, 0.78, 0.06, 72, 0, 18, col=ring),
        _p_sph(0.92, 0.82, 0.2, 0.1, col="#ECEFF1"),
    ]
    return rng.choice([f"{cn}星球", f"{cn}土星", f"带光环的{cn}星球"]), parts


def gen_ufo(rng: random.Random):
    cn, disc = _rand_color(rng, ["银色", "灰色", "蓝色", "紫色", "绿色", "金色"])
    parts = [
        _p_sph(0, 0.55, 0, 0.78, 0.16, 0.78, col=disc),
        _p_sph(0, 0.72, 0, 0.34, 0.24, 0.34, col="#4FC3F7"),
        _p_torus(0, 0.55, 0, 0.76, 0.045, 90, 0, 0, col="#00E676"),
        _p_cone(0, 0.18, 0, 0.34, 0.56, col="#80DEEA"),
    ]
    return rng.choice([f"{cn}飞碟", f"{cn}UFO", f"{cn}外星飞船"]), parts


def gen_cake(rng: random.Random):
    cn, c1 = _rand_color(rng, ["粉色", "白色", "黄色", "棕色", "天蓝"])
    parts = [
        _p_cyl(0, 0.2, 0, 0.55, 0.4, col=c1),
        _p_cyl(0, 0.52, 0, 0.38, 0.3, col="#FFF8E1"),
        _p_cyl(-0.1, 0.76, 0, 0.03, 0.2, col="#EC407A"),
        _p_cyl(0.1, 0.76, 0, 0.03, 0.2, col="#29B6F6"),
        _p_sph(-0.1, 0.89, 0, 0.04, col="#FFCA28"),
        _p_sph(0.1, 0.89, 0, 0.04, col="#FFCA28"),
    ]
    return rng.choice([f"{cn}生日蛋糕", f"{cn}双层蛋糕", f"{cn}蛋糕"]), parts


def gen_lighthouse(rng: random.Random):
    cn, c1 = _rand_color(rng, ["红色", "蓝色", "黑色", "绿色"])
    parts = [
        _p_cyl(0, 0.22, 0, 0.32, 0.44, col="#ECEFF1"),
        _p_cyl(0, 0.62, 0, 0.28, 0.38, col=c1),
        _p_cyl(0, 0.98, 0, 0.24, 0.36, col="#ECEFF1"),
        _p_cyl(0, 1.28, 0, 0.2, 0.24, col="#FFF176"),
        _p_cone(0, 1.54, 0, 0.26, 0.3, col=c1),
    ]
    return rng.choice([f"{cn}灯塔", f"{cn}海边灯塔"]), parts


def gen_sofa(rng: random.Random):
    cn, c = _rand_color(rng, ["灰色", "蓝色", "米色", "红色", "绿色", "棕色", "粉色"])
    parts = [
        _p_box(0, 0.26, 0, 1.5, 0.3, 0.7, col=c),
        _p_box(0, 0.58, -0.26, 1.5, 0.52, 0.18, col=c),
        _p_box(-0.7, 0.44, 0, 0.16, 0.42, 0.7, col=c),
        _p_box(0.7, 0.44, 0, 0.16, 0.42, 0.7, col=c),
        _p_box(-0.65, 0.06, 0.26, 0.07, 0.12, 0.07, col="#4E342E"),
        _p_box(0.65, 0.06, 0.26, 0.07, 0.12, 0.07, col="#4E342E"),
        _p_box(-0.65, 0.06, -0.26, 0.07, 0.12, 0.07, col="#4E342E"),
        _p_box(0.65, 0.06, -0.26, 0.07, 0.12, 0.07, col="#4E342E"),
    ]
    return rng.choice([f"{cn}沙发", f"{cn}双人沙发"]), parts


def gen_boat(rng: random.Random):
    cn, hull = _rand_color(rng, ["木色", "白色", "蓝色", "红色", "棕色"])
    sn, sail = _rand_color(rng, ["白色", "红色", "黄色", "天蓝"])
    parts = [
        _p_box(0, 0.18, 0, 1.3, 0.26, 0.54, col=hull),
        _p_cone(0.84, 0.18, 0, 0.28, 0.42, 0, 0, -90, col=hull),
        _p_cyl(0, 0.84, 0, 0.035, 1.15, col="#5D4037"),
        _p_box(0.18, 0.88, 0, 0.04, 0.82, 0.56, 0, 90, 0, col=sail),
    ]
    return rng.choice([f"{cn}帆船", f"{cn}小船", f"{sn}帆的{cn}帆船"]), parts


def gen_dumbbell(rng: random.Random):
    cn, c = _rand_color(rng, ["黑色", "蓝色", "红色", "灰色", "粉色", "金色"])
    parts = [
        _p_cyl(0, 0.26, 0, 0.05, 0.9, 0, 0, 90, col="#B0BEC5"),
        _p_cyl(-0.36, 0.26, 0, 0.24, 0.12, 0, 0, 90, col=c),
        _p_cyl(-0.48, 0.26, 0, 0.19, 0.1, 0, 0, 90, col=c),
        _p_cyl(0.36, 0.26, 0, 0.24, 0.12, 0, 0, 90, col=c),
        _p_cyl(0.48, 0.26, 0, 0.19, 0.1, 0, 0, 90, col=c),
    ]
    return rng.choice([f"{cn}哑铃", f"{cn}健身哑铃"]), parts


def gen_donut(rng: random.Random):
    cn, glaze = _rand_color(rng, ["粉色", "棕色", "白色", "黄色", "天蓝", "绿色"])
    parts = [
        _p_torus(0, 0.22, 0, 0.42, 0.18, 90, 0, 0, col="#D7A86E"),
        _p_torus(0, 0.26, 0, 0.42, 0.16, 90, 0, 0, col=glaze),
    ]
    return rng.choice([f"{cn}甜甜圈", f"{cn}圆环"]), parts


def gen_traffic_light(rng: random.Random):
    parts = [
        _p_cyl(0, 0.55, 0, 0.05, 1.1, col="#546E7A"),
        _p_box(0, 1.32, 0, 0.28, 0.68, 0.24, col="#263238"),
        _p_sph(0, 1.52, 0.13, 0.075, col="#E53935"),
        _p_sph(0, 1.32, 0.13, 0.075, col="#FDD835"),
        _p_sph(0, 1.12, 0.13, 0.075, col="#43A047"),
    ]
    return rng.choice(["红绿灯", "交通信号灯", "路口红绿灯"]), parts


def gen_pyramid(rng: random.Random):
    cn, c = _rand_color(rng, ["金色", "米色", "黄色", "白色", "蓝色"])
    parts = [
        _p_cone(0, 0.58, 0, 0.85, 1.15, 0, 45, 0, col=c),
        _p_box(0, 0.03, 0, 1.5, 0.06, 1.5, col="#D7CCC8"),
    ]
    return rng.choice([f"{cn}金字塔", f"{cn}埃及金字塔"]), parts


def gen_hammer(rng: random.Random):
    cn, head = _rand_color(rng, ["银色", "灰色", "金色", "黑色", "蓝色"])
    parts = [
        _p_cyl(0, 0.48, 0, 0.055, 0.96, col="#6D4C41"),
        _p_box(0, 1.02, 0, 0.62, 0.28, 0.28, col=head),
    ]
    return rng.choice([f"{cn}战锤", f"{cn}雷神之锤", f"{cn}锤子"]), parts


def gen_laptop(rng: random.Random):
    cn, c = _rand_color(rng, ["银色", "黑色", "灰色", "白色", "粉色", "蓝色"])
    parts = [
        _p_box(0, 0.03, 0, 0.9, 0.05, 0.62, col=c),
        _p_box(0, 0.34, -0.32, 0.9, 0.6, 0.04, -12, 0, 0, col=c),
        _p_box(0, 0.34, -0.29, 0.82, 0.52, 0.02, -12, 0, 0, col="#1E88E5"),
    ]
    return rng.choice([f"{cn}笔记本电脑", f"{cn}电脑"]), parts


GENERATORS = [
    gen_rocket, gen_house, gen_castle, gen_car, gen_airplane, gen_robot,
    gen_snowman, gen_chair, gen_table, gen_tree, gen_sword, gen_cup,
    gen_lamp, gen_trophy, gen_cat, gen_mushroom, gen_planet, gen_ufo,
    gen_cake, gen_lighthouse, gen_sofa, gen_boat, gen_dumbbell, gen_donut,
    gen_traffic_light, gen_pyramid, gen_hammer, gen_laptop,
]


def build_mixed_3d_sft_jsonl(
    out_path: Path,
    num_3d_samples: int = 40000,
    chat_sft_path: Optional[Path] = None,
    num_chat_samples: int = 30000,
    seed: int = 42,
) -> Path:
    """Create a mixed Chinese SFT JSONL: 3D generation pairs + existing Chinese chat pairs (preserves chat!)."""
    rng = random.Random(seed)
    records = []

    for _ in range(num_3d_samples):
        fn = rng.choice(GENERATORS)
        base_desc, parts = fn(rng)
        smod, sw, sh = rng.choice(SIZE_MODS)
        # Slight natural geometric jitter so the model learns continuous coordinates
        sw *= rng.uniform(0.92, 1.08)
        sh *= rng.uniform(0.92, 1.08)
        parts = _scale_parts(parts, sw, sh)
        desc = f"{smod}{base_desc}"
        user_prompt = rng.choice(PROMPT_TEMPLATES).format(desc=desc)
        reply = f"好的，已为你生成{desc}的3D模型：\n<3d>\n" + "\n".join(parts) + "\n</3d>"
        records.append({
            "conversations": [
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": reply},
            ]
        })

    if chat_sft_path and chat_sft_path.exists() and num_chat_samples > 0:
        chat_added = 0
        with open(chat_sft_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if obj.get("conversations"):
                        records.append(obj)
                        chat_added += 1
                        if chat_added >= num_chat_samples:
                            break
                except Exception:
                    continue
        print(f"✅ 已混入 {chat_added:,} 条中文日常对话（防止遗忘聊天能力）")

    rng.shuffle(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"✅ 已生成 3D+对话 混合 SFT 数据集: {out_path} (共 {len(records):,} 条，其中 3D 样本 {num_3d_samples:,} 条)")
    return out_path


# =============================================================================
# COMPILER: <3d> ... </3d> Text -> Real Colored .GLB 3D Model (via trimesh)
# =============================================================================
def _hex_to_rgba(hex_str: str) -> List[int]:
    h = hex_str.strip().lstrip("#")
    if len(h) == 6:
        try:
            return [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255]
        except ValueError:
            pass
    return [140, 180, 230, 255]


def extract_3d_block(text: str) -> Optional[str]:
    m = re.search(r"<3d>(.*?)</3d>", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"<3d>(.*)", text, flags=re.S | re.I)
    if m2:
        return m2.group(1).strip()
    # Fallback: collect raw primitive lines if present
    lines = [ln.strip() for ln in text.splitlines() if re.match(r"^(box|cyl|sphere|cone|torus)\s+", ln.strip(), re.I)]
    return "\n".join(lines) if lines else None


def compile_3d_to_glb(text: str, out_glb_path: str | Path) -> Tuple[Optional[str], int]:
    """Parse <3d> text output from the LLM and export a real colored .glb 3D file."""
    block = extract_3d_block(text)
    if not block:
        return None, 0

    import numpy as np
    import trimesh

    meshes = []
    for raw_line in block.splitlines():
        toks = raw_line.strip().split()
        if len(toks) < 4:
            continue
        kind = toks[0].lower()
        try:
            px, py, pz = [float(v) for v in toks[1].split(",")[:3]]
            dims = [float(v) for v in toks[2].split(",")]
            rot = [float(v) for v in toks[3].split(",")[:3]] if len(toks) >= 4 else [0.0, 0.0, 0.0]
            col = _hex_to_rgba(toks[4]) if len(toks) >= 5 else [120, 175, 240, 255]
        except Exception:
            continue

        # Clamp dimensions safely so noisy predictions never blow up memory
        dims = [max(0.02, min(4.0, abs(v))) for v in dims]
        mesh = None
        try:
            if kind == "box" and len(dims) >= 3:
                mesh = trimesh.creation.box(extents=dims[:3])
            elif kind == "cyl" and len(dims) >= 2:
                mesh = trimesh.creation.cylinder(radius=dims[0], height=dims[1], sections=24)
                # Align cylinder height along Y-axis (trimesh default is Z-axis)
                mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
            elif kind == "cone" and len(dims) >= 2:
                mesh = trimesh.creation.cone(radius=dims[0], height=dims[1], sections=24)
                # Align cone height along Y-axis and center it vertically
                mesh.apply_transform(trimesh.transformations.translation_matrix([0, 0, -dims[1] / 2]))
                mesh.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
            elif kind == "sphere" and len(dims) >= 1:
                mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
                sx = dims[0]
                sy = dims[1] if len(dims) >= 2 else sx
                sz = dims[2] if len(dims) >= 3 else sx
                mesh.apply_scale([sx, sy, sz])
            elif kind == "torus" and len(dims) >= 2:
                major_r, minor_r = dims[0], min(dims[1], dims[0] * 0.85)
                mesh = trimesh.creation.torus(major_radius=major_r, minor_radius=minor_r, major_sections=28, minor_sections=16)
        except Exception:
            continue

        if mesh is None:
            continue

        # Apply Euler XYZ rotation (degrees) + translation
        rx, ry, rz = [math.radians(a) for a in rot]
        mat = trimesh.transformations.euler_matrix(rx, ry, rz, axes="sxyz")
        mat[:3, 3] = [px, py, pz]
        mesh.apply_transform(mat)
        mesh.visual.vertex_colors = np.tile(np.array(col, dtype=np.uint8), (len(mesh.vertices), 1))
        meshes.append(mesh)

    if not meshes:
        return None, 0

    scene = trimesh.util.concatenate(meshes)
    # Ground neatly at Y=0 and center XZ
    bounds = scene.bounds
    cx = (bounds[0][0] + bounds[1][0]) / 2.0
    cz = (bounds[0][2] + bounds[1][2]) / 2.0
    min_y = bounds[0][1]
    scene.apply_translation([-cx, -min_y, -cz])

    out_p = Path(out_glb_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(out_p))
    return str(out_p), len(meshes)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build Chinese Text-to-3D + Chat Mixed SFT Dataset")
    ap.add_argument("--out", default="./dataset/sft_3d_mix.jsonl")
    ap.add_argument("--chat_sft", default="./dataset/sft_t2t_mini.jsonl")
    ap.add_argument("--num_3d", type=int, default=40000)
    ap.add_argument("--num_chat", type=int, default=30000)
    args = ap.parse_args()
    build_mixed_3d_sft_jsonl(
        Path(args.out),
        num_3d_samples=args.num_3d,
        chat_sft_path=Path(args.chat_sft) if args.chat_sft else None,
        num_chat_samples=args.num_chat,
    )
