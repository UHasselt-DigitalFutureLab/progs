#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

TILE = 16  # as in contribution.cu


class Gaussians(NamedTuple):
    xyz: torch.Tensor
    covariance: torch.Tensor
    opacity: torch.Tensor


class Camera(NamedTuple):
    name: str
    position: torch.Tensor
    rotation: torch.Tensor  # camera to world
    tan_x: float  # tangent of half the field of view
    tan_y: float
    width: int
    height: int

    def transform(self, xyz):
        """World to camera coordinates (x right, y down, z forward)."""
        return (xyz - self.position) @ self.rotation


def find_model(path):
    """The .ply file of a model, and the folder with its cameras.json."""
    path = Path(os.path.abspath(path))
    if path.is_dir():
        saved = sorted(path.glob("point_cloud/iteration_*/point_cloud.ply"),
                       key=lambda file: int(file.parent.name.split("_")[1]))
        files = saved[-1:] or [file for file in path.glob("*.ply") if file.name != "progs.ply"]
        if len(files) != 1:
            raise SystemExit(f"Found {len(files)} .ply files in {path}, give the one to sort")
        path = files[0]
    if not path.exists():
        raise SystemExit(f"{path} does not exist")
    for folder in path.parents[:3]:
        if (folder / "cameras.json").exists():
            return path, folder
    raise SystemExit(f"No cameras.json found for {path}")


def to_gaussians(vertices):
    """Positions, covariances and opacities from the values in a 3DGS .ply file."""
    def read(*names):
        return torch.from_numpy(np.stack([vertices[name] for name in names], axis=1)).float().cuda()

    w, x, y, z = F.normalize(read("rot_0", "rot_1", "rot_2", "rot_3")).unbind(1)
    rotation = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=1).view(-1, 3, 3)
    root = rotation * read("scale_0", "scale_1", "scale_2").exp()[:, None]
    return Gaussians(
        xyz=read("x", "y", "z"),
        covariance=root @ root.transpose(1, 2),
        opacity=torch.sigmoid(read("opacity"))[:, 0])


def load_cameras(folder, width=None):
    """Training and test views. Images are at most 1600 pixels wide, as in 3DGS, unless a width is given."""
    cameras = []
    for view in json.loads((folder / "cameras.json").read_text()):
        w = width or min(view["width"], 1600)
        cameras.append(Camera(
            name=view["img_name"],
            position=torch.tensor(view["position"], dtype=torch.float32).cuda(),
            rotation=torch.tensor(view["rotation"], dtype=torch.float32).cuda(),
            tan_x=view["width"] / (2 * view["fx"]),
            tan_y=view["height"] / (2 * view["fy"]),
            width=w,
            height=round(view["height"] * w / view["width"])))

    config = folder / "cfg_args"
    if not config.exists() or "eval=True" not in config.read_text():
        return cameras, []
    # The test views come first: every 8th image, or in Blender scenes a separate set, after which the names repeat.
    names = [camera.name for camera in cameras]
    split = names.index(names[0], 1) if names[0] in names[1:] else len(names[::8])
    return cameras[split:], cameras[:split]


@lru_cache(maxsize=None)
def kernel():
    os.environ.setdefault("CUDA_HOME", "unused")  # PyTorch wants it set, but no CUDA toolkit is needed
    return torch.cuda._compile_kernel(Path(__file__).with_name("contribution.cu").read_text(), "count_tile")


@torch.no_grad()
def view_contribution(gaussians, camera, k=20):
    """Sum of T * alpha per Gaussian, over the k largest contributions of every pixel (0 for all)."""
    assert 0 <= k <= 32
    width, height = camera.width, camera.height
    fx, fy = width / (2 * camera.tan_x), height / (2 * camera.tan_y)

    # projection of the 3DGS rasterizer
    xyz = camera.transform(gaussians.xyz)
    front = torch.nonzero(xyz[:, 2] > 0.2)[:, 0]
    x, y, z = xyz[front].unbind(1)
    center = torch.stack([fx * x / z + (width - 1) / 2, fy * y / z + (height - 1) / 2], dim=1)

    u = (x / z).clamp(-1.3 * camera.tan_x, 1.3 * camera.tan_x)
    v = (y / z).clamp(-1.3 * camera.tan_y, 1.3 * camera.tan_y)
    zero = torch.zeros_like(z)
    jacobian = torch.stack([fx / z, zero, -fx * u / z, zero, fy / z, -fy * v / z], dim=1).view(-1, 2, 3)
    jacobian = jacobian @ camera.rotation.T
    covariance = jacobian @ gaussians.covariance[front] @ jacobian.transpose(1, 2)
    a, b, c = covariance[:, 0, 0] + 0.3, covariance[:, 0, 1], covariance[:, 1, 1] + 0.3
    det = a * c - b * b
    conic_opacity = torch.stack([c / det, -b / det, a / det, gaussians.opacity[front]], dim=1)
    mean = (a + c) / 2
    radius = (3 * (mean + (mean * mean - det).clamp_min(0.1).sqrt()).sqrt()).ceil()[:, None]

    # Gaussians of every tile, front to back
    tiles = torch.tensor([(width + TILE - 1) // TILE, (height + TILE - 1) // TILE], device=xyz.device)
    first = ((center - radius) / TILE).clamp_min(0).minimum(tiles).int()
    size = ((center + radius + TILE - 1) / TILE).clamp_min(0).minimum(tiles).int() - first
    by_depth = z.sort(stable=True).indices
    count = size.prod(1)[by_depth]
    index = by_depth.repeat_interleave(count)
    cell = torch.arange(len(index), device=xyz.device) - (count.cumsum(0) - count).repeat_interleave(count)
    columns = size[index, 0]
    tile = (first[index, 1] + cell // columns) * tiles[0] + first[index, 0] + cell % columns
    tile, by_tile = tile.sort(stable=True)
    tile_start = torch.searchsorted(tile, torch.arange(int(tiles.prod()) + 1, device=xyz.device))

    result = torch.zeros(len(front), device=xyz.device)
    kernel()(grid=(*tiles.tolist(), 1), block=(TILE, TILE, 1), args=[
        tile_start.int(), index[by_tile].int(), center, conic_opacity, width, height, int(tiles[0]), k, result])
    return torch.zeros(len(gaussians.xyz), device=xyz.device).index_copy_(0, front, result)
