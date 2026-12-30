"""PRoGS: Progressive Rendering of Gaussian Splats (WACV 2025)"""

import argparse

import torch
from plyfile import PlyData, PlyElement

from gaussians import find_model, load_cameras, to_gaussians, view_contribution


def contribution_order(gaussians, cameras, k=20):
    """Largest contribution to the views first (Sec. 3.1)."""
    total = torch.zeros(len(gaussians.xyz), dtype=torch.float64, device=gaussians.xyz.device)
    for camera in cameras:
        total += view_contribution(gaussians, camera, k)
    return total.sort(descending=True, stable=True).indices


def octree_order(order, xyz, depth=3, steps=100):
    """In every step, all leaves of the octree send the same fraction of their Gaussians (Sec. 3.2)."""
    low, high = xyz.min(0).values, xyz.max(0).values
    size = 1.01 * (high - low).max()
    cell = (((xyz - (low + high) / 2) / size + 0.5) * 2 ** depth).long()
    leaf = (cell[:, 0] * 2 ** depth + cell[:, 1]) * 2 ** depth + cell[:, 2]

    by_leaf = order[leaf[order].sort(stable=True).indices]
    count = torch.unique_consecutive(leaf[by_leaf], return_counts=True)[1]
    rank = torch.arange(len(by_leaf), device=xyz.device) - (count.cumsum(0) - count).repeat_interleave(count)
    step = torch.empty_like(rank)
    step[by_leaf] = rank * steps // count.repeat_interleave(count)
    return order[step[order].sort(stable=True).indices]


def frustum_order(order, xyz, camera, margin=1.3):
    """Gaussians in the view frustum, enlarged by 30%, first (Sec. 3.3)."""
    x, y, z = camera.transform(xyz).unbind(1)
    inside = (z > 0.2) & (x.abs() < margin * camera.tan_x * z) & (y.abs() < margin * camera.tan_y * z)
    return torch.cat([order[inside[order]], order[~inside[order]]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="output folder of 3DGS, or a folder with a .ply file and cameras.json")
    parser.add_argument("--octree", action="store_true", help="spread the order over the scene (Sec. 3.2)")
    parser.add_argument("--frustum", metavar="VIEW", help="start with what this view sees (Sec. 3.3)")
    parser.add_argument("--depth", type=int, default=3, help="octree depth")
    parser.add_argument("--k", type=int, default=20, help="contributions per pixel, at most 32, 0 for all")
    parser.add_argument("--width", type=int, help="width of the training images")
    parser.add_argument("--output", help="default: progs.ply next to cameras.json")
    args = parser.parse_args()

    ply, folder = find_model(args.model)
    vertices = PlyData.read(str(ply))["vertex"].data
    gaussians = to_gaussians(vertices)
    train, test = load_cameras(folder, args.width)
    views = {camera.name: camera for camera in train + test}
    if args.frustum and args.frustum not in views:
        parser.error(f"cameras.json has no view {args.frustum}, only names like {train[0].name}")

    order = contribution_order(gaussians, train, args.k)
    if args.octree:
        order = octree_order(order, gaussians.xyz, args.depth)
    if args.frustum:
        order = frustum_order(order, gaussians.xyz, views[args.frustum])

    output = args.output or folder / "progs.ply"
    PlyData([PlyElement.describe(vertices[order.cpu().numpy()], "vertex")]).write(str(output))
    print(f"Sorted {len(order)} Gaussians using {len(train)} views: {output}")


if __name__ == "__main__":
    main()
