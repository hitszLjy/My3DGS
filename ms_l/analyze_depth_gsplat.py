import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torchvision

from argparse import ArgumentParser

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(BASE_DIR, "..")))

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render_depth
from scene import Scene
from scene.gaussian_model_o import GaussianModel
from utils.general_utils import safe_state


def depth_to_vis(depth: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    vis = np.zeros_like(depth, dtype=np.float32)
    if mask.any():
        values = depth[mask]
        lo, hi = np.percentile(values, [2.0, 98.0])
        if hi <= lo:
            hi = lo + 1e-6
        vis = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
        vis[~mask] = 0.0
    return torch.from_numpy(vis).float().unsqueeze(0)


def colorize_depth(depth: np.ndarray, mask: np.ndarray, vmin: float, vmax: float) -> torch.Tensor:
    if vmax <= vmin:
        vmax = vmin + 1e-6

    t = np.clip((depth - vmin) / (vmax - vmin), 0.0, 1.0)
    t[~mask] = 0.0

    # Turbo-like 7-stop colormap approximation
    stops = np.array([
        [0.189, 0.071, 0.232],
        [0.231, 0.248, 0.576],
        [0.266, 0.431, 0.769],
        [0.280, 0.620, 0.737],
        [0.300, 0.780, 0.380],
        [0.655, 0.882, 0.195],
        [0.988, 0.781, 0.132],
    ], dtype=np.float32)

    x = t * (len(stops) - 1)
    i0 = np.floor(x).astype(np.int32)
    i1 = np.clip(i0 + 1, 0, len(stops) - 1)
    w = (x - i0)[..., None]
    rgb = (1.0 - w) * stops[i0] + w * stops[i1]
    rgb = rgb.transpose(2, 0, 1)
    return torch.from_numpy(rgb).float()


def main() -> None:
    parser = ArgumentParser(description="Analyze GSPLAT depth maps from a trained model")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    parser.add_argument("--iteration", type=int, default=-1, help="Checkpoint iteration; -1 means latest")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--view_index", type=int, default=-1, help="Single view index; -1 means all views")
    parser.add_argument("--min_occupancy", type=float, default=0.01, help="Pixel validity threshold for (1 - accum_alpha)")
    parser.add_argument("--output_dir", type=str, default="", help="Output folder")
    parser.add_argument("--quiet", action="store_true")

    args = get_combined_args(parser)
    safe_state(args.quiet)

    dataset = model.extract(args)
    pipe = pipeline.extract(args)

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)

        views = scene.getTrainCameras() if args.split == "train" else scene.getTestCameras()
        if args.view_index >= 0:
            if args.view_index >= len(views):
                raise ValueError(f"view_index {args.view_index} out of range [0, {len(views) - 1}]")
            views = [views[args.view_index]]

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        iter_tag = scene.loaded_iter if scene.loaded_iter is not None else args.iteration
        out_dir = args.output_dir or os.path.join(dataset.model_path, "depth_analysis", f"{args.split}_iter_{iter_tag}")
        os.makedirs(out_dir, exist_ok=True)

        csv_path = os.path.join(out_dir, "per_view_stats.csv")
        all_valid_depths = []
        stems = []

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["idx", "image_name", "valid_pixels", "mean", "median", "p95", "max"])

            for idx, view in enumerate(views):
                pkg = render_depth(view, gaussians, pipe, background)
                depth = pkg["rendered_depth"][0].detach().cpu().numpy().astype(np.float32)
                accum_alpha = pkg["accum_alpha"][0].detach().cpu().numpy().astype(np.float32)

                occupancy = 1.0 - accum_alpha
                valid_mask = (occupancy > args.min_occupancy) & (depth > 0.0)

                image_name = getattr(view, "image_name", f"view_{idx:05d}")
                stem = f"{idx:05d}_{image_name}"

                np.save(os.path.join(out_dir, f"{stem}_depth.npy"), depth)
                np.save(os.path.join(out_dir, f"{stem}_valid_mask.npy"), valid_mask.astype(np.uint8))

                vis = depth_to_vis(depth, valid_mask)
                torchvision.utils.save_image(vis, os.path.join(out_dir, f"{stem}_depth_vis.png"))
                stems.append(stem)

                if valid_mask.any():
                    valid_depth = depth[valid_mask]
                    all_valid_depths.append(valid_depth)
                    row = [
                        idx,
                        image_name,
                        int(valid_depth.size),
                        float(valid_depth.mean()),
                        float(np.median(valid_depth)),
                        float(np.percentile(valid_depth, 95.0)),
                        float(valid_depth.max()),
                    ]
                else:
                    row = [idx, image_name, 0, "nan", "nan", "nan", "nan"]

                writer.writerow(row)

        summary = {
            "model_path": dataset.model_path,
            "split": args.split,
            "iteration": int(iter_tag),
            "num_views": len(views),
            "min_occupancy": float(args.min_occupancy),
            "output_dir": out_dir,
        }

        if all_valid_depths:
            merged = np.concatenate(all_valid_depths)
            vmin, vmax = np.percentile(merged, [2.0, 98.0])
            summary["global"] = {
                "valid_pixels": int(merged.size),
                "mean": float(merged.mean()),
                "median": float(np.median(merged)),
                "p95": float(np.percentile(merged, 95.0)),
                "max": float(merged.max()),
                "vis_range": [float(vmin), float(vmax)],
            }

            for stem in stems:
                depth = np.load(os.path.join(out_dir, f"{stem}_depth.npy")).astype(np.float32)
                mask = np.load(os.path.join(out_dir, f"{stem}_valid_mask.npy")).astype(bool)
                color = colorize_depth(depth, mask, vmin, vmax)
                torchvision.utils.save_image(color, os.path.join(out_dir, f"{stem}_depth_vis_global.png"))
        else:
            summary["global"] = {"valid_pixels": 0}

        summary_path = os.path.join(out_dir, "summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(f"[OK] Depth analysis written to: {out_dir}")
        print(f"[OK] Per-view stats: {csv_path}")
        print(f"[OK] Summary: {summary_path}")


if __name__ == "__main__":
    main()
