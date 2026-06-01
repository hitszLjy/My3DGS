#!/usr/bin/env python3

import argparse
import importlib
import os
import random
import subprocess
import sys
from dataclasses import dataclass


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SELF_PATH = os.path.abspath(__file__)
sys.path.append(BASE_DIR)
sys.path.append(os.path.abspath(os.path.join(BASE_DIR, "..")))


from arguments import ModelParams, OptimizationParams, PipelineParams, read_config


DEFAULT_FERN_ROOT = "/home/N1_3090U2/gaussian-splatting/data/input/fern"
DEFAULT_OUTPUT_ROOT = "/home/N1_3090U2/gaussian-splatting/data/output/fern_ablation"


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    split_mode: str
    aggressive_clone_from_iter: int
    aggressive_clone_interval: int
    depth_reinit_iter: int
    simp_iteration1: int
    simp_iteration2: int


CUSTOM_MODULE_CHOICES = ["satellite", "aggressive_clone", "depth_reinit", "prune_stage1", "prune_stage2", "double_prune", "full"]


def build_parser() -> tuple[argparse.ArgumentParser, ModelParams, OptimizationParams, PipelineParams]:
    parser = argparse.ArgumentParser(description="Fern ablation launcher for ms_l/train_record.py")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--imp_metric", type=str, default="indoor")
    parser.add_argument("--config_path", type=str)

    parser.add_argument("--aggressive_clone_from_iter", type=int, default=500)
    parser.add_argument("--aggressive_clone_interval", type=int, default=500)
    parser.add_argument("--warn_until_iter", type=int, default=3_000)
    parser.add_argument("--depth_reinit_iter", type=int, default=2_000)
    parser.add_argument("--num_depth_factor", type=float, default=1.0)
    parser.add_argument("--depth_reinit_target_points", type=int, default=None)
    parser.add_argument("--simp_iteration1", type=int, default=12_000)
    parser.add_argument("--simp_iteration2", type=int, default=20_000)
    parser.add_argument("--sampling_factor", type=float, default=0.6)
    parser.add_argument("--lpips_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--modules", nargs="*", choices=CUSTOM_MODULE_CHOICES, default=None)

    parser.add_argument("--mode", choices=["baseline", "depth_reinit", "center_sat", "double_prune", "full", "all"], default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fern_root", type=str, default=DEFAULT_FERN_ROOT)
    parser.add_argument("--output_root", type=str, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--execute", action="store_true", default=False)
    parser.add_argument("--preview_only", action="store_true", default=False)

    return parser, lp, op, pp


def get_experiments(total_iters: int) -> list[ExperimentSpec]:
    no_event = total_iters + 1
    prune_stage1 = min(12_000, max(1, total_iters // 2))
    prune_stage2 = min(20_000, max(prune_stage1 + 1, (total_iters * 2) // 3))
    depth_reinit = min(2_000, total_iters)
    aggressive_clone = 500

    return [
        ExperimentSpec("baseline", "plain", no_event, no_event, no_event, no_event, no_event),
        ExperimentSpec("depth_reinit", "plain", aggressive_clone, aggressive_clone, depth_reinit, no_event, no_event),
        ExperimentSpec("center_sat", "satellite", aggressive_clone, aggressive_clone, no_event, no_event, no_event),
        ExperimentSpec("double_prune", "plain", aggressive_clone, aggressive_clone, no_event, prune_stage1, prune_stage2),
        ExperimentSpec("full", "satellite", aggressive_clone, aggressive_clone, depth_reinit, prune_stage1, prune_stage2),
    ]


def build_custom_spec(modules: list[str], total_iters: int) -> ExperimentSpec:
    no_event = total_iters + 1
    prune_stage1 = min(12_000, max(1, total_iters // 2))
    prune_stage2 = min(20_000, max(prune_stage1 + 1, (total_iters * 2) // 3))
    depth_reinit = min(2_000, total_iters)
    aggressive_clone = 500
    normalized = sorted(set(modules))

    if normalized == ["double_prune"]:
        return ExperimentSpec("custom_double_prune", "plain", aggressive_clone, aggressive_clone, no_event, prune_stage1, prune_stage2)

    if normalized == ["full"]:
        return ExperimentSpec("custom_full", "satellite", aggressive_clone, aggressive_clone, depth_reinit, prune_stage1, prune_stage2)

    name = "custom_" + ("baseline" if not normalized else "+".join(normalized))

    return ExperimentSpec(
        name,
        "satellite" if "satellite" in normalized else "plain",
        aggressive_clone if "aggressive_clone" in normalized else no_event,
        aggressive_clone if "aggressive_clone" in normalized else no_event,
        depth_reinit if "depth_reinit" in normalized else no_event,
        prune_stage1 if "prune_stage1" in normalized else no_event,
        prune_stage2 if "prune_stage2" in normalized else no_event,
    )


def resolve_specs(mode: str, total_iters: int) -> list[ExperimentSpec]:
    specs = {spec.name: spec for spec in get_experiments(total_iters)}
    if mode == "all":
        return list(specs.values())
    return [specs[mode]]


def patch_split_mode(split_mode: str) -> None:
    gaussian_module = importlib.import_module("scene.gaussian_model")
    gaussian_model = gaussian_module.GaussianModel

    original_plain = gaussian_model.densify_and_prune
    original_satellite = gaussian_model.densify_and_prune_mask

    if split_mode == "satellite":
        def densify_and_prune_mask(self, max_grad, min_opacity, extent, max_screen_size, mask_split):
            return original_satellite(self, max_grad, min_opacity, extent, max_screen_size, mask_split)
    else:
        def densify_and_prune_mask(self, max_grad, min_opacity, extent, max_screen_size, mask_split):
            return original_plain(self, max_grad, min_opacity, extent, max_screen_size)

    gaussian_model.densify_and_prune_mask = densify_and_prune_mask


def build_run_name(spec: ExperimentSpec, seed: int) -> str:
    return f"fern_{spec.name}_seed{seed:02d}"


def compute_marks(spec: ExperimentSpec, total_iters: int) -> list[int]:
    marks = [spec.depth_reinit_iter, spec.simp_iteration1, spec.simp_iteration2, total_iters]
    active = sorted({value for value in marks if 0 < value <= total_iters})
    return active


def configure_args(cli_args: argparse.Namespace, parser: argparse.ArgumentParser, lp: ModelParams, op: OptimizationParams, pp: PipelineParams, spec: ExperimentSpec):
    args = read_config(parser)
    args.source_path = cli_args.fern_root
    args.model_path = os.path.join(cli_args.output_root, build_run_name(spec, cli_args.seed))
    args.eval = True
    args.imp_metric = cli_args.imp_metric
    args.iterations = cli_args.iterations
    args.lpips_every = cli_args.lpips_every
    args.save_every = cli_args.save_every
    args.aggressive_clone_from_iter = spec.aggressive_clone_from_iter
    args.aggressive_clone_interval = spec.aggressive_clone_interval
    args.warn_until_iter = cli_args.warn_until_iter
    args.depth_reinit_iter = spec.depth_reinit_iter
    args.num_depth_factor = cli_args.num_depth_factor
    args.simp_iteration1 = spec.simp_iteration1
    args.simp_iteration2 = spec.simp_iteration2
    args.sampling_factor = cli_args.sampling_factor
    args.quiet = cli_args.quiet

    active_marks = compute_marks(spec, cli_args.iterations)
    args.test_iterations = list(active_marks)
    args.save_iterations = list(active_marks)
    args.checkpoint_iterations = list(active_marks)

    if spec.name == "baseline":
        args.aggressive_clone_from_iter = cli_args.iterations + 1
        args.aggressive_clone_interval = cli_args.iterations + 1
        args.simp_iteration1 = cli_args.iterations + 1
        args.simp_iteration2 = cli_args.iterations + 1
        args.depth_reinit_iter = cli_args.iterations + 1
        active_marks = compute_marks(spec, cli_args.iterations)
        args.test_iterations = list(active_marks)
        args.save_iterations = list(active_marks)
        args.checkpoint_iterations = list(active_marks)

    return lp.extract(args), op.extract(args), pp.extract(args), args


def set_seed(seed: int, quiet: bool) -> None:
    import numpy as np
    import torch

    from utils.general_utils import safe_state

    safe_state(quiet)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_single(cli_args: argparse.Namespace, lp: ModelParams, op: OptimizationParams, pp: PipelineParams, spec: ExperimentSpec) -> None:
    import torch
    from gaussian_renderer import network_gui
    import train_record as train_record

    patch_split_mode(spec.split_mode)
    parser, _, _, _ = build_parser()
    dataset, opt, pipe, args = configure_args(cli_args, parser, lp, op, pp, spec)

    set_seed(cli_args.seed, cli_args.quiet)
    print("\n=== Fern ablation run ===")
    print(f"mode: {spec.name}")
    print(f"dataset: {args.source_path}")
    print(f"output: {args.model_path}")
    print(f"split_mode: {spec.split_mode}")
    print(f"depth_reinit_iter: {args.depth_reinit_iter}")
    print(f"simp_iteration1: {args.simp_iteration1}")
    print(f"simp_iteration2: {args.simp_iteration2}")
    print(f"seed: {cli_args.seed}")

    network_gui.init(cli_args.ip, cli_args.port)
    torch.autograd.set_detect_anomaly(cli_args.detect_anomaly)

    train_record.training(
        dataset,
        opt,
        pipe,
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
        args,
    )


def preview(cli_args: argparse.Namespace, spec: ExperimentSpec) -> None:
    run_name = build_run_name(spec, cli_args.seed)
    print(f"python {SELF_PATH} --mode {spec.name} --seed {cli_args.seed} --execute  # {run_name}")


def main() -> None:
    parser, lp, op, pp = build_parser()
    cli_args = parser.parse_args()

    if cli_args.modules is not None:
        spec = build_custom_spec(cli_args.modules, cli_args.iterations)
        if cli_args.execute and not cli_args.preview_only:
            run_single(cli_args, lp, op, pp, spec)
        else:
            preview(cli_args, spec)
        return

    specs = resolve_specs(cli_args.mode, cli_args.iterations)

    if cli_args.mode == "all" and cli_args.execute:
        for spec in specs:
            cmd = [
                sys.executable,
                SELF_PATH,
                "--mode", spec.name,
                "--seed", str(cli_args.seed),
                "--fern_root", cli_args.fern_root,
                "--output_root", cli_args.output_root,
                "--execute",
                "--iterations", str(cli_args.iterations),
                "--lpips_every", str(cli_args.lpips_every),
                "--save_every", str(cli_args.save_every),
                "--aggressive_clone_from_iter", str(cli_args.aggressive_clone_from_iter),
                "--aggressive_clone_interval", str(cli_args.aggressive_clone_interval),
                "--warn_until_iter", str(cli_args.warn_until_iter),
                "--num_depth_factor", str(cli_args.num_depth_factor),
                "--sampling_factor", str(cli_args.sampling_factor),
                "--imp_metric", cli_args.imp_metric,
            ]
            if cli_args.depth_reinit_target_points is not None:
                cmd.extend(["--depth_reinit_target_points", str(cli_args.depth_reinit_target_points)])
            if cli_args.quiet:
                cmd.append("--quiet")
            if cli_args.detect_anomaly:
                cmd.append("--detect_anomaly")
            subprocess.run(cmd, check=True)
        return

    if cli_args.execute and not cli_args.preview_only:
        for spec in specs:
            run_single(cli_args, lp, op, pp, spec)
    else:
        for spec in specs:
            preview(cli_args, spec)


if __name__ == "__main__":
    main()