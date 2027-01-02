"""CLI entrypoint for moe-hotroute: auto | collect | train-head2 | solve-profiles | calibrate | eval-pareto | bench-standard | plot."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Optional, Sequence

def _env_path(var_name: str, default: Optional[Path] = None) -> Optional[Path]:
    raw = os.environ.get(var_name)
    return Path(raw) if raw else default


REPO_ROOT = _env_path("LUCKYROUTE_REPO_ROOT", Path(__file__).resolve().parent.parent)
DEFAULT_MODEL_DIR = os.environ.get(
    "LUCKYROUTE_MODEL_DIR",
    str(Path.home() / ".omlx" / "models" / "DeepSeek-V4.1-Flash-1214"),
)
DEFAULT_HOT_FILE = _env_path("LUCKYROUTE_HOT_FILE", Path.home() / ".omlx" / "v41_hot_experts.json")
DEFAULT_DATA_DIR = _env_path(
    "LUCKYROUTE_DATA_DIR",
    Path("artifacts/traces/moe_predictor/data"),
)
DEFAULT_ARTIFACTS_DIR = _env_path("LUCKYROUTE_ARTIFACTS_DIR", REPO_ROOT / "artifacts")


def _validate_resident_fraction(resident_fraction: float) -> float:
    rf = float(resident_fraction)
    if not math.isfinite(rf) or rf <= 0.0 or rf > 1.0:
        raise ValueError(f"resident_fraction must be finite and in (0.0, 1.0], got {resident_fraction!r}")
    return rf


def _detect_model_type(model_dir: Path) -> str:
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.exists() and not cfg_path.is_symlink():
        raise FileNotFoundError(f"config.json not found under {model_dir}")
    from ._safety import read_text_bounded

    cfg = json.loads(read_text_bounded(cfg_path))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected JSON object in {cfg_path}")
    text_cfg = cfg.get("text_config")
    raw = cfg.get("model_type") or (text_cfg.get("model_type") if isinstance(text_cfg, dict) else None) or ""
    return str(raw).lower()


def _prepare_isolated_omlx_base(
    base_dir: Path,
    model_id: str,
    resident_fraction: float,
    is_deepseek_v41: bool = False,
) -> Path:
    rf = _validate_resident_fraction(resident_fraction)
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    model_entry = {
        "moe_expert_offload_enabled": True,
        "moe_expert_offload_resident_fraction": rf,
        "mtp_enabled": True,
        "is_pinned": True,
    }
    if is_deepseek_v41:
        model_entry["deepseek_v41_engram_ssd_offload"] = True
    ms = {"version": 4, "models": {model_id: model_entry}}
    from ._safety import atomic_write_text

    atomic_write_text(base_dir / "model_settings.json", json.dumps(ms, indent=2), encoding="utf-8")
    return base_dir


def _print_omlx_launch_snippet(
    model_dir: Path,
    profiles_path: Path,
    base_dir: Path,
    profile_name: str,
    port: int,
) -> None:
    if not (1 <= int(port) <= 65535):
        raise ValueError(f"port must be in [1, 65535], got {port}")
    cmd = (
        f"OMLX_HOTROUTE_REPO={REPO_ROOT} "
        f"OMLX_HOTROUTE_PROFILES_JSON={profiles_path.resolve()} "
        f"OMLX_HOTROUTE_PROFILE={profile_name} "
        f"omlx serve --model-dir {model_dir.resolve().parent} "
        f"--base-path {base_dir.resolve()} --host 127.0.0.1 --port {port}"
    )
    print(
        f"\n[Auto-LuckyRoute] Ready! Launch oMLX with isolated --base-path:\n  {cmd}\n",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="moe-hotroute")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_auto = sub.add_parser(
        "auto",
        help="Auto-detect MoE family from config.json, calibrate Head 0/1/2, and export runnable LuckyRoute bundle",
    )
    p_auto.add_argument("--model-dir", type=Path, required=True, help="Path to local MoE checkpoint directory")
    p_auto.add_argument(
        "--resident-fraction",
        type=float,
        default=0.50,
        help="Target expert RAM residency fraction (e.g. 0.40, 0.50)",
    )
    p_auto.add_argument("--n-eval-tokens", type=int, default=1024, help="Held-out evaluation token count")
    p_auto.add_argument("--n-calib-tokens", type=int, default=2048, help="Calibration token count")
    p_auto.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output bundle directory (default: artifacts/bundles/<model_name>_r<pct>)",
    )
    p_auto.add_argument("--profile", type=str, default="lucky_pareto", help="Profile shown in launch snippet")
    p_auto.add_argument("--port", type=int, default=8088, help="Port shown in launch snippet")
    p_auto.add_argument("--recollect", action="store_true", help="Force trajectory recollection (deepseek_v41)")

    p_col = sub.add_parser("collect", help="Collect per-layer routing trajectories from a local MoE model")
    p_col.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    p_col.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_col.add_argument("--corpus-root", type=Path, nargs="+", required=True)
    p_col.add_argument("--n-train", type=int, default=10240)
    p_col.add_argument("--n-val", type=int, default=2048)
    p_col.add_argument("--resident-fraction", type=float, default=0.48)
    p_col.add_argument("--hot-file", type=Path, default=DEFAULT_HOT_FILE)

    p_h2 = sub.add_parser("train-head2", help="Train hybrid m=1,2 Head 2 + expert embeddings")
    p_h2.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_h2.add_argument("--out-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    p_h2.add_argument("--rank", type=int, default=32)
    p_h2.add_argument("--epochs", type=int, default=18)
    p_h2.add_argument("--horizons", type=int, nargs="+", default=[1, 2])
    p_h2.add_argument("--min-gain", type=float, default=0.005)

    p_cal = sub.add_parser("calibrate", help="One-click end-to-end calibration (collect -> train-head2 -> solve-profiles)")
    p_cal.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    p_cal.add_argument("--corpus-root", type=Path, nargs="+", default=[REPO_ROOT])
    p_cal.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_cal.add_argument("--out-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    p_cal.add_argument("--hot-file", type=Path, default=DEFAULT_HOT_FILE)
    p_cal.add_argument("--rank", type=int, default=32)
    p_cal.add_argument("--epochs", type=int, default=18)
    p_cal.add_argument("--recollect", action="store_true")

    p_sp = sub.add_parser("solve-profiles", help="Solve calibrated 40-layer Head 1 profiles")
    p_sp.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_sp.add_argument("--out", type=Path, default=DEFAULT_ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json")

    p_off = sub.add_parser("offline-curve", help="Compute offline Head 1 miss reduction curve")
    p_off.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_off.add_argument(
        "--deltas",
        type=float,
        nargs="+",
        default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.20],
    )

    sub.add_parser("eval-pareto", help="Run live DeepSeek-V4.1 Quality-vs-Speed Pareto benchmark")
    sub.add_parser("bench-standard", help="Run 20-task standard + 15k-context live oMLX MTP benchmark")
    sub.add_parser("plot", help="Generate SVG figures from benchmark artifacts")

    p_inst = sub.add_parser("install-omlx", help="Install LuckyRoute hook bridge into an oMLX package directory")
    p_inst.add_argument("--omlx-pkg-dir", type=Path, default=None, help="Explicit path to oMLX package directory")
    p_inst.add_argument("--check", action="store_true", help="Check installation status without modifying files")
    p_inst.add_argument("--dry-run", action="store_true", help="Preview installation without modifying files")
    p_inst.add_argument("--accel", action="store_true", help="Also install SHA-256-backed oMLX 0.8.9 lossless kernel/I/O + LuckyRoute patches")

    p_uninst = sub.add_parser("uninstall-omlx", help="Uninstall LuckyRoute hook bridge and restore backup")
    p_uninst.add_argument("--omlx-pkg-dir", type=Path, default=None, help="Explicit path to oMLX package directory")
    p_uninst.add_argument("--dry-run", action="store_true", help="Preview uninstallation without modifying files")
    p_uninst.add_argument("--accel", action="store_true", help="Also uninstall SHA-256-backed oMLX 0.8.9 patches and restore stock files")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "auto":
        rf = _validate_resident_fraction(args.resident_fraction)
        if not (1 <= int(args.port) <= 65535):
            raise ValueError(f"--port must be in [1, 65535], got {args.port}")
        model_dir = args.model_dir.resolve()
        mtype = _detect_model_type(model_dir)
        pct = int(round(rf * 100))
        out_dir = (
            args.out_dir.resolve()
            if args.out_dir is not None
            else (DEFAULT_ARTIFACTS_DIR / "bundles" / f"{model_dir.name}_r{pct}")
        )
        print(
            f"[Auto-LuckyRoute] model={model_dir.name} model_type={mtype} "
            f"resident_fraction={rf:.2f} out_dir={out_dir}",
            flush=True,
        )
        if mtype in ("deepseek_v41", "deepseek_v4"):
            from .calibrate import run_calibrate_pipeline

            profiles_path = run_calibrate_pipeline(
                model_dir=str(model_dir),
                corpus_roots=[REPO_ROOT],
                data_dir=DEFAULT_DATA_DIR,
                out_dir=out_dir,
                hot_file=DEFAULT_HOT_FILE,
                resident_fraction=rf,
                recollect=bool(args.recollect),
            )
            base_dir = _prepare_isolated_omlx_base(
                out_dir / "omlx_base",
                model_id=model_dir.name,
                resident_fraction=rf,
                is_deepseek_v41=True,
            )
            prof_name = args.profile if args.profile != "lucky_pareto" else "taper_bal_red"
            _print_omlx_launch_snippet(model_dir, profiles_path, base_dir, prof_name, args.port)
        elif mtype in ("qwen4_moe", "qwen4_exp", "mistral_large5", "nemochonk", "glm5_next", "glm5_next_text"):
            from .generalize_eval import run_generalization_study

            low_mem_stream = mtype in ("mistral_large5", "nemochonk", "glm5_next", "glm5_next_text")
            run_generalization_study(
                model_dir=model_dir,
                resident_fraction=rf,
                n_calib_tokens=int(args.n_calib_tokens),
                n_eval_tokens=int(args.n_eval_tokens),
                low_mem_stream=low_mem_stream,
                export_bundle=out_dir,
            )
            profiles_path = out_dir / "profiles.json"
            base_dir = _prepare_isolated_omlx_base(
                out_dir / "omlx_base",
                model_id=model_dir.name,
                resident_fraction=rf,
                is_deepseek_v41=False,
            )
            _print_omlx_launch_snippet(model_dir, profiles_path, base_dir, args.profile, args.port)
        else:
            raise ValueError(
                f"Unsupported model_type={mtype!r} in {model_dir / 'config.json'}. "
                "Supported: deepseek_v41, qwen4_moe, qwen4_exp, mistral_large5, nemochonk, glm5_next."
            )
    elif args.cmd == "collect":
        from .collect import collect_deepseek_v41_trajectories, discover_corpus_files

        rf = _validate_resident_fraction(args.resident_fraction)
        files = discover_corpus_files(args.corpus_root, max_files=40)
        split = max(1, int(len(files) * 0.8))
        collect_deepseek_v41_trajectories(
            model_dir=args.model_dir,
            out_dir=args.out_dir,
            train_files=files[:split],
            val_files=files[split:],
            n_train_tokens=args.n_train,
            n_val_tokens=args.n_val,
            resident_fraction=rf,
            hot_experts_file=args.hot_file,
        )
    elif args.cmd == "train-head2":
        from .prefetch_head import train_head2_suite

        train_head2_suite(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            horizons=tuple(args.horizons),
            rank=args.rank,
            epochs=args.epochs,
            min_gain=args.min_gain,
        )
    elif args.cmd == "calibrate":
        from .calibrate import run_calibrate_pipeline

        run_calibrate_pipeline(
            model_dir=args.model_dir,
            corpus_roots=args.corpus_root,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            hot_file=args.hot_file,
            rank=args.rank,
            epochs=args.epochs,
            recollect=args.recollect,
        )
    elif args.cmd == "solve-profiles":
        from .solve_profiles import build_optimal_profiles

        build_optimal_profiles(data_dir=args.data_dir, out_path=args.out)
    elif args.cmd == "offline-curve":
        from .hot_router import offline_miss_curve_summary

        res = offline_miss_curve_summary(args.data_dir, args.deltas)
        print(json.dumps(res["summary"], indent=2))
    elif args.cmd == "eval-pareto":
        from .eval_pareto import main as eval_main

        eval_main()
    elif args.cmd == "bench-standard":
        from .bench_standard import main as std_main

        std_main()
    elif args.cmd == "plot":
        from .plot_figures import main as plot_main

        plot_main()
    elif args.cmd == "install-omlx":
        if getattr(args, "accel", False):
            from .omlx_patches_089 import check_omlx_089_status, install_omlx_089_patches

            if getattr(args, "check", False):
                result = check_omlx_089_status(getattr(args, "omlx_pkg_dir", None))
            else:
                result = install_omlx_089_patches(
                    getattr(args, "omlx_pkg_dir", None),
                    luckyroute_repo=REPO_ROOT,
                    dry_run=bool(getattr(args, "dry_run", False)),
                )
        else:
            from .omlx_installer import check_status, install_omlx_bridge

            if getattr(args, "check", False):
                result = check_status(getattr(args, "omlx_pkg_dir", None))
            else:
                result = install_omlx_bridge(
                    getattr(args, "omlx_pkg_dir", None),
                    luckyroute_repo=REPO_ROOT,
                    dry_run=bool(getattr(args, "dry_run", False)),
                )
        print(json.dumps(result, indent=2))
    elif args.cmd == "uninstall-omlx":
        if getattr(args, "accel", False):
            from .omlx_patches_089 import uninstall_omlx_089_patches

            result = uninstall_omlx_089_patches(
                getattr(args, "omlx_pkg_dir", None),
                dry_run=bool(getattr(args, "dry_run", False)),
            )
        else:
            from .omlx_installer import uninstall_omlx_bridge

            result = uninstall_omlx_bridge(
                getattr(args, "omlx_pkg_dir", None),
                dry_run=bool(getattr(args, "dry_run", False)),
            )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
