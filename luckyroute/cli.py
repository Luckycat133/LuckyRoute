"""CLI entrypoint for moe-hotroute: auto | collect | train-head2 | solve-profiles | calibrate | eval-pareto | bench-standard | plot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .calibrate import run_calibrate_pipeline
from .collect import collect_deepseek_v41_trajectories, discover_corpus_files
from .hot_router import offline_miss_curve_summary
from .plot_figures import main as plot_main
from .prefetch_head import train_head2_suite
from .solve_profiles import build_optimal_profiles


DEFAULT_MODEL_DIR = "/Volumes/Models/omlx-models/DeepSeek-V4.1-Flash-1214"
DEFAULT_HOT_FILE = Path("/Users/jack/.omlx/v41_hot_experts.json")
DEFAULT_DATA_DIR = Path(
    "/Users/jack/.gemini/antigravity/brain/f6f5473f-ffad-43ae-8e20-49451be1e693/scratch/moe_predictor/data"
)
DEFAULT_ARTIFACTS_DIR = Path("/Users/Shared/projects/moe-hotroute/artifacts")
REPO_ROOT = Path("/Users/Shared/projects/moe-hotroute")


def _detect_model_type(model_dir: Path) -> str:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found under {model_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw = cfg.get("model_type") or (cfg.get("text_config") or {}).get("model_type") or ""
    return str(raw).lower()


def _prepare_isolated_omlx_base(
    base_dir: Path,
    model_id: str,
    resident_fraction: float,
    is_deepseek_v41: bool = False,
) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    model_entry = {
        "moe_expert_offload_enabled": True,
        "moe_expert_offload_resident_fraction": float(resident_fraction),
        "mtp_enabled": True,
        "is_pinned": True,
    }
    if is_deepseek_v41:
        model_entry["deepseek_v41_engram_ssd_offload"] = True
    ms = {"version": 4, "models": {model_id: model_entry}}
    (base_dir / "model_settings.json").write_text(json.dumps(ms, indent=2), encoding="utf-8")
    return base_dir


def _print_omlx_launch_snippet(
    model_dir: Path,
    profiles_path: Path,
    base_dir: Path,
    profile_name: str,
    port: int,
) -> None:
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


def main() -> None:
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
    p_cal.add_argument("--corpus-root", type=Path, nargs="+", default=[Path("/Users/Shared/projects/moe-hotroute")])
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

    args = ap.parse_args()
    if args.cmd == "auto":
        model_dir = args.model_dir.resolve()
        mtype = _detect_model_type(model_dir)
        pct = int(round(float(args.resident_fraction) * 100))
        out_dir = (
            args.out_dir.resolve()
            if args.out_dir is not None
            else (DEFAULT_ARTIFACTS_DIR / "bundles" / f"{model_dir.name}_r{pct}")
        )
        print(
            f"[Auto-LuckyRoute] model={model_dir.name} model_type={mtype} "
            f"resident_fraction={args.resident_fraction:.2f} out_dir={out_dir}",
            flush=True,
        )
        if mtype in ("deepseek_v41", "deepseek_v4"):
            profiles_path = run_calibrate_pipeline(
                model_dir=str(model_dir),
                corpus_roots=[REPO_ROOT],
                data_dir=DEFAULT_DATA_DIR,
                out_dir=out_dir,
                hot_file=DEFAULT_HOT_FILE,
                resident_fraction=float(args.resident_fraction),
                recollect=bool(args.recollect),
            )
            base_dir = _prepare_isolated_omlx_base(
                out_dir / "omlx_base",
                model_id=model_dir.name,
                resident_fraction=float(args.resident_fraction),
                is_deepseek_v41=True,
            )
            prof_name = args.profile if args.profile != "lucky_pareto" else "taper_bal_red"
            _print_omlx_launch_snippet(model_dir, profiles_path, base_dir, prof_name, args.port)
        elif mtype in ("qwen4_moe", "qwen4_exp", "mistral_large5", "nemochonk", "glm5_next", "glm5_next_text"):
            from .generalize_eval import run_generalization_study

            low_mem_stream = mtype in ("mistral_large5", "nemochonk", "glm5_next", "glm5_next_text")
            run_generalization_study(
                model_dir=model_dir,
                resident_fraction=float(args.resident_fraction),
                n_calib_tokens=int(args.n_calib_tokens),
                n_eval_tokens=int(args.n_eval_tokens),
                low_mem_stream=low_mem_stream,
                export_bundle=out_dir,
            )
            profiles_path = out_dir / "profiles.json"
            base_dir = _prepare_isolated_omlx_base(
                out_dir / "omlx_base",
                model_id=model_dir.name,
                resident_fraction=float(args.resident_fraction),
                is_deepseek_v41=False,
            )
            _print_omlx_launch_snippet(model_dir, profiles_path, base_dir, args.profile, args.port)
        else:
            raise ValueError(
                f"Unsupported model_type={mtype!r} in {model_dir / 'config.json'}. "
                "Supported: deepseek_v41, qwen4_moe, qwen4_exp, mistral_large5, nemochonk, glm5_next."
            )
    elif args.cmd == "collect":
        files = discover_corpus_files(args.corpus_root, max_files=40)
        split = max(1, int(len(files) * 0.8))
        collect_deepseek_v41_trajectories(
            model_dir=args.model_dir,
            out_dir=args.out_dir,
            train_files=files[:split],
            val_files=files[split:],
            n_train_tokens=args.n_train,
            n_val_tokens=args.n_val,
            resident_fraction=args.resident_fraction,
            hot_experts_file=args.hot_file,
        )
    elif args.cmd == "train-head2":
        train_head2_suite(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            horizons=tuple(args.horizons),
            rank=args.rank,
            epochs=args.epochs,
            min_gain=args.min_gain,
        )
    elif args.cmd == "calibrate":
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
        build_optimal_profiles(data_dir=args.data_dir, out_path=args.out)
    elif args.cmd == "offline-curve":
        res = offline_miss_curve_summary(args.data_dir, args.deltas)
        print(json.dumps(res["summary"], indent=2))
    elif args.cmd == "eval-pareto":
        from .eval_pareto import main as eval_main
        eval_main()
    elif args.cmd == "bench-standard":
        from .bench_standard import main as std_main
        std_main()
    elif args.cmd == "plot":
        plot_main()


if __name__ == "__main__":
    main()
