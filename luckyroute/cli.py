"""CLI entrypoint for moe-hotroute."""
from __future__ import annotations
import argparse, json, math, os
from pathlib import Path
from typing import Optional, Sequence

def _env_path(k: str, d: Optional[Path] = None) -> Optional[Path]:
    r = os.environ.get(k); return Path(r) if r else d

REPO_ROOT = _env_path("LUCKYROUTE_REPO_ROOT", Path(__file__).resolve().parent.parent)
DEFAULT_MODEL_DIR = os.environ.get("LUCKYROUTE_MODEL_DIR", str(Path.home() / ".omlx/models/DeepSeek-V4.1-Flash-1214"))
DEFAULT_HOT_FILE = _env_path("LUCKYROUTE_HOT_FILE", Path.home() / ".omlx/v41_hot_experts.json")
DEFAULT_DATA_DIR = _env_path("LUCKYROUTE_DATA_DIR", Path("artifacts/traces/moe_predictor/data"))
DEFAULT_ARTIFACTS_DIR = _env_path("LUCKYROUTE_ARTIFACTS_DIR", REPO_ROOT / "artifacts")

def _validate_resident_fraction(rf: float) -> float:
    v = float(rf)
    if not math.isfinite(v) or v <= 0.0 or v > 1.0: raise ValueError(f"resident_fraction must be in (0.0, 1.0], got {rf!r}")
    return v

def _detect_model_type(model_dir: Path) -> str:
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.exists() and not cfg_path.is_symlink(): raise FileNotFoundError(f"config.json not found under {model_dir}")
    from ._safety import read_text_bounded
    cfg = json.loads(read_text_bounded(cfg_path))
    if not isinstance(cfg, dict): raise ValueError(f"Expected JSON object in {cfg_path}")
    tc = cfg.get("text_config")
    return str(cfg.get("model_type") or (tc.get("model_type") if isinstance(tc, dict) else "") or "").lower()

def _prepare_isolated_omlx_base(base_dir: Path, model_id: str, resident_fraction: float, is_deepseek_v41: bool = False) -> Path:
    rf = _validate_resident_fraction(resident_fraction); base_dir = Path(base_dir); base_dir.mkdir(parents=True, exist_ok=True)
    entry = {"moe_expert_offload_enabled": True, "moe_expert_offload_resident_fraction": rf, "mtp_enabled": True, "is_pinned": True}
    if is_deepseek_v41: entry["deepseek_v41_engram_ssd_offload"] = True
    from ._safety import atomic_write_text
    atomic_write_text(base_dir / "model_settings.json", json.dumps({"version": 4, "models": {model_id: entry}}, indent=2), encoding="utf-8")
    return base_dir

def _print_omlx_launch_snippet(model_dir: Path, profiles_path: Path, base_dir: Path, profile_name: str, port: int) -> None:
    if not (1 <= int(port) <= 65535): raise ValueError(f"port must be in [1, 65535], got {port}")
    cmd = (f"OMLX_HOTROUTE_REPO={REPO_ROOT} OMLX_HOTROUTE_PROFILES_JSON={profiles_path.resolve()} "
           f"OMLX_HOTROUTE_PROFILE={profile_name} omlx serve --model-dir {model_dir.resolve().parent} "
           f"--base-path {base_dir.resolve()} --host 127.0.0.1 --port {port}")
    print(f"\n[Auto-LuckyRoute] Ready! Launch oMLX with isolated --base-path:\n  {cmd}\n", flush=True)

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="moe-hotroute"); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("auto"); p.add_argument("--model-dir", type=Path, required=True); p.add_argument("--resident-fraction", type=float, default=0.50)
    p.add_argument("--n-eval-tokens", type=int, default=1024); p.add_argument("--n-calib-tokens", type=int, default=2048)
    p.add_argument("--out-dir", type=Path, default=None); p.add_argument("--profile", type=str, default="lucky_pareto")
    p.add_argument("--port", type=int, default=8088); p.add_argument("--recollect", action="store_true")
    p = sub.add_parser("collect"); p.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR); p.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--corpus-root", type=Path, nargs="+", required=True); p.add_argument("--n-train", type=int, default=10240)
    p.add_argument("--n-val", type=int, default=2048); p.add_argument("--resident-fraction", type=float, default=0.48); p.add_argument("--hot-file", type=Path, default=DEFAULT_HOT_FILE)
    p = sub.add_parser("train-head2"); p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR); p.add_argument("--out-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    p.add_argument("--rank", type=int, default=32); p.add_argument("--epochs", type=int, default=18); p.add_argument("--horizons", type=int, nargs="+", default=[1, 2]); p.add_argument("--min-gain", type=float, default=0.005)
    p = sub.add_parser("calibrate"); p.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR); p.add_argument("--corpus-root", type=Path, nargs="+", default=[REPO_ROOT])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR); p.add_argument("--out-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    p.add_argument("--hot-file", type=Path, default=DEFAULT_HOT_FILE); p.add_argument("--rank", type=int, default=32); p.add_argument("--epochs", type=int, default=18); p.add_argument("--recollect", action="store_true")
    p = sub.add_parser("solve-profiles"); p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR); p.add_argument("--out", type=Path, default=DEFAULT_ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json")
    p = sub.add_parser("offline-curve"); p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR); p.add_argument("--deltas", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.20])
    for name in ("eval-pareto", "bench-standard", "plot"): sub.add_parser(name)
    for name in ("install-omlx", "uninstall-omlx"):
        p = sub.add_parser(name); p.add_argument("--omlx-pkg-dir", type=Path, default=None); p.add_argument("--dry-run", action="store_true"); p.add_argument("--accel", action="store_true")
        if name == "install-omlx": p.add_argument("--check", action="store_true")
    return ap

def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "auto":
        rf = _validate_resident_fraction(args.resident_fraction)
        if not (1 <= int(args.port) <= 65535): raise ValueError(f"--port must be in [1, 65535], got {args.port}")
        model_dir = args.model_dir.resolve(); mtype = _detect_model_type(model_dir)
        out_dir = args.out_dir.resolve() if args.out_dir is not None else (DEFAULT_ARTIFACTS_DIR / "bundles" / f"{model_dir.name}_r{int(round(rf * 100))}")
        if mtype in ("deepseek_v41", "deepseek_v4"):
            from .calibrate import run_calibrate_pipeline
            profiles_path = run_calibrate_pipeline(model_dir=str(model_dir), corpus_roots=[REPO_ROOT], data_dir=DEFAULT_DATA_DIR, out_dir=out_dir, hot_file=DEFAULT_HOT_FILE, resident_fraction=rf, recollect=bool(args.recollect))
            base_dir = _prepare_isolated_omlx_base(out_dir / "omlx_base", model_dir.name, rf, True)
            _print_omlx_launch_snippet(model_dir, profiles_path, base_dir, args.profile if args.profile != "lucky_pareto" else "taper_bal_red", args.port)
        elif mtype in ("qwen4_moe", "qwen4_exp", "mistral_large5", "nemochonk", "glm5_next", "glm5_next_text"):
            from .generalize_eval import run_generalization_study
            run_generalization_study(model_dir=model_dir, resident_fraction=rf, n_calib_tokens=int(args.n_calib_tokens), n_eval_tokens=int(args.n_eval_tokens), low_mem_stream=mtype in ("mistral_large5", "nemochonk", "glm5_next", "glm5_next_text"), export_bundle=out_dir)
            base_dir = _prepare_isolated_omlx_base(out_dir / "omlx_base", model_dir.name, rf, False)
            _print_omlx_launch_snippet(model_dir, out_dir / "profiles.json", base_dir, args.profile, args.port)
        else: raise ValueError(f"Unsupported model_type={mtype!r}")
    elif args.cmd == "collect":
        from .collect import collect_deepseek_v41_trajectories, discover_corpus_files
        files = discover_corpus_files(args.corpus_root, max_files=40); split = max(1, int(len(files) * 0.8))
        collect_deepseek_v41_trajectories(args.model_dir, args.out_dir, files[:split], files[split:], args.n_train, args.n_val, _validate_resident_fraction(args.resident_fraction), args.hot_file)
    elif args.cmd == "train-head2":
        from .prefetch_head import train_head2_suite; train_head2_suite(args.data_dir, args.out_dir, tuple(args.horizons), args.rank, args.epochs, args.min_gain)
    elif args.cmd == "calibrate":
        from .calibrate import run_calibrate_pipeline; run_calibrate_pipeline(args.model_dir, args.corpus_root, args.data_dir, args.out_dir, args.hot_file, rank=args.rank, epochs=args.epochs, recollect=args.recollect)
    elif args.cmd == "solve-profiles":
        from .solve_profiles import build_optimal_profiles; build_optimal_profiles(data_dir=args.data_dir, out_path=args.out)
    elif args.cmd == "offline-curve":
        from .hot_router import offline_miss_curve_summary; print(json.dumps(offline_miss_curve_summary(args.data_dir, args.deltas)["summary"], indent=2))
    elif args.cmd == "eval-pareto":
        from .eval_pareto import main as m; m()
    elif args.cmd == "bench-standard":
        from .bench_standard import main as m; m()
    elif args.cmd == "plot":
        from .plot_figures import main as m; m()
    elif args.cmd == "install-omlx":
        if args.accel:
            from .omlx_patches_089 import check_omlx_089_status, install_omlx_089_patches
            res = check_omlx_089_status(args.omlx_pkg_dir) if args.check else install_omlx_089_patches(args.omlx_pkg_dir, luckyroute_repo=REPO_ROOT, dry_run=args.dry_run)
        else:
            from .omlx_installer import check_status, install_omlx_bridge
            res = check_status(args.omlx_pkg_dir) if args.check else install_omlx_bridge(args.omlx_pkg_dir, luckyroute_repo=REPO_ROOT, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
    elif args.cmd == "uninstall-omlx":
        if args.accel:
            from .omlx_patches_089 import uninstall_omlx_089_patches; res = uninstall_omlx_089_patches(args.omlx_pkg_dir, dry_run=args.dry_run)
        else:
            from .omlx_installer import uninstall_omlx_bridge; res = uninstall_omlx_bridge(args.omlx_pkg_dir, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))

if __name__ == "__main__": main()
