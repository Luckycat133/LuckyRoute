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
    p = sub.add_parser("auto"); [p.add_argument(k, **kw) for k, kw in (("--model-dir", dict(type=Path, required=True)), ("--resident-fraction", dict(type=float, default=0.50)), ("--n-eval-tokens", dict(type=int, default=1024)), ("--n-calib-tokens", dict(type=int, default=2048)), ("--out-dir", dict(type=Path, default=None)), ("--profile", dict(type=str, default="lucky_pareto")), ("--port", dict(type=int, default=8088)), ("--recollect", dict(action="store_true")))]
    p = sub.add_parser("collect"); [p.add_argument(k, **kw) for k, kw in (("--model-dir", dict(type=str, default=DEFAULT_MODEL_DIR)), ("--out-dir", dict(type=Path, default=DEFAULT_DATA_DIR)), ("--corpus-root", dict(type=Path, nargs="+", required=True)), ("--n-train", dict(type=int, default=10240)), ("--n-val", dict(type=int, default=2048)), ("--resident-fraction", dict(type=float, default=0.48)), ("--hot-file", dict(type=Path, default=DEFAULT_HOT_FILE)))]
    p = sub.add_parser("train-head2"); [p.add_argument(k, **kw) for k, kw in (("--data-dir", dict(type=Path, default=DEFAULT_DATA_DIR)), ("--out-dir", dict(type=Path, default=DEFAULT_ARTIFACTS_DIR)), ("--rank", dict(type=int, default=32)), ("--epochs", dict(type=int, default=18)), ("--horizons", dict(type=int, nargs="+", default=[1, 2])), ("--min-gain", dict(type=float, default=0.005)))]
    p = sub.add_parser("calibrate"); [p.add_argument(k, **kw) for k, kw in (("--model-dir", dict(type=str, default=DEFAULT_MODEL_DIR)), ("--corpus-root", dict(type=Path, nargs="+", default=[REPO_ROOT])), ("--data-dir", dict(type=Path, default=DEFAULT_DATA_DIR)), ("--out-dir", dict(type=Path, default=DEFAULT_ARTIFACTS_DIR)), ("--hot-file", dict(type=Path, default=DEFAULT_HOT_FILE)), ("--rank", dict(type=int, default=32)), ("--epochs", dict(type=int, default=18)), ("--recollect", dict(action="store_true")))]
    sub.add_parser("solve-profiles").add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR); ap._subparsers._group_actions[0].choices["solve-profiles"].add_argument("--out", type=Path, default=DEFAULT_ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json")
    sub.add_parser("offline-curve").add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR); ap._subparsers._group_actions[0].choices["offline-curve"].add_argument("--deltas", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.20])
    for name in ("eval-pareto", "bench-standard", "plot"): sub.add_parser(name)
    for name in ("install-omlx", "uninstall-omlx"):
        p = sub.add_parser(name); [p.add_argument(k, **kw) for k, kw in (("--omlx-pkg-dir", dict(type=Path, default=None)), ("--dry-run", dict(action="store_true")), ("--accel", dict(action="store_true")))]
        if name == "install-omlx": p.add_argument("--check", action="store_true")
    return ap

def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv); cmd = args.cmd
    if cmd == "auto":
        rf = _validate_resident_fraction(args.resident_fraction)
        if not (1 <= int(args.port) <= 65535): raise ValueError(f"--port must be in [1, 65535], got {args.port}")
        model_dir = args.model_dir.resolve(); mtype = _detect_model_type(model_dir)
        out_dir = args.out_dir.resolve() if args.out_dir is not None else (DEFAULT_ARTIFACTS_DIR / "bundles" / f"{model_dir.name}_r{int(round(rf * 100))}")
        if mtype in ("deepseek_v41", "deepseek_v4"):
            from .calibrate import run_calibrate_pipeline
            profiles_path = run_calibrate_pipeline(model_dir=str(model_dir), corpus_roots=[REPO_ROOT], data_dir=DEFAULT_DATA_DIR, out_dir=out_dir, hot_file=DEFAULT_HOT_FILE, resident_fraction=rf, recollect=bool(args.recollect))
            _print_omlx_launch_snippet(model_dir, profiles_path, _prepare_isolated_omlx_base(out_dir / "omlx_base", model_dir.name, rf, True), args.profile if args.profile != "lucky_pareto" else "taper_bal_red", args.port)
        elif mtype in ("qwen4_moe", "qwen4_exp", "mistral_large5", "nemochonk", "glm5_next", "glm5_next_text"):
            from .generalize_eval import run_generalization_study
            run_generalization_study(model_dir=model_dir, resident_fraction=rf, n_calib_tokens=int(args.n_calib_tokens), n_eval_tokens=int(args.n_eval_tokens), low_mem_stream=mtype in ("mistral_large5", "nemochonk", "glm5_next", "glm5_next_text"), export_bundle=out_dir)
            _print_omlx_launch_snippet(model_dir, out_dir / "profiles.json", _prepare_isolated_omlx_base(out_dir / "omlx_base", model_dir.name, rf, False), args.profile, args.port)
        else: raise ValueError(f"Unsupported model_type={mtype!r}")
    elif cmd == "collect":
        from .collect import collect_deepseek_v41_trajectories, discover_corpus_files
        files = discover_corpus_files(args.corpus_root, max_files=40); split = max(1, int(len(files) * 0.8))
        collect_deepseek_v41_trajectories(args.model_dir, args.out_dir, files[:split], files[split:], args.n_train, args.n_val, _validate_resident_fraction(args.resident_fraction), args.hot_file)
    elif cmd == "train-head2": from .prefetch_head import train_head2_suite; train_head2_suite(args.data_dir, args.out_dir, tuple(args.horizons), args.rank, args.epochs, args.min_gain)
    elif cmd == "calibrate": from .calibrate import run_calibrate_pipeline; run_calibrate_pipeline(args.model_dir, args.corpus_root, args.data_dir, args.out_dir, args.hot_file, rank=args.rank, epochs=args.epochs, recollect=args.recollect)
    elif cmd == "solve-profiles": from .solve_profiles import build_optimal_profiles; build_optimal_profiles(data_dir=args.data_dir, out_path=args.out)
    elif cmd == "offline-curve": from .hot_router import offline_miss_curve_summary; print(json.dumps(offline_miss_curve_summary(args.data_dir, args.deltas)["summary"], indent=2))
    elif cmd in ("eval-pareto", "bench-standard", "plot"): getattr(__import__(f"luckyroute.{cmd.replace('-', '_')}", fromlist=["main"]), "main")()
    elif cmd in ("install-omlx", "uninstall-omlx"):
        mod = __import__(f"luckyroute.{'omlx_patches_089' if args.accel else 'omlx_installer'}", fromlist=["*"]); fn = ("check_omlx_089_status" if args.check else "install_omlx_089_patches") if (cmd == "install-omlx" and args.accel) else ("check_status" if args.check else "install_omlx_bridge") if cmd == "install-omlx" else ("uninstall_omlx_089_patches" if args.accel else "uninstall_omlx_bridge")
        kw = {"luckyroute_repo": REPO_ROOT, "dry_run": args.dry_run} if cmd == "install-omlx" and not getattr(args, "check", False) else ({} if getattr(args, "check", False) else {"dry_run": args.dry_run})
        print(json.dumps(getattr(mod, fn)(args.omlx_pkg_dir, **kw), indent=2))

if __name__ == "__main__": main()
