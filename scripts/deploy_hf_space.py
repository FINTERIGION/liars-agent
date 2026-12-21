"""Stage and optionally deploy the Liar's Bar ZeroGPU Gradio Space to Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SPACE_TEMPLATE_DIR = REPO_ROOT / "spaces" / "zerogpu_demo"
SRC_PACKAGE_DIR = REPO_ROOT / "src" / "liars_agent"
DEFAULT_DEMO_CONFIG = REPO_ROOT / "configs" / "hf_zerogpu_demo.yaml"
DEFAULT_ADAPTER_META = REPO_ROOT / "configs" / "hf_rl_adapter_metadata.json"
DEFAULT_CLASSIFIER_WEIGHTS = (
    REPO_ROOT / "results" / "adaptive_v6_20261203" / "models" / "small_classifier_weights.json"
)


def stage_space_bundle(
    output_dir: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    overwrite: bool = False,
) -> Path:
    """Build a self-contained Hugging Face ZeroGPU Space directory without results/ or outputs/."""
    out = Path(output_dir)
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"Staging directory already exists: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    template_dir = repo_root / "spaces" / "zerogpu_demo"
    src_pkg_dir = repo_root / "src" / "liars_agent"
    demo_cfg_path = repo_root / "configs" / "hf_zerogpu_demo.yaml"
    adapter_meta_path = repo_root / "configs" / "hf_rl_adapter_metadata.json"

    for fname in ("app.py", "README.md", "requirements.txt"):
        src_file = template_dir / fname
        if not src_file.exists():
            raise FileNotFoundError(f"Missing Space template file: {src_file}")
        shutil.copy2(src_file, out / fname)

    shutil.copytree(
        src_pkg_dir,
        out / "src" / "liars_agent",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store"),
    )

    cfg = yaml.safe_load(demo_cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("hf_zerogpu_demo.yaml must contain a YAML mapping.")

    configs_out = out / "configs"
    configs_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(adapter_meta_path, configs_out / "hf_rl_adapter_metadata.json")
    cfg["rl_adapter"] = "configs/hf_rl_adapter_metadata.json"

    raw_clf = cfg.get("classifier_weights")
    if raw_clf:
        clf_src = Path(raw_clf)
        if not clf_src.is_absolute():
            clf_src = (repo_root / clf_src).resolve()
        if not clf_src.exists():
            raise FileNotFoundError(f"Configured classifier_weights not found: {clf_src}")
        assets_out = out / "assets"
        assets_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(clf_src, assets_out / "small_classifier_weights.json")
        cfg["classifier_weights"] = "assets/small_classifier_weights.json"

    (configs_out / "hf_zerogpu_demo.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return out


def deploy_space(
    repo_id: str,
    *,
    public: bool = True,
    commit_message: str = "Deploy Liar's Bar Qwen3.5-9B v6 RL ZeroGPU Space",
    stage_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create (if needed) and upload the staged Space bundle to Hugging Face Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        space_hardware="zero-a10g",
        private=not public,
        exist_ok=True,
    )

    if stage_dir is not None:
        staged = stage_space_bundle(stage_dir, overwrite=overwrite)
        commit_info = api.upload_folder(
            folder_path=str(staged),
            repo_id=repo_id,
            repo_type="space",
            commit_message=commit_message,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="liars_space_") as tmp_dir:
            staged = stage_space_bundle(Path(tmp_dir) / "bundle", overwrite=True)
            commit_info = api.upload_folder(
                folder_path=str(staged),
                repo_id=repo_id,
                repo_type="space",
                commit_message=commit_message,
            )
    runtime = api.get_space_runtime(repo_id)
    return {
        "repo_id": repo_id,
        "commit_url": getattr(commit_info, "commit_url", str(commit_info)),
        "stage": getattr(runtime, "stage", None),
        "hardware": getattr(runtime, "hardware", None),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage or deploy the Liar's Bar ZeroGPU Gradio Space to Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id",
        default="FINTERIGION/liars-bar-demo",
        help="Target Hugging Face Space repo ID (default: FINTERIGION/liars-bar-demo)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only stage the Space bundle locally without uploading to Hugging Face Hub",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write staged bundle (required with --dry-run)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite --output-dir if it already exists",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create/update the Space as private instead of public",
    )
    parser.add_argument(
        "--commit-message",
        default="Deploy Liar's Bar Qwen3.5-9B v6 RL ZeroGPU Space",
        help="Commit message when uploading to Hugging Face Hub",
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        if args.output_dir is None:
            parser.error("--dry-run requires --output-dir.")
        staged = stage_space_bundle(args.output_dir, overwrite=args.overwrite)
        print(f"Staged Space bundle at: {staged}")
        return 0

    result = deploy_space(
        args.repo_id,
        public=not args.private,
        commit_message=args.commit_message,
        stage_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    print(f"Deployed Space: https://huggingface.co/spaces/{result['repo_id']}")
    print(f"Commit: {result['commit_url']}")
    print(f"Runtime stage: {result['stage']} | hardware: {result['hardware']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
