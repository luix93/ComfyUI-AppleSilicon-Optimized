"""Install one full MAGI-2 quantization and its auxiliary models."""
import argparse
import shutil
from fnmatch import fnmatchcase
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from backend.encoders import TOKENIZER_FILES, QWEN_REPO, QWEN_REVISION

TEXT_REPOS = {
    "bf16": QWEN_REPO,
    "fp8": "Qwen/Qwen3.5-27B-FP8",
    "gptq": "Qwen/Qwen3.5-27B-GPTQ-Int4",
    "awq": "QuantTrio/Qwen3.5-27B-AWQ",
}
GGUF = ("q4_k_m", "q5_k_m", "q6_k", "q8_0")


VARIANTS = {
    "int4": "MAGI-2-INT4-ConvRot",
    "nvfp4": "MAGI-2-NVFP4",
    "w4a8": "MAGI-2-W4A8-ConvRot",
    "int8": "MAGI-2-INT8-ConvRot",
    "bf16": "MAGI-2",
}


def components(args):
    """Repository, target subdirectory, file patterns, optional single-file rename."""
    if args.tokenizer_only:
        yield QWEN_REPO, "qwen35-tokenizer", TOKENIZER_FILES, None
        return
    if not args.components_only and not args.text_only:
        name = VARIANTS[args.format]
        repo = ("sand-ai/" if args.format == "bf16" else "mesmertech/") + name
        yield repo, name, ["*.safetensors", "*.json", "LICENSE", "NOTICE", "README.md", "SHA256SUMS"], None
    text = args.text_encoder
    if text in GGUF:
        yield QWEN_REPO, "qwen35-tokenizer", TOKENIZER_FILES, None
        yield "unsloth/Qwen3.5-27B-GGUF", "", [f"Qwen3.5-27B-{text.upper()}.gguf"], None
    elif text in TEXT_REPOS:
        repo = TEXT_REPOS[text]
        folder = "text_encoder" if text == "bf16" else repo.split("/")[-1]
        yield repo, folder, ["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE"], None
    if args.text_only:
        return
    yield "sand-ai/MAGI-2-TurboVAED", "turbo_vae", ["*"], None
    yield "earlab/EAR_VAE", "", ["pretrained_weight/ear_vae_44k.pyt"], "ear_vae.pyt"
    if args.i2v:
        yield "Wan-AI/Wan2.2-TI2V-5B", "", ["Wan2.2_VAE.pth"], None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=VARIANTS, default="int4")
    parser.add_argument("--i2v", action="store_true", help="Also download the Wan first-frame encoder")
    parser.add_argument("--models-dir", type=Path, default=Path(__file__).absolute().parents[2] / "models/magi2")
    parser.add_argument("--text-encoder", type=str.lower, choices=[*TEXT_REPOS, *GGUF, "skip"], default="bf16",
                        help="Qwen3.5-27B checkpoint. Use skip to keep a local installation.")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--components-only", action="store_true", help="Skip the transformer")
    scope.add_argument("--text-only", action="store_true", help="Only install the selected text encoder")
    scope.add_argument("--tokenizer-only", action="store_true", help="For a GGUF you already own")
    parser.add_argument("--dry-run", action="store_true", help="Report sizes from Hub metadata without downloading weights")
    args = parser.parse_args()
    if args.text_only and args.text_encoder == "skip":
        parser.error("--text-only needs a text encoder")
    root = args.models_dir.resolve()
    total = existing = 0
    api = HfApi()
    plan = []
    for repo, folder, patterns, rename in components(args):
        dest = root / folder
        rev = {"revision": QWEN_REVISION} if folder == "qwen35-tokenizer" else {}
        info = api.model_info(repo, files_metadata=True, **rev)
        files = {f.rfilename: f.size for f in info.siblings
                 if any(fnmatchcase(f.rfilename, p) for p in patterns)}
        if folder in VARIANTS.values():
            required = {"model.safetensors.index.json", "audio_latent_stats.safetensors"}
            required.update(f"model-{i:05d}-of-00041.safetensors" for i in range(1, 42))
            if not required.issubset(files):
                raise SystemExit(f"{repo} is incomplete. You can run --components-only in the meantime.")
        if not files:
            raise SystemExit(f"Cannot find {patterns} in {repo}.")
        size = sum(files.values())
        total += size
        print(f"{repo}  {size/1e9:,.2f} GB")
        for name, length in files.items():
            target = dest / (rename or name)
            if target.is_file() and target.stat().st_size == length:
                existing += length
        plan.append((repo, dest, patterns, rename, info.sha, size))

    missing = total - existing
    disk = next(p for p in (root, *root.parents) if p.is_dir())
    free = shutil.disk_usage(disk).free
    print(f"Total {total/1e9:,.2f} GB ({total/2**30:,.2f} GiB) under {root}")
    print(f"Missing or different size: {missing/1e9:,.2f} GB. Available: {free/1e9:,.2f} GB.")
    if args.dry_run:
        print("No model files downloaded.")
        return
    if missing > free:
        raise SystemExit("Insufficient space for this download. Choose another --models-dir or a smaller format.")
    for repo, dest, patterns, rename, sha, size in plan:
        if rename:
            target = dest / rename
            if not target.is_file() or target.stat().st_size != size:
                source = hf_hub_download(repo, patterns[0], revision=sha, local_dir=dest)
                Path(source).replace(target)
        else:
            snapshot_download(repo, revision=sha, local_dir=dest, allow_patterns=patterns)
    print(f"Installed under {root}. Refresh the model list in ComfyUI.")


if __name__ == "__main__":
    main()
