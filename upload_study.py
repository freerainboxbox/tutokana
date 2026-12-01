"""Upload every trained model in a batch study to Hugging Face, one model repo per run.

Reads `batch-studies/<prefix>/study_state.json` and uploads each run directory under
`batch-studies/<prefix>/runs/` to its own model repo, named `<namespace>/<run_id>` by default
(e.g. `my-org/alpha_heads_1_12`):

    python upload_study.py --prefix alpha --dry-run
    python upload_study.py --prefix alpha --namespace my-org
    python upload_study.py --prefix alpha --namespace my-org --only alpha_heads_1_12
    python upload_study.py --prefix beta --namespace my-org --all-statuses --public

Each repo mirrors its run directory: `adapter/` (the LoRA adapter), `heads.safetensors`,
`target_stats.json`, and `config.json`. The per-run evaluation CSV/JSON from
`results/` is copied into the same repo under `results/`. Intermediate `checkpoint-*`
directories, `resume.json`, and `resume_state.pt` stay local unless you pass
`--include-checkpoints`, because they duplicate the final weights.

The script writes a model card (`README.md` with YAML front matter) into each repo. The card
carries the base model, the LoRA tags, the training config, and the evaluation table, so the
tags land on Hugging Face without an extra API call.

Only runs whose state says `completed` are uploaded by default. Progress is recorded in
`batch-studies/<prefix>/upload_state.json`, so a rerun skips finished repos; pass `--force` to
re-upload them. Authenticate first with `hf auth login` or `HF_TOKEN`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from tutokana import config as cfg
from tutokana.study import load_study_state, validate_prefix

#: Upload progress marker, written next to `study_state.json`.
UPLOAD_STATE_FILE = "upload_state.json"

#: Paths that stay local by default. Hugging Face matches these patterns with `fnmatch`, where
#: `*` also crosses `/`, so `checkpoint-*` drops every file inside every checkpoint directory.
DEFAULT_IGNORE: tuple[str, ...] = (
    "checkpoint-*",
    "resume.json",
    "resume_state.pt",
    "optimizer*.pt",
    "*.tmp",
    ".?*.tmp",
    ".DS_Store",
    "__pycache__/*",
    "wandb/*",
)

#: Extra patterns dropped when `--include-checkpoints` is set.
CHECKPOINT_IGNORE = "checkpoint-*"

CARD_TAGS = ["lora", "peft", "speech", "pronunciation-assessment", "tutokana"]
CARD_DATASET = "mispeech/speechocean762"


@dataclass
class RunUpload:
    """One run prepared for upload: what to send, where it goes, and how big it is."""

    run_id: str
    mode: str
    round_num: int
    seed: int
    status: str
    run_dir: Path
    #: `(path_in_repo, local path, size in bytes)` for every file in the folder upload.
    files: list[tuple[str, Path, int]]
    #: Evaluation CSV/JSON files for each mode this training run serves.
    eval_files: list[Path]

    @property
    def total_bytes(self) -> int:
        """Run directory plus the evaluation files copied into the same repo."""
        extra = sum(path.stat().st_size for path in self.eval_files if path.exists())
        return sum(size for _, _, size in self.files) + extra


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--prefix",
        required=True,
        help="batch study prefix (the batch-studies/<prefix>/ directory name)",
    )
    parser.add_argument(
        "--namespace",
        default="",
        help="Hugging Face user or org that owns the repos (default: the logged-in user)",
    )
    parser.add_argument(
        "--repo-template",
        default="{run_id}",
        help="repo name template; {run_id}, {prefix}, {mode}, {round}, {seed} are available "
        "(default: {run_id})",
    )
    parser.add_argument(
        "--batch-root",
        default="",
        help=f"batch studies root (default: {cfg.BATCH_DIR})",
    )

    scope = parser.add_argument_group("run selection")
    scope.add_argument(
        "--only",
        nargs="+",
        default=[],
        metavar="RUN_ID",
        help="upload only these run IDs",
    )
    scope.add_argument(
        "--skip",
        nargs="+",
        default=[],
        metavar="RUN_ID",
        help="never upload these run IDs",
    )
    scope.add_argument(
        "--all-statuses",
        action="store_true",
        help="also upload runs that are paused, failed, or abandoned (default: completed only)",
    )

    content = parser.add_argument_group("content")
    content.add_argument(
        "--include-checkpoints",
        action="store_true",
        help="also upload intermediate checkpoint-* directories (they repeat the final weights)",
    )
    content.add_argument(
        "--no-results",
        action="store_true",
        help="do not copy the per-run evaluation CSV/JSON into the repo",
    )
    content.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="PATTERN",
        help="extra fnmatch pattern to exclude, repeatable (e.g. --ignore 'target_stats.json')",
    )
    content.add_argument(
        "--no-card",
        action="store_true",
        help="do not generate a model card README.md",
    )
    content.add_argument(
        "--tag",
        action="append",
        default=[],
        metavar="TAG",
        help="extra model card tag, repeatable",
    )

    target = parser.add_argument_group("target repo")
    target.add_argument(
        "--public",
        action="store_true",
        help="create public repos (default: private)",
    )
    target.add_argument(
        "--token",
        default="",
        help="Hugging Face token (default: HF_TOKEN or the `hf auth login` cache)",
    )
    target.add_argument(
        "--force",
        action="store_true",
        help="re-upload runs that upload_state.json already marks as uploaded",
    )
    target.add_argument(
        "--no-verify",
        action="store_true",
        help="skip the post-upload file list check",
    )
    target.add_argument(
        "--retries",
        type=int,
        default=2,
        help="attempts per repo before it is recorded as failed (default: 2)",
    )
    target.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan (repos, files, sizes) and upload nothing",
    )
    return parser


def _matches(rel: str, patterns: Sequence[str]) -> bool:
    """Apply Hugging Face pattern semantics: a trailing `/` means "everything under it"."""
    normalized = [f"{p}*" if p.endswith("/") else p for p in patterns]
    return any(fnmatchcase(rel, pat) for pat in normalized)


def ignore_patterns(args: argparse.Namespace) -> list[str]:
    """Build the effective ignore list from the defaults plus the CLI overrides."""
    patterns = list(DEFAULT_IGNORE)
    if args.include_checkpoints:
        patterns.remove(CHECKPOINT_IGNORE)
    patterns.extend(args.ignore)
    return patterns


def collect_run_files(run_dir: Path, patterns: Sequence[str]) -> list[tuple[str, Path, int]]:
    """List the files to upload from a run directory as `(path_in_repo, path, size)`."""
    found: list[tuple[str, Path, int]] = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(run_dir).as_posix()
        if _matches(rel, patterns):
            continue
        found.append((rel, path, path.stat().st_size))
    return found


def eval_result_files(study_dir: Path, entry: dict) -> list[Path]:
    """Collect the evaluation CSV/JSON files this training run produced, in mode order."""
    files: list[Path] = []
    for ev in entry.get("evals", []):
        for key in ("csv_path", "json_path"):
            raw = ev.get(key)
            if not raw:
                continue
            path = Path(raw)
            path = path if path.is_absolute() else study_dir / path
            if path.exists():
                files.append(path)
            else:
                print(f"[upload] warning: {entry['run_id']} lists missing {path}", flush=True)
    return files


def select_runs(state: dict, args: argparse.Namespace) -> list[dict]:
    """Pick the scheduled runs to upload, in schedule order."""
    only = set(args.only)
    skip = set(args.skip)
    unknown = only - {entry["run_id"] for entry in state.get("runs", [])}
    if unknown:
        raise SystemExit(
            f"unknown run id(s): {', '.join(sorted(unknown))} — study "
            f"{state.get('prefix')!r} has no such runs"
        )
    chosen: list[dict] = []
    for entry in state.get("runs", []):
        run_id = entry["run_id"]
        if only and run_id not in only:
            continue
        if run_id in skip:
            continue
        status = entry.get("status", "pending")
        if status != "completed" and (status == "pending" or not args.all_statuses):
            print(f"[upload] skipping {run_id}: status is {status}", flush=True)
            continue
        chosen.append(entry)
    return chosen


def build_plan(
    study_dir: Path, runs: Sequence[dict], patterns: Sequence[str], args: argparse.Namespace
) -> list[RunUpload]:
    """Turn selected schedule entries into upload plans, and warn about empty ones."""
    plan: list[RunUpload] = []
    for entry in runs:
        run_id = entry["run_id"]
        run_dir = study_dir / "runs" / run_id
        if not run_dir.is_dir():
            print(f"[upload] skipping {run_id}: no run directory at {run_dir}", flush=True)
            continue
        files = collect_run_files(run_dir, patterns)
        if not files:
            print(f"[upload] skipping {run_id}: nothing left after the ignore filter", flush=True)
            continue
        eval_files = [] if args.no_results else eval_result_files(study_dir, entry)
        plan.append(
            RunUpload(
                run_id=run_id,
                mode=entry.get("mode", ""),
                round_num=int(entry.get("round", 0)),
                seed=int(entry.get("seed", 0)),
                status=entry.get("status", "unknown"),
                run_dir=run_dir,
                files=files,
                eval_files=eval_files,
            )
        )
    return plan


def load_upload_state(study_dir: Path) -> dict:
    """Read `upload_state.json`, or return an empty skeleton."""
    path = Path(study_dir) / UPLOAD_STATE_FILE
    if not path.exists():
        return {"runs": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        print(f"[upload] warning: {path} is corrupt; treating it as empty", flush=True)
        return {"runs": {}}


def save_upload_state(study_dir: Path, state: dict) -> None:
    """Atomically persist `upload_state.json` so an interrupt cannot corrupt it."""
    study_dir = Path(study_dir)
    study_dir.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    target = study_dir / UPLOAD_STATE_FILE
    tmp = study_dir / f".{UPLOAD_STATE_FILE}.tmp"
    tmp.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, target)


def repo_id_for(namespace: str, prefix: str, item: RunUpload, template: str) -> str:
    """Render the repo ID from the namespace and the name template."""
    name = template.format(
        run_id=item.run_id, prefix=prefix, mode=item.mode, round=item.round_num, seed=item.seed
    )
    return f"{namespace}/{name}" if namespace else name


def _fmt(value: Any, digits: int = 3) -> str:
    """Format a metric for the model card table."""
    if isinstance(value, bool) or value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _config_rows(config: dict) -> list[tuple[str, str]]:
    """Select the training config fields worth showing on the card."""
    train = config.get("train", {})
    rows = [
        ("Base model", str(config.get("model_id", "—"))),
        ("Variant", str(config.get("variant", "—"))),
        ("Seed", _fmt(train.get("seed", "—"))),
        ("Epochs", _fmt(train.get("epochs", "—"))),
        ("LoRA r / alpha", f"{_fmt(config.get('lora_r'))} / {_fmt(config.get('lora_alpha'))}"),
        ("LoRA dropout", _fmt(config.get("lora_dropout"))),
        ("Head layers", _fmt(config.get("head_layers"))),
        ("Head modes", ", ".join(f"{k}={v}" for k, v in (config.get("head_modes") or {}).items())),
    ]
    return rows


def _metrics_table(payload: dict) -> str:
    """Render one evaluation result as a Markdown table of PCCs and errors."""
    metrics = payload.get("metrics") or {}
    if not metrics:
        return "_No metrics recorded._\n"
    lines = [
        "| Metric | n | PCC | 95% CI | Spearman | MSE | MAE |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, values in metrics.items():
        if not isinstance(values, dict):
            continue
        lo, hi = values.get("pearson_lo"), values.get("pearson_hi")
        ci = f"[{_fmt(lo)}, {_fmt(hi)}]" if lo is not None and hi is not None else "—"
        lines.append(
            f"| {name} | {_fmt(values.get('n'))} | {_fmt(values.get('pearson'))} | {ci} | "
            f"{_fmt(values.get('spearman'))} | {_fmt(values.get('mse'))} | "
            f"{_fmt(values.get('mae'))} |"
        )
    return "\n".join(lines) + "\n"


def card_text(
    *,
    prefix: str,
    repo_id: str,
    item: RunUpload,
    study_state: dict,
    run_config: dict,
    evals: list[tuple[str, dict]],
    tags: Sequence[str],
    uploaded_at: str,
) -> str:
    """Build the model card for one run, YAML front matter included."""
    base_model = str(run_config.get("config", {}).get("model_id", "google/gemma-4-12B-it"))
    tag_list = list(dict.fromkeys(CARD_TAGS + [prefix, *tags]))
    front = [
        "---",
        "license: gemma",
        "library_name: peft",
        f"base_model: {base_model}",
        "language:",
        "- en",
        "tags:",
        *[f"- {tag}" for tag in tag_list],
        "datasets:",
        f"- {CARD_DATASET}",
        "---",
    ]
    config = run_config.get("config", {})

    body = [
        "",
        f"# {item.run_id}",
        "",
        f"LoRA adapter and scoring heads from the `{prefix}` batch study of **tutokana**, a "
        f"computer-aided pronunciation scoring model. This run trained the `{item.mode}` "
        f"objective with seed `{item.seed}` (round {item.round_num}) and scored phone, word, and "
        f"utterance levels on `speechocean762`.",
        "",
        "The base model is gated. Accept the Gemma terms on the base model page before you load "
        "this adapter.",
        "",
        "## Run",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Study | `{prefix}` |",
        f"| Run ID | `{item.run_id}` |",
        f"| Training mode | `{item.mode}` |",
        f"| Round | {item.round_num} |",
        f"| Seed | {item.seed} |",
        f"| Run status | `{item.status}` |",
        f"| Eval split | `{study_state.get('split', 'test')}` |",
        *[f"| {label} | {value} |" for label, value in _config_rows(config)],
        "",
    ]

    for mode, payload in evals:
        body += [
            f"## Evaluation: `{mode}`",
            "",
            f"Split `{payload.get('split', study_state.get('split', 'test'))}`, "
            f"{len(payload.get('predictions', []) or [])} predictions.",
            "",
            _metrics_table(payload),
            "",
        ]

    body += [
        "## Load the adapter",
        "",
        "```python",
        "import torch",
        "from peft import PeftModel",
        "from transformers import AutoModelForCausalLM",
        "",
        f"base = AutoModelForCausalLM.from_pretrained({base_model!r}, torch_dtype=torch.bfloat16)",
        f"model = PeftModel.from_pretrained(base, {repo_id!r}, subfolder=\"adapter\")",
        "```",
        "",
        "## Re-run the evaluation",
        "",
        "The repo root is a valid tutokana run directory: `heads.safetensors`, "
        "`target_stats.json`, `config.json`, and `adapter/` sit where `train.py` puts them. "
        "Download it and evaluate it again:",
        "",
        "```bash",
        f"hf download {repo_id} --local-dir runs/{repo_id.split('/')[-1]}",
        f"python evaluate.py --run-dir runs/{repo_id.split('/')[-1]} --split test",
        "```",
        "",
        "Inside the codebase, `TutokanaModel.load_trained(run_dir)` reads `heads.safetensors` "
        "and `build_model(..., adapter_dir=run_dir / \"adapter\")` reads the adapter. "
        "`evaluate.py` wires both together.",
        "",
        "The file layout matches a local run directory:",
        "",
        "| Path | Contents |",
        "| --- | --- |",
        "| `adapter/` | LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`) |",
        "| `heads.safetensors` | trained scoring heads |",
        "| `target_stats.json` | target normalization statistics used at training time |",
        "| `config.json` | full run config and phone inventory |",
        "| `results/` | per-mode evaluation CSV and JSON, if uploaded |",
        "",
        "## Provenance",
        "",
        f"Uploaded from `batch-studies/{prefix}/runs/{item.run_id}` on {uploaded_at} by "
        f"`upload_study.py`.",
        "",
    ]
    return "\n".join(front + body)


def _retry(operation: Callable[[], Any], attempts: int, what: str) -> Any:
    """Run an upload operation, retrying transient failures with a short backoff."""
    last: Exception | None = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return operation()
        except Exception as exc:  # noqa: BLE001 — any hub failure is retryable or fatal per run
            last = exc
            if attempt >= attempts:
                break
            print(
                f"[upload]   {what} failed ({exc}); retrying in {5 * attempt}s "
                f"[{attempt}/{attempts}]",
                flush=True,
            )
            time.sleep(5 * attempt)
    raise last if last else RuntimeError(f"{what} failed")


def upload_run(
    *,
    api,
    repo_id: str,
    item: RunUpload,
    card: str,
    private: bool,
    patterns: Sequence[str],
    retries: int,
    verify: bool,
) -> dict:
    """Create the repo, push the run folder, the evaluation files, and the card."""
    _retry(
        lambda: api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True),
        retries,
        f"create_repo {repo_id}",
    )

    commit = f"Upload {item.run_id} ({item.mode}, seed {item.seed})"
    _retry(
        lambda: api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(item.run_dir),
            ignore_patterns=list(patterns),
            commit_message=commit,
        ),
        retries,
        f"upload_folder {item.run_id}",
    )

    for path in item.eval_files:
        _retry(
            lambda p=path: api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=f"results/{path.name}",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Add evaluation result {path.name}",
            ),
            retries,
            f"upload_file {path.name}",
        )

    if card:
        _retry(
            lambda: api.upload_file(
                path_or_fileobj=card.encode("utf-8"),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="model",
                commit_message="Add model card",
            ),
            retries,
            f"upload card for {item.run_id}",
        )

    expected = {rel for rel, _, _ in item.files} | ({"README.md"} if card else set())
    expected |= {f"results/{path.name}" for path in item.eval_files}
    checked = True
    if verify:
        remote = set(_retry(lambda: api.list_repo_files(repo_id, repo_type="model"), retries, "list"))
        missing = sorted(expected - remote)
        if missing:
            checked = False
            print(f"[upload]   {repo_id} is missing {len(missing)} file(s): {missing[:5]}", flush=True)

    return {
        "repo_id": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "status": "uploaded",
        "verified": checked,
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
        "files": len(expected),
        "bytes": item.total_bytes,
    }


def human(bytes_: int) -> str:
    """Format a byte count for the console."""
    value = float(bytes_)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"


def resolve_namespace(api, args: argparse.Namespace) -> str:
    """Use `--namespace`, else the logged-in user's name."""
    if args.namespace:
        return args.namespace
    try:
        name = api.whoami().get("name")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"could not read your Hugging Face user ({exc}); pass --namespace explicitly, "
            "and sign in with `hf auth login` or HF_TOKEN"
        ) from None
    if not name:
        raise SystemExit("Hugging Face returned no username; pass --namespace explicitly")
    print(f"[upload] namespace defaults to the logged-in user: {name}", flush=True)
    return name


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    prefix = validate_prefix(args.prefix)
    batch_root = Path(args.batch_root) if args.batch_root else cfg.BATCH_DIR
    study_dir = batch_root / prefix
    state = load_study_state(study_dir)

    patterns = ignore_patterns(args)
    entries = select_runs(state, args)
    plan = build_plan(study_dir, entries, patterns, args)
    if not plan:
        raise SystemExit(f"nothing to upload for study {prefix!r} (see the skips above)")

    upload_state = load_upload_state(study_dir)
    upload_state.setdefault("runs", {})
    upload_state["prefix"] = prefix
    upload_state["namespace"] = args.namespace

    done = {
        run_id
        for run_id, meta in upload_state["runs"].items()
        if meta.get("status") == "uploaded" and not args.force
    }
    pending = [item for item in plan if item.run_id not in done]
    skipped_done = len(plan) - len(pending)
    if skipped_done:
        print(
            f"[upload] {skipped_done} run(s) already uploaded; pass --force to repeat them",
            flush=True,
        )

    total = sum(item.total_bytes for item in pending)
    print(
        f"[upload] study {prefix!r}: {len(pending)} repo(s), {human(total)} to upload "
        f"({'public' if args.public else 'private'}, "
        f"{'checkpoints included' if args.include_checkpoints else 'checkpoints excluded'})",
        flush=True,
    )

    if args.dry_run:
        for item in pending:
            name = repo_id_for(args.namespace or "<namespace>", prefix, item, args.repo_template)
            print(f"\n[upload] {item.run_id} -> {name} ({human(item.total_bytes)})", flush=True)
            for rel, _, size in item.files:
                print(f"[upload]   {human(size):>10}  {rel}", flush=True)
            for path in item.eval_files:
                print(f"[upload]   {human(path.stat().st_size):>10}  results/{path.name}", flush=True)
            if not args.no_card:
                print(f"[upload]   {'model card':>10}  README.md", flush=True)
        print("\n[upload] dry run only; nothing was uploaded", flush=True)
        return

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - dependency is declared in pyproject.toml
        raise SystemExit(f"huggingface_hub is required: pip install huggingface_hub ({exc})") from None

    api = HfApi(token=args.token or None)
    namespace = resolve_namespace(api, args)

    failed: list[str] = []
    for idx, item in enumerate(pending, start=1):
        repo_id = repo_id_for(namespace, prefix, item, args.repo_template)
        print(
            f"[upload] [{idx}/{len(pending)}] {item.run_id} -> {repo_id} "
            f"({human(item.total_bytes)}, {len(item.files)} files)",
            flush=True,
        )

        run_config: dict = {}
        config_path = item.run_dir / "config.json"
        if config_path.exists():
            try:
                run_config = json.loads(config_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                print(f"[upload]   warning: unreadable {config_path}: {exc}", flush=True)

        evals: list[tuple[str, dict]] = []
        for ev in next(
            (e.get("evals", []) for e in state.get("runs", []) if e["run_id"] == item.run_id), []
        ):
            raw = ev.get("json_path")
            if not raw:
                continue
            path = Path(raw)
            path = path if path.is_absolute() else study_dir / path
            if path.exists():
                try:
                    evals.append((ev["mode"], json.loads(path.read_text(encoding="utf-8"))))
                except json.JSONDecodeError as exc:
                    print(f"[upload]   warning: unreadable {path}: {exc}", flush=True)

        card = ""
        if not args.no_card:
            card = card_text(
                prefix=prefix,
                repo_id=repo_id,
                item=item,
                study_state=state,
                run_config=run_config,
                evals=evals,
                tags=args.tag,
                uploaded_at=datetime.now().isoformat(timespec="seconds"),
            )

        try:
            meta = upload_run(
                api=api,
                repo_id=repo_id,
                item=item,
                card=card,
                private=not args.public,
                patterns=patterns,
                retries=args.retries,
                verify=not args.no_verify,
            )
        except Exception as exc:  # noqa: BLE001 — one bad repo must not stop the batch
            meta = {
                "repo_id": repo_id,
                "status": "failed",
                "last_error": f"{type(exc).__name__}: {exc}",
                "failed_at": datetime.now().isoformat(timespec="seconds"),
                "bytes": item.total_bytes,
            }
            failed.append(item.run_id)
            print(f"[upload]   FAILED {repo_id}: {meta['last_error']}", flush=True)

        upload_state["runs"][item.run_id] = meta
        save_upload_state(study_dir, upload_state)
        if meta.get("status") == "uploaded":
            print(f"[upload]   done: {meta['url']}", flush=True)

    print(
        f"\n[upload] {len(pending) - len(failed)}/{len(pending)} repo(s) uploaded for "
        f"study {prefix!r}; state: {study_dir / UPLOAD_STATE_FILE}",
        flush=True,
    )
    if failed:
        print(f"[upload] failed runs: {', '.join(failed)} — rerun to retry", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
