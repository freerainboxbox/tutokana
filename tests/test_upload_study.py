"""Tests for upload_study.py: run selection, file filtering, model cards, and one repo per run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from huggingface_hub.utils import filter_repo_objects

import upload_study


# --- fixtures -------------------------------------------------------------------------


def _write_run(run_dir: Path, *, payload: int = 4096) -> None:
    """Create a run directory that mirrors what `train.py` leaves behind."""
    (run_dir / "adapter").mkdir(parents=True)
    (run_dir / "adapter" / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    (run_dir / "adapter" / "adapter_model.safetensors").write_bytes(b"x" * payload)
    (run_dir / "heads.safetensors").write_bytes(b"h" * 1024)
    (run_dir / "target_stats.json").write_text('{"mean": 0.0}', encoding="utf-8")
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "config": {
                    "model_id": "google/gemma-4-12B-it",
                    "variant": "heads",
                    "train": {"seed": 7, "epochs": 2},
                    "lora_r": 32,
                    "lora_alpha": 64,
                    "lora_dropout": 0.05,
                    "head_layers": 8,
                    "head_modes": {"phone": "soft_class", "word": "regression"},
                },
            }
        ),
        encoding="utf-8",
    )
    # Intermediate and resume artifacts: local only.
    ckpt = run_dir / "checkpoint-500" / "adapter"
    ckpt.mkdir(parents=True)
    (ckpt / "adapter_model.safetensors").write_bytes(b"c" * payload)
    (run_dir / "checkpoint-500" / "heads.safetensors").write_bytes(b"c" * 1024)
    (run_dir / "resume.json").write_text("{}", encoding="utf-8")
    (run_dir / "resume_state.pt").write_bytes(b"o" * payload)


def _entry(run_id: str, mode: str, round_num: int, seed: int, status: str, eval_modes) -> dict:
    return {
        "run_id": run_id,
        "mode": mode,
        "round": round_num,
        "seed": seed,
        "status": status,
        "resumable": False,
        "last_error": None,
        "evals": [
            {
                "mode": ev,
                "status": "completed" if status == "completed" else "pending",
                "csv_path": f"results/{run_id.replace(mode, ev)}.csv" if status == "completed" else None,
                "json_path": f"results/{run_id.replace(mode, ev)}.json"
                if status == "completed"
                else None,
                "last_error": None,
            }
            for ev in eval_modes
        ],
    }


@pytest.fixture
def study(tmp_path: Path) -> Path:
    """A two-run study with one pending run, evaluation results, and a paused run dir."""
    study_dir = tmp_path / "batch-studies" / "gamma"
    study_dir.mkdir(parents=True)

    runs = [
        _entry("gamma_heads_1_7", "heads", 1, 7, "completed", ["heads"]),
        _entry("gamma_ce_1_8", "ce", 1, 8, "completed", ["ce-std", "ce-rail"]),
        _entry("gamma_raft-rail_1_9", "raft-rail", 1, 9, "pending", ["raft-rail"]),
    ]
    (study_dir / "study_state.json").write_text(
        json.dumps({"prefix": "gamma", "status": "in_progress", "split": "test", "runs": runs}),
        encoding="utf-8",
    )

    for entry in runs:
        if entry["status"] == "pending":
            continue
        _write_run(study_dir / "runs" / entry["run_id"])

    results = study_dir / "results"
    results.mkdir()
    for name in ("gamma_heads_1_7", "gamma_ce-std_1_8", "gamma_ce-rail_1_8"):
        (results / f"{name}.csv").write_text("field,pearson\nword.accuracy,0.4\n", encoding="utf-8")
        (results / f"{name}.json").write_text(
            json.dumps(
                {
                    "run_id": name,
                    "split": "test",
                    "predictions": [[1, 2]],
                    "metrics": {
                        "word.accuracy": {
                            "n": 100,
                            "pearson": 0.4012,
                            "pearson_lo": 0.35,
                            "pearson_hi": 0.45,
                            "spearman": 0.3,
                            "mse": 2.9,
                            "mae": 0.7,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
    return study_dir


class FakeApi:
    """Records every hub call and mirrors the repo file list, without any network."""

    def __init__(self, fail_repos: tuple[str, ...] = ()) -> None:
        self.repos: list[dict] = []
        self.uploads: list[dict] = []
        self.remote: dict[str, set[str]] = {}
        self.fail_repos = set(fail_repos)

    def whoami(self, **_):
        return {"name": "tester"}

    def create_repo(self, repo_id, repo_type="model", private=True, exist_ok=False, **_):
        self.repos.append({"repo_id": repo_id, "private": private, "repo_type": repo_type})
        self.remote.setdefault(repo_id, set())

    def upload_folder(self, repo_id, folder_path, ignore_patterns=None, **kwargs):
        if repo_id in self.fail_repos:
            raise OSError("simulated network drop")
        root = Path(folder_path)
        kept = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            kept.append(path.relative_to(root).as_posix())
        for rel in filter_repo_objects(kept, ignore_patterns=ignore_patterns):
            self.remote[repo_id].add(rel)
        self.uploads.append({"repo_id": repo_id, "kind": "folder", **kwargs})

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, **kwargs):
        self.remote[repo_id].add(path_in_repo)
        self.uploads.append(
            {"repo_id": repo_id, "kind": "file", "path_in_repo": path_in_repo, **kwargs}
        )

    def list_repo_files(self, repo_id, **_):
        return sorted(self.remote.get(repo_id, set()))


# --- selection and filtering ----------------------------------------------------------


def test_checkpoints_stay_local_unless_requested(study: Path) -> None:
    args = upload_study.build_parser().parse_args(["--prefix", "gamma"])
    assert "checkpoint-*" in upload_study.ignore_patterns(args)

    args = upload_study.build_parser().parse_args(["--prefix", "gamma", "--include-checkpoints"])
    assert "checkpoint-*" not in upload_study.ignore_patterns(args)


def test_collect_run_files_drops_resume_and_checkpoints(study: Path) -> None:
    files = upload_study.collect_run_files(
        study / "runs" / "gamma_heads_1_7", upload_study.DEFAULT_IGNORE
    )
    rels = {rel for rel, _, _ in files}
    assert rels == {
        "adapter/adapter_config.json",
        "adapter/adapter_model.safetensors",
        "config.json",
        "heads.safetensors",
        "target_stats.json",
    }


def test_select_runs_defaults_to_completed_only(study: Path) -> None:
    state = json.loads((study / "study_state.json").read_text())
    args = upload_study.build_parser().parse_args(["--prefix", "gamma"])
    assert [e["run_id"] for e in upload_study.select_runs(state, args)] == [
        "gamma_heads_1_7",
        "gamma_ce_1_8",
    ]

    args = upload_study.build_parser().parse_args(["--prefix", "gamma", "--all-statuses"])
    assert len(upload_study.select_runs(state, args)) == 2  # the pending run has nothing to upload

    args = upload_study.build_parser().parse_args(["--prefix", "gamma", "--skip", "gamma_ce_1_8"])
    assert [e["run_id"] for e in upload_study.select_runs(state, args)] == ["gamma_heads_1_7"]


def test_select_runs_rejects_unknown_run_id(study: Path) -> None:
    state = json.loads((study / "study_state.json").read_text())
    args = upload_study.build_parser().parse_args(["--prefix", "gamma", "--only", "gamma_nope"])
    with pytest.raises(SystemExit, match="unknown run id"):
        upload_study.select_runs(state, args)


def test_eval_result_files_follows_the_state_entries(study: Path) -> None:
    state = json.loads((study / "study_state.json").read_text())
    entry = next(e for e in state["runs"] if e["run_id"] == "gamma_ce_1_8")
    files = upload_study.eval_result_files(study, entry)
    assert [p.name for p in files] == [
        "gamma_ce-std_1_8.csv",
        "gamma_ce-std_1_8.json",
        "gamma_ce-rail_1_8.csv",
        "gamma_ce-rail_1_8.json",
    ]


def test_repo_id_for_renders_the_template(study: Path) -> None:
    item = upload_study.RunUpload(
        run_id="gamma_heads_1_7",
        mode="heads",
        round_num=1,
        seed=7,
        status="completed",
        run_dir=study / "runs" / "gamma_heads_1_7",
        files=[],
        eval_files=[],
    )
    assert (
        upload_study.repo_id_for("org", "gamma", item, "{run_id}") == "org/gamma_heads_1_7"
    )
    assert (
        upload_study.repo_id_for("org", "gamma", item, "{prefix}-{mode}-r{round}s{seed}")
        == "org/gamma-heads-r1s7"
    )


# --- model card -----------------------------------------------------------------------


def _plan_item(study: Path, run_id: str = "gamma_heads_1_7") -> upload_study.RunUpload:
    state = json.loads((study / "study_state.json").read_text())
    entry = next(e for e in state["runs"] if e["run_id"] == run_id)
    return upload_study.build_plan(study, [entry], upload_study.DEFAULT_IGNORE, _args())[0]


def _args(argv: tuple[str, ...] = ()):
    return upload_study.build_parser().parse_args(["--prefix", "gamma", *argv])


def test_card_text_carries_front_matter_and_metrics(study: Path) -> None:
    state = json.loads((study / "study_state.json").read_text())
    item = _plan_item(study)
    run_config = json.loads((item.run_dir / "config.json").read_text())
    payload = json.loads((study / "results" / "gamma_heads_1_7.json").read_text())

    card = upload_study.card_text(
        prefix="gamma",
        repo_id="org/gamma_heads_1_7",
        item=item,
        study_state=state,
        run_config=run_config,
        evals=[("heads", payload)],
        tags=["round-1"],
        uploaded_at="2026-12-01T00:00:00",
    )

    assert card.startswith("---\n")
    assert "base_model: google/gemma-4-12B-it" in card
    assert "- lora" in card and "- gamma" in card and "- round-1" in card
    assert "| word.accuracy | 100 | 0.401 | [0.350, 0.450] | 0.300 | 2.900 | 0.700 |" in card
    assert 'subfolder="adapter"' in card
    assert "hf download org/gamma_heads_1_7" in card


# --- end to end (fake API, no network) ------------------------------------------------


def test_main_uploads_one_repo_per_run(study: Path, monkeypatch) -> None:
    import huggingface_hub

    api = FakeApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_: api)

    upload_study.main(
        ["--prefix", "gamma", "--namespace", "org", "--batch-root", str(study.parent)]
    )

    assert [r["repo_id"] for r in api.repos] == ["org/gamma_heads_1_7", "org/gamma_ce_1_8"]
    assert all(r["private"] for r in api.repos)

    cards = [u for u in api.uploads if u.get("path_in_repo") == "README.md"]
    assert len(cards) == 2

    result_uploads = sorted(
        u["path_in_repo"] for u in api.uploads if u.get("path_in_repo", "").startswith("results/")
    )
    assert result_uploads == [
        "results/gamma_ce-rail_1_8.csv",
        "results/gamma_ce-rail_1_8.json",
        "results/gamma_ce-std_1_8.csv",
        "results/gamma_ce-std_1_8.json",
        "results/gamma_heads_1_7.csv",
        "results/gamma_heads_1_7.json",
    ]

    remote = api.list_repo_files("org/gamma_heads_1_7")
    assert "heads.safetensors" in remote
    assert "adapter/adapter_model.safetensors" in remote
    assert not any(path.startswith("checkpoint-") for path in remote)
    assert "resume.json" not in remote and "resume_state.pt" not in remote

    state = json.loads((study / upload_study.UPLOAD_STATE_FILE).read_text())
    assert state["runs"]["gamma_heads_1_7"]["status"] == "uploaded"
    assert state["runs"]["gamma_heads_1_7"]["url"] == "https://huggingface.co/org/gamma_heads_1_7"
    assert "gamma_raft-rail_1_9" not in state["runs"]


def test_main_skips_uploaded_runs_and_uploads_missing_ones(study: Path, monkeypatch) -> None:
    import huggingface_hub

    first = FakeApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_: first)
    argv = ["--prefix", "gamma", "--namespace", "org", "--batch-root", str(study.parent)]
    upload_study.main(argv)
    assert len(first.repos) == 2

    second = FakeApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_: second)
    upload_study.main(argv)
    assert second.repos == []

    upload_study.main([*argv, "--force"])
    assert len(second.repos) == 2


def test_main_creates_public_repos_when_asked(study: Path, monkeypatch) -> None:
    import huggingface_hub

    api = FakeApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_: api)
    upload_study.main(
        ["--prefix", "gamma", "--namespace", "org", "--batch-root", str(study.parent), "--public"]
    )
    assert all(not r["private"] for r in api.repos)


def test_main_uses_the_logged_in_user_as_namespace(study: Path, monkeypatch) -> None:
    import huggingface_hub

    api = FakeApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_: api)
    upload_study.main(["--prefix", "gamma", "--batch-root", str(study.parent)])
    assert [r["repo_id"] for r in api.repos] == ["tester/gamma_heads_1_7", "tester/gamma_ce_1_8"]


def test_dry_run_uploads_nothing(study: Path, monkeypatch) -> None:
    import huggingface_hub

    api = FakeApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_: api)
    upload_study.main(
        ["--prefix", "gamma", "--namespace", "org", "--batch-root", str(study.parent), "--dry-run"]
    )
    assert api.repos == [] and api.uploads == []
    assert not (study / upload_study.UPLOAD_STATE_FILE).exists()


def test_main_records_a_failed_run_and_exits_nonzero(study: Path, monkeypatch) -> None:
    import huggingface_hub

    api = FakeApi(fail_repos=("org/gamma_ce_1_8",))
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_: api)

    with pytest.raises(SystemExit) as exit_info:
        upload_study.main(
            [
                "--prefix",
                "gamma",
                "--namespace",
                "org",
                "--batch-root",
                str(study.parent),
                "--retries",
                "1",
            ]
        )

    assert exit_info.value.code == 1
    state = json.loads((study / upload_study.UPLOAD_STATE_FILE).read_text())
    assert state["runs"]["gamma_heads_1_7"]["status"] == "uploaded"
    assert state["runs"]["gamma_ce_1_8"]["status"] == "failed"
    assert "simulated network drop" in state["runs"]["gamma_ce_1_8"]["last_error"]

    # The failed run is retried on the next call, the good one is skipped.
    ok = FakeApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_: ok)
    upload_study.main(
        ["--prefix", "gamma", "--namespace", "org", "--batch-root", str(study.parent)]
    )
    assert [r["repo_id"] for r in ok.repos] == ["org/gamma_ce_1_8"]


def test_main_refuses_a_missing_study(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no batch study state"):
        upload_study.main(
            ["--prefix", "ghost", "--namespace", "org", "--batch-root", str(tmp_path)]
        )
