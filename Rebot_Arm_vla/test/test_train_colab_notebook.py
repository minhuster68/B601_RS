"""Tests for Rebot_Arm_vla/notebooks/train_colab.ipynb (Step 2)."""

import ast
import io
import json
import os
import struct
import sys
import tarfile
from pathlib import Path

import pytest

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "train_colab.ipynb"


def _load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _cell_source(cell: dict) -> str:
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


def _strip_ipython_magics(src: str) -> str:
    cleaned = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            cleaned.append("pass  # stripped ipython magic")
        else:
            cleaned.append(line)
    return "\n".join(cleaned) + "\n"


def _load_cell_helpers(cell_id: str, extra_globals: dict | None = None) -> dict:
    nb = _load_notebook()
    cell = next(c for c in nb["cells"] if c.get("id") == cell_id)
    ns: dict = dict(extra_globals or {})
    exec(_cell_source(cell), ns)
    return ns


def _load_cell6_helpers() -> dict:
    return _load_cell_helpers("cell-6-train-helpers-and-run", {"_B601_RUN_TRAINING": False})


def _valid_safetensors_bytes(header: str = "{}") -> bytes:
    header_bytes = header.encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes


def _make_checkpoint(
    ckpt_dir: Path,
    *,
    scheduler: dict | None = None,
    mixed_precision: str = "no",
    ema: dict | None = None,
    omit: tuple[str, ...] = (),
    empty: tuple[str, ...] = (),
    overrides: dict[str, bytes | str] | None = None,
    preprocessor: dict | None = None,
    postprocessor: dict | None = None,
    extra_files: dict[str, bytes | str] | None = None,
) -> Path:
    pretrained = ckpt_dir / "pretrained_model"
    state = ckpt_dir / "training_state"
    pretrained.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)

    train_cfg = {
        "scheduler": scheduler,
        "accelerator": {"mixed_precision": mixed_precision},
        "ema": ema,
    }
    st_bytes = _valid_safetensors_bytes('{"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}') + b"\x00\x00\x00\x00"
    files: dict[str, bytes | str] = {
        "pretrained_model/config.json": '{"type": "act"}',
        "pretrained_model/model.safetensors": st_bytes,
        "pretrained_model/train_config.json": json.dumps(train_cfg),
        "pretrained_model/policy_preprocessor.json": json.dumps(preprocessor if preprocessor is not None else {}),
        "pretrained_model/policy_postprocessor.json": json.dumps(postprocessor if postprocessor is not None else {}),
        "training_state/training_step.json": '{"step": 10000}',
        "training_state/rng_state.safetensors": st_bytes,
        "training_state/optimizer_state.safetensors": st_bytes,
        "training_state/optimizer_param_groups.json": "[]",
    }
    if scheduler is not None:
        files["training_state/scheduler_state.json"] = "{}"
    if mixed_precision == "fp16":
        files["training_state/scaler_state.json"] = "{}"
    if ema is not None:
        files["training_state/ema_state.safetensors"] = st_bytes
    if extra_files:
        files.update(extra_files)
    if overrides:
        files.update(overrides)

    for rel, content in files.items():
        if rel in omit:
            continue
        target = ckpt_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel in empty:
            target.write_bytes(b"")
        elif isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")

    return ckpt_dir


def test_notebook_schema():
    nb = _load_notebook()
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    assert isinstance(nb["metadata"], dict)
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
    assert nb["metadata"]["accelerator"] == "GPU"
    assert "colab" in nb["metadata"]

    cells = nb["cells"]
    assert len(cells) == 9
    ids = [c["id"] for c in cells]
    assert len(ids) == len(set(ids)), "Cell IDs must be unique for nbformat 4.5"

    assert cells[0]["cell_type"] == "markdown"
    assert cells[-1]["cell_type"] == "markdown"
    for cell in cells:
        assert cell["cell_type"] in ("markdown", "code")
        assert _cell_source(cell).strip()
        if cell["cell_type"] == "code":
            assert "outputs" in cell and isinstance(cell["outputs"], list)
            assert "execution_count" in cell


def test_code_cells_compile():
    nb = _load_notebook()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = _strip_ipython_magics(_cell_source(cell))
        ast.parse(src, filename=cell["id"])


def test_static_safety_and_pins():
    nb = _load_notebook()
    cells_by_id = {c["id"]: _cell_source(c) for c in nb["cells"]}
    full_text = "\n".join(cells_by_id.values())

    assert "d490e472" in full_text
    assert "--wandb" not in full_text
    assert "--trackio.enable=false" in full_text
    assert "--policy.push_to_hub=false" in full_text
    assert "--output_dir=/content/drive/" not in full_text
    assert "@param" in full_text
    assert "Disconnect and delete runtime" in full_text
    assert "cam_ext" in full_text and "cam_wrist" in full_text
    assert "camera1" in full_text and "camera2" in full_text

    # M6: Cell 1, Cell 4, Cell 5, and Cell 7 must NOT import torch, numpy, or lerobot
    # in the notebook kernel (Cell 5 must also not import matplotlib).
    def _all_imports(cell_src: str) -> set[str]:
        tree = ast.parse(cell_src)
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mods.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        return mods

    for cid, forbidden in (
        ("cell-1-gpu-check", {"torch", "numpy"}),
        ("cell-4-install-lerobot", {"torch", "numpy", "lerobot"}),
        ("cell-5-preview-dataset", {"matplotlib", "numpy", "torch", "lerobot"}),
        ("cell-7-verify-and-export", {"torch", "numpy", "lerobot"}),
    ):
        found = _all_imports(cells_by_id[cid]) & forbidden
        assert not found, f"{cid} must not import {sorted(found)} in notebook kernel"

    # Embedded subprocess scripts must parse cleanly as valid Python.
    c4_ns = _load_cell_helpers("cell-4-install-lerobot", {"_B601_RUN_INSTALL": False})
    c5_ns = _load_cell_helpers("cell-5-preview-dataset", {"_B601_RUN_PREVIEW": False})
    c7_ns = _load_cell_helpers("cell-7-verify-and-export", {"_B601_RUN_EXPORT": False})
    ast.parse(c4_ns["_VERIFY_INSTALL_SCRIPT"], filename="_VERIFY_INSTALL_SCRIPT")
    ast.parse(c5_ns["_PREVIEW_SCRIPT"], filename="_PREVIEW_SCRIPT")
    ast.parse(c7_ns["_VERIFY_CKPT_SCRIPT"], filename="_VERIFY_CKPT_SCRIPT")

    # M3, m7, m11: lock, process-group cleanup, and TQDM_DISABLE.
    cell6_src = cells_by_id["cell-6-train-helpers-and-run"]
    assert "threading.Lock()" in cell6_src
    assert "start_new_session=True" in cell6_src
    assert "os.killpg" in cell6_src
    assert 'TQDM_DISABLE' in cell6_src
    assert "--accelerator.mixed_precision=" in cell6_src

    # m9: Cell 3 uses filter="data" and .extract_complete sentinel.
    cell3_src = cells_by_id["cell-3-mount-unpack"]
    assert 'filter="data"' in cell3_src
    assert ".extract_complete" in cell3_src

    # m10: Cell 7 uses find_latest_complete_checkpoint and policy-agnostic loading.
    cell7_src = cells_by_id["cell-7-verify-and-export"]
    assert "find_latest_complete_checkpoint" in cell7_src
    assert "PreTrainedConfig.from_pretrained" in cell7_src
    assert "get_policy_class" in cell7_src

    # Cell 4 defines extras for all 5 policies.
    cell4_src = cells_by_id["cell-4-install-lerobot"]
    assert '"diffusion": "[training,diffusion]"' in cell4_src
    assert '"multi_task_dit": "[training,multi-task-dit]"' in cell4_src
    assert '"xvla": "[training,xvla]"' in cell4_src

    # N12: Cell 8 checklist mentions processor safetensors.
    assert "policy_preprocessor_step_*.safetensors" in cells_by_id["cell-8-disconnect-reminder"]
    assert "policy_postprocessor_step_*.safetensors" in cells_by_id["cell-8-disconnect-reminder"]


def test_cell4_preloaded_change_does_not_raise_restart(monkeypatch, capsys):
    import subprocess
    import types

    ns = _load_cell_helpers(
        "cell-4-install-lerobot",
        {
            "_B601_RUN_INSTALL": False,
            "POLICY_TYPE": "diffusion",
            "LEROBOT_GIT_REF": "d490e472",
            "ENABLE_WANDB": False,
        },
    )

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setitem(sys.modules, "numpy", types.SimpleNamespace(__version__="2.4.0"))

    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if len(cmd) >= 3 and cmd[1] == "-c" and "importlib.metadata" in cmd[2]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"torch": "2.7.0", "numpy": "2.2.6"}) + "\n"
            )
        if len(cmd) == 3 and cmd[1] == "-c" and cmd[2] == ns["_VERIFY_INSTALL_SCRIPT"]:
            assert kwargs.get("stdout") == subprocess.PIPE
            assert kwargs.get("stderr") == subprocess.STDOUT
            assert kwargs.get("text") is True
            return subprocess.CompletedProcess(cmd, 0, stdout="lerobot version : 0.7.1\n")
        if cmd == ["lerobot-train", "--help"]:
            assert kwargs.get("stdout") == subprocess.PIPE
            assert kwargs.get("stderr") == subprocess.STDOUT
            assert kwargs.get("text") is True
            return subprocess.CompletedProcess(cmd, 0, stdout="usage: lerobot-train\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    ns["_install_and_verify"]()
    out = capsys.readouterr().out

    assert ns["PRELOADED_PKG_CHANGED"] == {"numpy": ("2.4.0", "2.2.6")}
    assert "KHÔNG cần Restart session" in out
    assert "lerobot version : 0.7.1" in out
    assert any(
        cmd[1:4] == ["-m", "pip", "install"]
        and "lerobot[training,diffusion] @ git+https://github.com/Seeed-Projects/lerobot.git@d490e472" in cmd
        for cmd in calls
    )
    assert any(
        len(cmd) == 3 and cmd[1] == "-c" and cmd[2] == ns["_VERIFY_INSTALL_SCRIPT"]
        for cmd in calls
    )
    assert any(cmd == ["lerobot-train", "--help"] for cmd in calls)

    # Re-running Cell 4 when no new changes occur must preserve prior PRELOADED_PKG_CHANGED.
    monkeypatch.setitem(sys.modules, "numpy", types.SimpleNamespace(__version__="2.2.6"))
    ns_rerun = _load_cell_helpers(
        "cell-4-install-lerobot",
        {
            "_B601_RUN_INSTALL": False,
            "POLICY_TYPE": "diffusion",
            "LEROBOT_GIT_REF": "d490e472",
            "ENABLE_WANDB": False,
            "PRELOADED_PKG_CHANGED": ns["PRELOADED_PKG_CHANGED"],
        },
    )
    assert ns_rerun["PRELOADED_PKG_CHANGED"] == {"numpy": ("2.4.0", "2.2.6")}
    ns_rerun["_install_and_verify"]()
    assert ns_rerun["PRELOADED_PKG_CHANGED"] == {"numpy": ("2.4.0", "2.2.6")}

    # On non-zero exit from lerobot-train --help, captured output is printed before raising.
    def _fake_help_fail(cmd, **kwargs):
        if len(cmd) >= 3 and cmd[1] == "-c" and "importlib.metadata" in cmd[2]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"torch": "2.7.0", "numpy": "2.2.6"}) + "\n"
            )
        if cmd == ["lerobot-train", "--help"]:
            return subprocess.CompletedProcess(cmd, 2, stdout="cli help boom\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="")

    monkeypatch.setattr(subprocess, "run", _fake_help_fail)
    with pytest.raises(subprocess.CalledProcessError):
        ns_rerun["_install_and_verify"]()
    assert "cli help boom" in capsys.readouterr().out


def test_cell5_and_cell7_subprocess_helpers(tmp_path: Path, monkeypatch, capsys):
    import subprocess

    c5_ns = _load_cell_helpers("cell-5-preview-dataset", {"_B601_RUN_PREVIEW": False})
    c7_ns = _load_cell_helpers("cell-7-verify-and-export", {"_B601_RUN_EXPORT": False})

    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        assert kwargs.get("stdout") == subprocess.PIPE
        assert kwargs.get("stderr") == subprocess.STDOUT
        assert kwargs.get("text") is True
        return subprocess.CompletedProcess(cmd, 0, stdout=f"ok:{cmd[3] if len(cmd) > 3 else ''}\n")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    repo_id = "local/b601_test'; import os; #"
    dataset_dir = tmp_path / "ds 'quote'"
    dataset_dir_name = "ds_name_unique_token"
    preview_png = tmp_path / "nested" / "dir" / "preview.png"
    assert not preview_png.parent.exists()
    result_path = c5_ns["run_dataset_preview"](repo_id, dataset_dir, dataset_dir_name, preview_png)
    assert preview_png.parent.is_dir()
    assert result_path == preview_png
    assert f"ok:{repo_id}" in capsys.readouterr().out
    assert len(calls) == 1
    cmd5 = calls[0]
    assert cmd5[0] == sys.executable
    assert cmd5[1] == "-c"
    assert cmd5[2] == c5_ns["_PREVIEW_SCRIPT"]
    assert cmd5[3:] == [repo_id, str(dataset_dir), dataset_dir_name, str(preview_png)]
    for val in (repo_id, str(dataset_dir), dataset_dir_name, str(preview_png)):
        assert val not in cmd5[2]

    pretrained_dir = tmp_path / "ckpt_010000" / "pretrained_model"
    c7_ns["verify_checkpoint_in_subprocess"](pretrained_dir)
    assert f"ok:{pretrained_dir}" in capsys.readouterr().out
    assert len(calls) == 2
    cmd7 = calls[1]
    assert cmd7[0] == sys.executable
    assert cmd7[1] == "-c"
    assert cmd7[2] == c7_ns["_VERIFY_CKPT_SCRIPT"]
    assert cmd7[3:] == [str(pretrained_dir)]
    assert str(pretrained_dir) not in cmd7[2]

    # Non-zero exits print captured output before raising CalledProcessError.
    def _fake_fail(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="subproc error detail\n")

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    with pytest.raises(subprocess.CalledProcessError):
        c5_ns["run_dataset_preview"](repo_id, dataset_dir, dataset_dir_name, preview_png)
    assert "subproc error detail" in capsys.readouterr().out
    with pytest.raises(subprocess.CalledProcessError):
        c7_ns["verify_checkpoint_in_subprocess"](pretrained_dir)
    assert "subproc error detail" in capsys.readouterr().out


def test_cell6_detect_cuda_capability_subprocess_when_pkg_changed(monkeypatch):
    import subprocess
    import types

    calls: list[list[str]] = []
    stdout_payload = "[8, 0]\n"

    def _fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout_payload)

    monkeypatch.setattr(subprocess, "run", _fake_run)

    # When torch changed on disk, use subprocess and never touch in-kernel torch.
    ns_changed = _load_cell_helpers(
        "cell-6-train-helpers-and-run",
        {
            "_B601_RUN_TRAINING": False,
            "PRELOADED_PKG_CHANGED": {"torch": ("2.6.0", "2.7.0")},
        },
    )
    assert ns_changed["_detect_cuda_capability"]() == (8, "8.0")
    assert len(calls) == 1
    assert calls[0][0] == sys.executable
    assert calls[0][1] == "-c"

    # When numpy (not torch) changed on disk, also route to subprocess.
    calls.clear()
    ns_numpy = _load_cell_helpers(
        "cell-6-train-helpers-and-run",
        {
            "_B601_RUN_TRAINING": False,
            "PRELOADED_PKG_CHANGED": {"numpy": ("2.4.0", "2.2.6")},
        },
    )
    assert ns_numpy["_detect_cuda_capability"]() == (8, "8.0")
    assert len(calls) == 1

    # "null" -> (None, "unavailable")
    stdout_payload = "null\n"
    assert ns_numpy["_detect_cuda_capability"]() == (None, "unavailable")

    # Stray warning line before JSON parses cleanly from the last non-empty line.
    stdout_payload = "UserWarning: some noisy import warning\n[8, 0]\n\n"
    assert ns_numpy["_detect_cuda_capability"]() == (8, "8.0")

    # When PRELOADED_PKG_CHANGED is empty, use in-kernel torch without subprocess.
    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def get_device_capability(_idx: int) -> tuple[int, int]:
            return (8, 9)

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=_FakeCuda()))
    calls.clear()
    ns_clean = _load_cell_helpers(
        "cell-6-train-helpers-and-run",
        {"_B601_RUN_TRAINING": False, "PRELOADED_PKG_CHANGED": {}},
    )
    assert ns_clean["_detect_cuda_capability"]() == (8, "8.9")
    assert calls == []


def test_validate_safe_name():
    h = _load_cell_helpers("cell-2-config")
    validate = h["validate_safe_name"]

    assert validate("act_pick_v1", "RUN_NAME") == "act_pick_v1"
    assert validate("lerobot_pick_corner_bracket.tar", "DATASET_TAR_NAME") == "lerobot_pick_corner_bracket.tar"
    assert validate("run-1.2_ok", "RUN_NAME") == "run-1.2_ok"

    for bad in ("", ".", "..", ".hidden", "a..b", "a/b", "a\\b", "has space", "bad;cmd", "run\nname"):
        with pytest.raises(ValueError):
            validate(bad, "TEST_FIELD")


def test_resolve_mixed_precision():
    h = _load_cell6_helpers()
    resolve = h["resolve_mixed_precision"]

    assert resolve(True, "auto", 8) == "bf16"
    assert resolve(True, "auto", 9) == "bf16"
    assert resolve(True, "auto", 7) == "fp16"
    assert resolve(True, "auto", None) == "no"
    assert resolve(False, "auto", 8) == "no"
    assert resolve(False, "bf16", 8) == "no"
    assert resolve(False, "fp16", 7) == "no"
    assert resolve(True, "bf16", 7) == "bf16"
    assert resolve(True, "fp16", 8) == "fp16"
    assert resolve(True, "no", 8) == "no"

    with pytest.raises(ValueError):
        resolve(True, "fp8", 8)


def test_build_train_cmd_act_fresh_and_no_eval(tmp_path: Path):
    h = _load_cell6_helpers()
    build_train_cmd = h["build_train_cmd"]

    cmd = build_train_cmd(
        policy_type="act",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_act",
        job_name="act_v1",
        batch_size=16,
        steps=40000,
        save_freq=10000,
        eval_split=0.1,
        eval_steps=2000,
        act_chunk_size=40,
        mixed_precision="bf16",
        num_workers=4,
    )
    assert cmd[0] == "lerobot-train"
    assert "--policy.type=act" in cmd
    assert "--policy.chunk_size=40" in cmd
    assert "--policy.n_action_steps=40" in cmd
    assert "--accelerator.mixed_precision=bf16" in cmd
    assert "--policy.use_amp=true" in cmd
    assert "--policy.push_to_hub=false" in cmd
    assert "--trackio.enable=false" in cmd
    assert "--dataset.eval_split=0.1" in cmd
    assert "--eval_steps=2000" in cmd
    assert "--dataset.image_transforms.enable=false" in cmd
    assert not any(arg.startswith("--policy.vision_backbone=") for arg in cmd)
    assert "--wandb" not in " ".join(cmd)

    cmd_noeval = build_train_cmd(
        policy_type="act",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_act_noeval",
        job_name="act_v1",
        batch_size=16,
        steps=40000,
        save_freq=10000,
        eval_split=0.0,
        eval_steps=2000,
        act_chunk_size=40,
        mixed_precision="no",
        num_workers=2,
    )
    assert not any(arg.startswith("--dataset.eval_split=") for arg in cmd_noeval)
    assert "--eval_steps=0" in cmd_noeval
    assert '--accelerator.mixed_precision="no"' in cmd_noeval
    assert "--policy.use_amp=false" in cmd_noeval

    with pytest.raises(ValueError):
        build_train_cmd(
            policy_type="act",
            dataset_repo_id="local/x",
            dataset_root="/content/datasets/x",
            output_dir=tmp_path / "bad_mp",
            job_name="bad",
            batch_size=8,
            steps=100,
            save_freq=50,
            mixed_precision="auto",
        )


def test_build_train_cmd_smolvla_fresh(tmp_path: Path):
    h = _load_cell6_helpers()
    build_train_cmd = h["build_train_cmd"]

    rm = '{"observation.images.cam_ext":"observation.images.camera1","observation.images.cam_wrist":"observation.images.camera2"}'
    cmd = build_train_cmd(
        policy_type="smolvla",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_smolvla",
        job_name="smolvla_v1",
        batch_size=8,
        steps=20000,
        save_freq=10000,
        eval_split=0.1,
        eval_steps=2000,
        mixed_precision="bf16",
        num_workers=4,
        smolvla_base_path="lerobot/smolvla_base",
        smolvla_rename_map=rm,
    )
    assert "--policy.path=lerobot/smolvla_base" in cmd
    assert "--policy.type=smolvla" not in cmd
    assert not any(arg.startswith("--policy.empty_cameras") for arg in cmd)
    assert f"--rename_map={rm}" in cmd
    assert "--dataset.image_transforms.enable=false" in cmd
    assert "--accelerator.mixed_precision=bf16" in cmd
    assert "--policy.use_amp=true" in cmd
    assert "--policy.push_to_hub=false" in cmd
    assert "--trackio.enable=false" in cmd


def test_build_train_cmd_diffusion_dit_xvla(tmp_path: Path):
    h = _load_cell6_helpers()
    build_train_cmd = h["build_train_cmd"]

    # Diffusion Policy valid command
    diff_cmd = build_train_cmd(
        policy_type="diffusion",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_diff",
        job_name="diff_v1",
        batch_size=16,
        steps=40000,
        save_freq=10000,
        mixed_precision="bf16",
        diffusion_horizon=64,
        diffusion_n_action_steps=32,
        diffusion_resize_shape=(240, 320),
        diffusion_crop_ratio=0.95,
        diffusion_num_inference_steps=16,
    )
    assert "--policy.type=diffusion" in diff_cmd
    assert "--policy.horizon=64" in diff_cmd
    assert "--policy.n_action_steps=32" in diff_cmd
    assert "--policy.resize_shape=[240,320]" in diff_cmd
    assert "--policy.crop_ratio=0.95" in diff_cmd
    assert "--policy.noise_scheduler_type=DDIM" in diff_cmd
    assert "--policy.num_inference_steps=16" in diff_cmd

    # Diffusion invalid params rejected
    for bad_kwargs in (
        {"diffusion_horizon": 60},  # not multiple of 8
        {"diffusion_horizon": 4},
        {"diffusion_horizon": True},
        {"diffusion_n_action_steps": 64},  # must be <= horizon - 1
        {"diffusion_n_action_steps": 0},
        {"diffusion_n_action_steps": True},
        {"diffusion_resize_shape": (32, 320)},
        {"diffusion_resize_shape": (240.9, 320)},
        {"diffusion_resize_shape": (True, 320)},
        {"diffusion_crop_ratio": 0.0},
        {"diffusion_crop_ratio": 1.1},
        {"diffusion_crop_ratio": True},
        {"diffusion_crop_ratio": float("nan")},
        {"diffusion_crop_ratio": float("inf")},
        {"diffusion_num_inference_steps": 0},
        {"diffusion_num_inference_steps": True},
    ):
        with pytest.raises(ValueError):
            build_train_cmd(
                policy_type="diffusion",
                dataset_repo_id="local/x",
                dataset_root="/content/datasets/x",
                output_dir=tmp_path / "bad_diff",
                job_name="bad",
                batch_size=8,
                steps=100,
                save_freq=50,
                **bad_kwargs,
            )

    # Multi-Task DiT flow_matching (accepts n_action_steps == horizon - 1)
    dit_fm_cmd = build_train_cmd(
        policy_type="multi_task_dit",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_dit_fm",
        job_name="dit_fm_v1",
        batch_size=8,
        steps=40000,
        save_freq=10000,
        mixed_precision="bf16",
        dit_objective="flow_matching",
        dit_horizon=32,
        dit_n_action_steps=31,
        dit_num_inference_steps=16,
        dit_image_resize_size=240,
    )
    assert "--policy.type=multi_task_dit" in dit_fm_cmd
    assert "--policy.objective=flow_matching" in dit_fm_cmd
    assert "--policy.horizon=32" in dit_fm_cmd
    assert "--policy.n_action_steps=31" in dit_fm_cmd
    assert "--policy.image_resize_shape=[240,240]" in dit_fm_cmd
    assert "--policy.image_crop_shape=[224,224]" in dit_fm_cmd
    assert "--policy.num_integration_steps=16" in dit_fm_cmd
    assert not any(arg.startswith("--policy.noise_scheduler_type=") for arg in dit_fm_cmd)
    assert not any(arg.startswith("--policy.num_inference_steps=") for arg in dit_fm_cmd)

    # Multi-Task DiT diffusion
    dit_diff_cmd = build_train_cmd(
        policy_type="multi_task_dit",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_dit_diff",
        job_name="dit_diff_v1",
        batch_size=8,
        steps=40000,
        save_freq=10000,
        mixed_precision="bf16",
        dit_objective="diffusion",
        dit_horizon=32,
        dit_n_action_steps=24,
        dit_num_inference_steps=12,
        dit_image_resize_size=256,
    )
    assert "--policy.objective=diffusion" in dit_diff_cmd
    assert "--policy.noise_scheduler_type=DDIM" in dit_diff_cmd
    assert "--policy.num_inference_steps=12" in dit_diff_cmd
    assert "--policy.image_resize_shape=[256,256]" in dit_diff_cmd
    assert not any(arg.startswith("--policy.num_integration_steps=") for arg in dit_diff_cmd)

    # Multi-Task DiT invalid params rejected
    for bad_kwargs in (
        {"dit_objective": "ddpm"},
        {"dit_horizon": 0},
        {"dit_horizon": 1},
        {"dit_horizon": True},
        {"dit_n_action_steps": 32},  # must be <= horizon - 1 (n_obs_steps=2)
        {"dit_n_action_steps": 33},
        {"dit_n_action_steps": 0},
        {"dit_n_action_steps": True},
        {"dit_num_inference_steps": 0},
        {"dit_num_inference_steps": True},
        {"dit_image_resize_size": 200},
        {"dit_image_resize_size": 240.5},
        {"dit_image_resize_size": True},
    ):
        with pytest.raises(ValueError):
            build_train_cmd(
                policy_type="multi_task_dit",
                dataset_repo_id="local/x",
                dataset_root="/content/datasets/x",
                output_dir=tmp_path / "bad_dit",
                job_name="bad",
                batch_size=8,
                steps=100,
                save_freq=50,
                **bad_kwargs,
            )

    # X-VLA bf16 -> bfloat16, fp16/no -> float32 (only action_mode="auto" for B601-RS 7-DoF)
    xvla_rm = '{"observation.images.cam_ext":"observation.images.image","observation.images.cam_wrist":"observation.images.image2"}'
    xvla_bf16 = build_train_cmd(
        policy_type="xvla",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_xvla_bf16",
        job_name="xvla_v1",
        batch_size=4,
        steps=20000,
        save_freq=10000,
        mixed_precision="bf16",
        xvla_base_path="lerobot/xvla-base",
        xvla_rename_map=xvla_rm,
        xvla_action_mode="auto",
        xvla_freeze_vision=True,
        xvla_freeze_language=False,
    )
    assert "--policy.path=lerobot/xvla-base" in xvla_bf16
    assert "--policy.type=xvla" not in xvla_bf16
    assert not any(arg.startswith("--policy.empty_cameras") for arg in xvla_bf16)
    assert f"--rename_map={xvla_rm}" in xvla_bf16
    assert "--policy.dtype=bfloat16" in xvla_bf16
    assert "--policy.action_mode=auto" in xvla_bf16
    assert "--policy.freeze_vision_encoder=true" in xvla_bf16
    assert "--policy.freeze_language_encoder=false" in xvla_bf16
    assert "--policy.train_policy_transformer=true" in xvla_bf16
    assert "--policy.train_soft_prompts=true" in xvla_bf16

    for mp in ("fp16", "no"):
        xvla_f32 = build_train_cmd(
            policy_type="xvla",
            dataset_repo_id="local/x",
            dataset_root="/content/datasets/x",
            output_dir=tmp_path / f"out_xvla_{mp}",
            job_name="xvla_v1",
            batch_size=4,
            steps=100,
            save_freq=50,
            mixed_precision=mp,
            xvla_base_path="lerobot/xvla-base",
            xvla_rename_map=xvla_rm,
        )
        assert "--policy.dtype=float32" in xvla_f32

    for bad_kwargs in (
        {"xvla_base_path": "   "},
        {"xvla_action_mode": "joint"},
        {"xvla_action_mode": "ee6d"},
        {"xvla_action_mode": "delta"},
        {"xvla_rename_map": ""},
        {"xvla_rename_map": "{}"},
        {"xvla_rename_map": '{"a": 123}'},
        {"xvla_rename_map": '{" ": "observation.images.image"}'},
        {"xvla_rename_map": '{"observation.images.cam_ext": "  "}'},
        {"xvla_rename_map": '["a"]'},
    ):
        with pytest.raises(ValueError):
            build_train_cmd(
                policy_type="xvla",
                dataset_repo_id="local/x",
                dataset_root="/content/datasets/x",
                output_dir=tmp_path / "bad_xvla",
                job_name="bad",
                batch_size=4,
                steps=100,
                save_freq=50,
                **({"xvla_rename_map": xvla_rm} | bad_kwargs),
            )

    # SmolVLA rename_map also rejects whitespace-only keys/values
    for bad_rm in ('{" ": "observation.images.camera1"}', '{"observation.images.cam_ext": "   "}'):
        with pytest.raises(ValueError):
            build_train_cmd(
                policy_type="smolvla",
                dataset_repo_id="local/x",
                dataset_root="/content/datasets/x",
                output_dir=tmp_path / "bad_smol_rm",
                job_name="bad",
                batch_size=8,
                steps=100,
                save_freq=50,
                smolvla_rename_map=bad_rm,
            )


def test_build_train_cmd_image_augment_and_high_res_backbone(tmp_path: Path):
    h = _load_cell6_helpers()
    build_train_cmd = h["build_train_cmd"]

    # ACT fresh with image augmentation + high-res ResNet50 dilated backbone.
    act_hr_cmd = build_train_cmd(
        policy_type="act",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_act_hr",
        job_name="act_hr_v1",
        batch_size=16,
        steps=40000,
        save_freq=10000,
        enable_image_augment=True,
        act_high_res_backbone=True,
    )
    assert "--dataset.image_transforms.enable=true" in act_hr_cmd
    assert "--policy.vision_backbone=resnet50" in act_hr_cmd
    assert "--policy.pretrained_backbone_weights=ResNet50_Weights.IMAGENET1K_V2" in act_hr_cmd
    assert "--policy.replace_final_stride_with_dilation=1" in act_hr_cmd
    assert not any("resnet18" in arg for arg in act_hr_cmd)

    # SmolVLA fresh ignores act_high_res_backbone but respects enable_image_augment.
    rm = '{"observation.images.cam_ext":"observation.images.camera1","observation.images.cam_wrist":"observation.images.camera2"}'
    smol_aug_cmd = build_train_cmd(
        policy_type="smolvla",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_smol_aug",
        job_name="smol_aug_v1",
        batch_size=8,
        steps=20000,
        save_freq=10000,
        smolvla_base_path="lerobot/smolvla_base",
        smolvla_rename_map=rm,
        enable_image_augment=True,
        act_high_res_backbone=True,
    )
    assert "--dataset.image_transforms.enable=true" in smol_aug_cmd
    assert not any(arg.startswith("--policy.vision_backbone=") for arg in smol_aug_cmd)
    assert not any(arg.startswith("--policy.pretrained_backbone_weights=") for arg in smol_aug_cmd)
    assert not any(arg.startswith("--policy.replace_final_stride_with_dilation=") for arg in smol_aug_cmd)

    # SmolVLA fresh with augmentation disabled emits explicit false.
    smol_no_aug_cmd = build_train_cmd(
        policy_type="smolvla",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_smol_no_aug",
        job_name="smol_no_aug_v1",
        batch_size=8,
        steps=20000,
        save_freq=10000,
        smolvla_base_path="lerobot/smolvla_base",
        smolvla_rename_map=rm,
        enable_image_augment=False,
    )
    assert "--dataset.image_transforms.enable=false" in smol_no_aug_cmd

    # Resume inherits image_transforms and backbone from checkpoint train_config.json.
    cfg_path = tmp_path / "checkpoints" / "010000" / "pretrained_model" / "train_config.json"
    resume_cmd = build_train_cmd(
        policy_type="act",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_resume_hr",
        job_name="act_hr_v1",
        batch_size=16,
        steps=50000,
        save_freq=10000,
        resume=True,
        resume_config_path=cfg_path,
        enable_image_augment=True,
        act_high_res_backbone=True,
    )
    assert not any(arg.startswith("--dataset.image_transforms.enable=") for arg in resume_cmd)
    assert not any(arg.startswith("--policy.vision_backbone=") for arg in resume_cmd)
    assert not any(arg.startswith("--policy.pretrained_backbone_weights=") for arg in resume_cmd)
    assert not any(arg.startswith("--policy.replace_final_stride_with_dilation=") for arg in resume_cmd)


def test_build_train_cmd_resume_and_drive_guard(tmp_path: Path):
    h = _load_cell6_helpers()
    build_train_cmd = h["build_train_cmd"]

    cfg_path = tmp_path / "checkpoints" / "010000" / "pretrained_model" / "train_config.json"
    cmd = build_train_cmd(
        policy_type="act",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root="/content/datasets/lerobot_pick_corner_bracket",
        output_dir=tmp_path / "out_resume",
        job_name="act_v1",
        batch_size=16,
        steps=40000,
        save_freq=10000,
        resume=True,
        resume_config_path=cfg_path,
    )
    assert "--resume=true" in cmd
    assert f"--config_path={cfg_path}" in cmd
    assert f"--output_dir={tmp_path / 'out_resume'}" in cmd
    assert "--dataset.root=/content/datasets/lerobot_pick_corner_bracket" in cmd
    assert "--steps=40000" in cmd
    assert "--policy.push_to_hub=false" in cmd
    assert "--trackio.enable=false" in cmd
    assert not any(arg.startswith("--policy.type=") for arg in cmd)

    with pytest.raises(ValueError):
        build_train_cmd(
            policy_type="act",
            dataset_repo_id="local/x",
            dataset_root="/content/datasets/x",
            output_dir="/content/drive/MyDrive/b601_vla/bad_output",
            job_name="bad",
            batch_size=8,
            steps=100,
            save_freq=50,
        )


def test_find_latest_numeric_checkpoint(tmp_path: Path):
    h = _load_cell6_helpers()
    find_latest = h["find_latest_numeric_checkpoint"]

    ckpt_root = tmp_path / "checkpoints"
    assert find_latest(ckpt_root) is None

    ckpt_root.mkdir()
    (ckpt_root / "010000").mkdir()
    (ckpt_root / "020000").mkdir()
    (ckpt_root / "100000").mkdir()
    (ckpt_root / "notes").mkdir()
    (ckpt_root / "last").symlink_to("010000")

    latest = find_latest(ckpt_root)
    assert latest is not None and latest.name == "100000"


def test_find_latest_complete_checkpoint(tmp_path: Path):
    h = _load_cell6_helpers()
    find_latest_complete = h["find_latest_complete_checkpoint"]

    ckpt_root = tmp_path / "checkpoints"
    assert find_latest_complete(ckpt_root) is None

    _make_checkpoint(ckpt_root / "010000")
    _make_checkpoint(ckpt_root / "020000")
    _make_checkpoint(ckpt_root / "030000", omit=("training_state/optimizer_param_groups.json",))
    (ckpt_root / "last").symlink_to("020000")

    latest = find_latest_complete(ckpt_root)
    assert latest is not None and latest.name == "020000"


def test_prepare_run_dirs(tmp_path: Path):
    h = _load_cell6_helpers()
    prepare_run_dirs = h["prepare_run_dirs"]

    local_out = tmp_path / "local_out"
    drive_run = tmp_path / "drive_run"
    stale_ckpt = _make_checkpoint(drive_run / "checkpoints" / "010000")
    (local_out / "old.txt").parent.mkdir(parents=True)
    (local_out / "old.txt").write_text("old", encoding="utf-8")

    # Refuse overwrite when overwrite_drive_run=False.
    with pytest.raises(FileExistsError):
        prepare_run_dirs(local_out, drive_run, resume=False, overwrite_drive_run=False)
    assert stale_ckpt.exists()

    # Clear both Drive and local stale dirs when overwrite_drive_run=True.
    prepare_run_dirs(local_out, drive_run, resume=False, overwrite_drive_run=True)
    assert drive_run.is_dir()
    assert not any(drive_run.iterdir())
    assert not local_out.exists()

    # Refuse simultaneous resume + overwrite.
    with pytest.raises(ValueError):
        prepare_run_dirs(local_out, drive_run, resume=True, overwrite_drive_run=True)


def test_prepare_local_log(tmp_path: Path):
    h = _load_cell6_helpers()
    prepare_local_log = h["prepare_local_log"]

    local_log = tmp_path / "logs" / "run_train.log"
    drive_log = tmp_path / "drive" / "train.log"

    # 1. Fresh run unlinks stale local log.
    local_log.parent.mkdir(parents=True, exist_ok=True)
    local_log.write_text("stale from previous run\n", encoding="utf-8")
    prepare_local_log(local_log, drive_log, resume=False)
    assert not local_log.exists()

    # 2. Resume with no drive_log unlinks stale local_log.
    local_log.write_text("stale without drive log\n", encoding="utf-8")
    prepare_local_log(local_log, drive_log, resume=True)
    assert not local_log.exists()

    # 3. Resume on fresh runtime seeds local_log from drive_log.
    drive_log.parent.mkdir(parents=True, exist_ok=True)
    drive_log.write_text("session 1 line 1\nsession 1 line 2\n", encoding="utf-8")
    prepare_local_log(local_log, drive_log, resume=True)
    assert local_log.is_file()
    assert local_log.read_text(encoding="utf-8") == "session 1 line 1\nsession 1 line 2\n"

    # 4. Resume on same runtime preserves matching prefix + unsynced trailing lines.
    prefix_bytes = b"A" * 70000 + b"\n"
    trailing_bytes = b"unsynced tail line\n"
    drive_log.write_bytes(prefix_bytes)
    local_log.write_bytes(prefix_bytes + trailing_bytes)
    prepare_local_log(local_log, drive_log, resume=True)
    assert local_log.read_bytes() == prefix_bytes + trailing_bytes

    # 5. Resume with divergent stale local_log overwrites local_log from drive_log.
    drive_log.write_text("drive authoritative log\n", encoding="utf-8")
    local_log.write_text("divergent stale log\n", encoding="utf-8")
    prepare_local_log(local_log, drive_log, resume=True)
    assert local_log.read_text(encoding="utf-8") == "drive authoritative log\n"


def test_run_training_log_lifecycle_fresh_and_resume(tmp_path: Path, monkeypatch):
    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def get_device_capability(_idx: int) -> tuple[int, int]:
            return (8, 9)

    class _FakeTorch:
        cuda = _FakeCuda()

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())

    def _make_fake_popen(output_text: str, on_start):
        class _FakePopen:
            def __init__(self, cmd, stdout, stderr, text, bufsize, start_new_session, env):
                on_start(cmd)
                self.stdout = io.StringIO(output_text)
                self.pid = 12345
                self._rc = 0

            def poll(self):
                return self._rc

            def wait(self, timeout=None):
                return self._rc

        return _FakePopen

    def _base_ns(local_out: Path, local_log_dir: Path, drive_run: Path, *, resume: bool) -> dict:
        h = _load_cell6_helpers()
        h.update(
            {
                "LOCAL_OUTPUT_DIR": local_out,
                "LOCAL_LOG_DIR": local_log_dir,
                "DRIVE_RUN_DIR": drive_run,
                "LOCAL_DATASET_DIR": tmp_path / "dataset",
                "RUN_NAME": "act_test_run",
                "POLICY_TYPE": "act",
                "DATASET_REPO_ID": "local/test",
                "BATCH_SIZE": 8,
                "STEPS": 100,
                "SAVE_FREQ": 50,
                "EVAL_SPLIT": 0.0,
                "EVAL_STEPS": 0,
                "ACT_CHUNK_SIZE": 40,
                "USE_AMP": True,
                "MIXED_PRECISION": "auto",
                "NUM_WORKERS": 0,
                "RESUME": resume,
                "OVERWRITE_DRIVE_RUN": False,
                "SYNC_INTERVAL_SEC": 60,
                "SMOLVLA_BASE_PATH": "lerobot/smolvla_base",
                "SMOLVLA_RENAME_MAP": "",
                "ENABLE_IMAGE_AUGMENT": False,
                "ACT_HIGH_RES_BACKBONE": False,
            }
        )
        return h

    # --- Fresh run ---
    fresh_local_out = tmp_path / "fresh" / "outputs" / "act_test_run"
    fresh_local_log_dir = tmp_path / "fresh" / "logs"
    fresh_drive_run = tmp_path / "fresh" / "drive_run"
    fresh_local_log = fresh_local_log_dir / "act_test_run_train.log"
    fresh_drive_log = fresh_drive_run / "train.log"

    fresh_local_log_dir.mkdir(parents=True, exist_ok=True)
    fresh_local_log.write_text("stale old line\n", encoding="utf-8")

    fresh_h = _base_ns(fresh_local_out, fresh_local_log_dir, fresh_drive_run, resume=False)
    fresh_checked = {"called": False}

    def _on_fresh_start(_cmd):
        fresh_checked["called"] = True
        assert not fresh_local_out.exists()
        assert not fresh_local_log.exists()

    monkeypatch.setattr(
        fresh_h["subprocess"],
        "Popen",
        _make_fake_popen("fresh session line 1\n", _on_fresh_start),
    )
    fresh_h["_run_training"]()
    assert fresh_checked["called"] is True
    assert fresh_drive_log.read_text(encoding="utf-8") == "fresh session line 1\n"

    # --- Resume run (fresh runtime: drive_log exists, local_log does not) ---
    resume_local_out = tmp_path / "resume" / "outputs" / "act_test_run"
    resume_local_log_dir = tmp_path / "resume" / "logs"
    resume_drive_run = tmp_path / "resume" / "drive_run"
    resume_local_log = resume_local_log_dir / "act_test_run_train.log"
    resume_drive_log = resume_drive_run / "train.log"

    _make_checkpoint(resume_drive_run / "checkpoints" / "010000")
    resume_drive_log.write_text("session 1 step 10000\n", encoding="utf-8")
    assert not resume_local_log.exists()

    resume_h = _base_ns(resume_local_out, resume_local_log_dir, resume_drive_run, resume=True)
    resume_checked = {"called": False}

    def _on_resume_start(_cmd):
        resume_checked["called"] = True
        assert resume_local_log.is_file()
        assert resume_local_log.read_text(encoding="utf-8") == "session 1 step 10000\n"

    monkeypatch.setattr(
        resume_h["subprocess"],
        "Popen",
        _make_fake_popen("session 2 step 20000\n", _on_resume_start),
    )
    resume_h["_run_training"]()
    assert resume_checked["called"] is True
    merged = resume_drive_log.read_text(encoding="utf-8")
    assert "session 1 step 10000\n" in merged
    assert "--- RESUME từ checkpoint 010000 ---" in merged
    assert "session 2 step 20000\n" in merged
    assert merged.index("session 1 step 10000\n") < merged.index("session 2 step 20000\n")


def test_safe_extract_tar(tmp_path: Path):
    h = _load_cell_helpers("cell-3-mount-unpack", {"_B601_RUN_MOUNT_UNPACK": False})
    safe_extract_tar = h["safe_extract_tar"]

    def _add_file(tf: tarfile.TarFile, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    # Valid dataset tar writes .extract_complete.
    good_tar = tmp_path / "good.tar"
    with tarfile.open(good_tar, "w") as tf:
        _add_file(tf, "ds/meta/info.json", b"{}")
        _add_file(tf, "ds/data/chunk-000/file-000.parquet", b"pq")
        _add_file(tf, "ds/videos/cam/file-000.mp4", b"mp4")
    dest = tmp_path / "extract_ok"
    safe_extract_tar(good_tar, dest, dataset_dir=dest / "ds", min_headroom_bytes=0)
    assert (dest / "ds" / ".extract_complete").is_file()

    # Reject traversal entry.
    bad_trav = tmp_path / "bad_trav.tar"
    with tarfile.open(bad_trav, "w") as tf:
        _add_file(tf, "../escape.txt", b"boom")
    with pytest.raises(ValueError):
        safe_extract_tar(bad_trav, tmp_path / "extract_trav", min_headroom_bytes=0)

    # Reject symlink entry.
    bad_sym = tmp_path / "bad_sym.tar"
    with tarfile.open(bad_sym, "w") as tf:
        sym = tarfile.TarInfo(name="ds/link")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tf.addfile(sym)
    with pytest.raises(ValueError):
        safe_extract_tar(bad_sym, tmp_path / "extract_sym", min_headroom_bytes=0)


def test_is_checkpoint_complete(tmp_path: Path):
    h = _load_cell6_helpers()
    is_complete = h["is_checkpoint_complete"]

    st_bytes = _valid_safetensors_bytes('{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}') + b"\x00\x00\x00\x00"

    assert is_complete(_make_checkpoint(tmp_path / "act_ok")) is True
    # training_step.json is written FIRST in LeRobot 0.7.1 — must not count as complete alone.
    assert is_complete(_make_checkpoint(tmp_path / "act_no_opt_groups", omit=("training_state/optimizer_param_groups.json",))) is False
    assert is_complete(_make_checkpoint(tmp_path / "act_no_post", omit=("pretrained_model/policy_postprocessor.json",))) is False
    assert is_complete(_make_checkpoint(tmp_path / "act_empty_weights", empty=("pretrained_model/model.safetensors",))) is False

    # Corrupt/truncated JSON files and wrong container types must be rejected.
    assert is_complete(_make_checkpoint(tmp_path / "bad_opt_json", overrides={"training_state/optimizer_param_groups.json": "[{bad"})) is False
    assert is_complete(_make_checkpoint(tmp_path / "wrong_opt_type", overrides={"training_state/optimizer_param_groups.json": "{}"})) is False
    assert is_complete(_make_checkpoint(tmp_path / "bad_step_json", overrides={"training_state/training_step.json": '{"step":'})) is False
    assert is_complete(_make_checkpoint(tmp_path / "bad_sched_json", scheduler={"type": "cosine"}, overrides={"training_state/scheduler_state.json": "{bad"})) is False
    assert is_complete(_make_checkpoint(tmp_path / "bad_scaler_json", mixed_precision="fp16", overrides={"training_state/scaler_state.json": "{bad"})) is False

    # Corrupt/truncated safetensors headers must be rejected.
    assert is_complete(_make_checkpoint(tmp_path / "short_st", overrides={"pretrained_model/model.safetensors": b"tiny"})) is False
    assert is_complete(_make_checkpoint(tmp_path / "zero_hdr_st", overrides={"pretrained_model/model.safetensors": struct.pack("<Q", 0) + b"abcd"})) is False
    assert is_complete(_make_checkpoint(tmp_path / "over_hdr_st", overrides={"pretrained_model/model.safetensors": struct.pack("<Q", 999) + b"{}"})) is False

    # SmolVLA uses a cosine scheduler -> scheduler_state.json required.
    assert is_complete(_make_checkpoint(tmp_path / "smol_no_sched", scheduler={"type": "cosine"}, omit=("training_state/scheduler_state.json",))) is False
    assert is_complete(_make_checkpoint(tmp_path / "smol_ok", scheduler={"type": "cosine"})) is True

    # fp16 uses a loss scaler -> scaler_state.json required.
    assert is_complete(_make_checkpoint(tmp_path / "fp16_no_scaler", mixed_precision="fp16", omit=("training_state/scaler_state.json",))) is False
    assert is_complete(_make_checkpoint(tmp_path / "fp16_ok", mixed_precision="fp16")) is True

    # Processor state_file referencing policy_preprocessor_step_*.safetensors must exist and be valid.
    proc_cfg = {"steps": [{"registry_name": "norm", "state_file": "policy_preprocessor_step_0.safetensors"}]}
    assert is_complete(_make_checkpoint(tmp_path / "proc_missing", preprocessor=proc_cfg)) is False
    assert is_complete(_make_checkpoint(tmp_path / "proc_empty", preprocessor=proc_cfg, extra_files={"pretrained_model/policy_preprocessor_step_0.safetensors": b""})) is False
    assert is_complete(_make_checkpoint(tmp_path / "proc_ok", preprocessor=proc_cfg, extra_files={"pretrained_model/policy_preprocessor_step_0.safetensors": st_bytes})) is True

    # Reject path traversal in processor state_file / artifacts.
    trav_cfg = {"steps": [{"registry_name": "norm", "state_file": "../escape.safetensors"}]}
    assert is_complete(_make_checkpoint(tmp_path / "proc_trav", preprocessor=trav_cfg)) is False

    # Directory-based processor artifacts (e.g. tokenizer/ from TokenizerProcessorStep).
    tok_cfg = {"steps": [{"registry_name": "tokenizer", "artifacts": {"tokenizer_name": "tokenizer"}}]}
    assert is_complete(
        _make_checkpoint(
            tmp_path / "tok_ok",
            preprocessor=tok_cfg,
            extra_files={"pretrained_model/tokenizer/tokenizer.json": '{"version": "1.0"}'},
        )
    ) is True

    # Empty directory artifact (no files).
    tok_empty_dir = _make_checkpoint(tmp_path / "tok_empty_dir", preprocessor=tok_cfg)
    (tok_empty_dir / "pretrained_model" / "tokenizer").mkdir()
    assert is_complete(tok_empty_dir) is False

    # Directory artifact containing only a 0-byte file.
    assert is_complete(
        _make_checkpoint(
            tmp_path / "tok_zero_file",
            preprocessor=tok_cfg,
            empty=("pretrained_model/tokenizer/tokenizer.json",),
            extra_files={"pretrained_model/tokenizer/tokenizer.json": b""},
        )
    ) is False

    # Directory artifact containing a symlink inside pretrained_model/tokenizer/link.
    tok_inner_link = _make_checkpoint(
        tmp_path / "tok_inner_link",
        preprocessor=tok_cfg,
        extra_files={"pretrained_model/tokenizer/tokenizer.json": '{"version": "1.0"}'},
    )
    (tok_inner_link / "pretrained_model" / "tokenizer" / "link").symlink_to(
        tok_inner_link / "pretrained_model" / "tokenizer" / "tokenizer.json"
    )
    assert is_complete(tok_inner_link) is False

    # Symlinked directory artifact pretrained_model/tokenizer.
    real_tok_dir = tmp_path / "real_tokenizer"
    real_tok_dir.mkdir()
    (real_tok_dir / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    tok_sym_dir = _make_checkpoint(tmp_path / "tok_sym_dir", preprocessor=tok_cfg)
    (tok_sym_dir / "pretrained_model" / "tokenizer").symlink_to(real_tok_dir)
    assert is_complete(tok_sym_dir) is False

    # Missing directory artifact.
    assert is_complete(_make_checkpoint(tmp_path / "tok_missing", preprocessor=tok_cfg)) is False

    # Path-traversal artifact.
    tok_trav_cfg = {"steps": [{"registry_name": "tokenizer", "artifacts": {"tokenizer_name": "../escape"}}]}
    assert is_complete(_make_checkpoint(tmp_path / "tok_trav", preprocessor=tok_trav_cfg)) is False

    # Regular file artifact (non-empty -> True, empty -> False).
    file_art_cfg = {"steps": [{"registry_name": "vocab", "artifacts": {"vocab": "vocab.json"}}]}
    assert is_complete(
        _make_checkpoint(
            tmp_path / "file_art_ok",
            preprocessor=file_art_cfg,
            extra_files={"pretrained_model/vocab.json": "{}"},
        )
    ) is True
    assert is_complete(
        _make_checkpoint(
            tmp_path / "file_art_empty",
            preprocessor=file_art_cfg,
            empty=("pretrained_model/vocab.json",),
            extra_files={"pretrained_model/vocab.json": ""},
        )
    ) is False

    # Directory passed as state_file (not artifacts) must be rejected.
    dir_state_cfg = {"steps": [{"registry_name": "norm", "state_file": "tokenizer"}]}
    dir_state_ckpt = _make_checkpoint(
        tmp_path / "dir_state_file",
        preprocessor=dir_state_cfg,
        extra_files={"pretrained_model/tokenizer/tokenizer.json": '{"version": "1.0"}'},
    )
    assert is_complete(dir_state_ckpt) is False

    # Nested subdirectory with binary non-UTF-8 file and no top-level files -> True.
    assert is_complete(
        _make_checkpoint(
            tmp_path / "tok_nested_bin",
            preprocessor=tok_cfg,
            extra_files={"pretrained_model/tokenizer/sub/tokenizer.model": b"\x80\x81\x82"},
        )
    ) is True

    # Nested symlink inside subdirectory alongside valid top-level file -> False (full traversal).
    tok_nested_sym = _make_checkpoint(
        tmp_path / "tok_nested_sym",
        preprocessor=tok_cfg,
        extra_files={
            "pretrained_model/tokenizer/tokenizer.json": '{"version": "1.0"}',
            "pretrained_model/tokenizer/sub/tokenizer.model": b"\x80\x81\x82",
        },
    )
    (tok_nested_sym / "pretrained_model" / "tokenizer" / "sub" / "link").symlink_to(
        tok_nested_sym / "pretrained_model" / "tokenizer" / "tokenizer.json"
    )
    assert is_complete(tok_nested_sym) is False

    # Symlinked intermediate parent dir pointing inside pretrained_model -> False.
    sym_parent_art_cfg = {"steps": [{"registry_name": "tokenizer", "artifacts": {"tok": "sub/tokenizer"}}]}
    sym_parent_art = _make_checkpoint(
        tmp_path / "sym_parent_art",
        preprocessor=sym_parent_art_cfg,
        extra_files={"pretrained_model/real_sub/tokenizer/tokenizer.json": '{"version": "1.0"}'},
    )
    (sym_parent_art / "pretrained_model" / "sub").symlink_to(
        sym_parent_art / "pretrained_model" / "real_sub"
    )
    assert is_complete(sym_parent_art) is False

    sym_parent_state_cfg = {"steps": [{"registry_name": "norm", "state_file": "sub/step_0.safetensors"}]}
    sym_parent_state = _make_checkpoint(
        tmp_path / "sym_parent_state",
        preprocessor=sym_parent_state_cfg,
        extra_files={"pretrained_model/real_sub/step_0.safetensors": st_bytes},
    )
    (sym_parent_state / "pretrained_model" / "sub").symlink_to(
        sym_parent_state / "pretrained_model" / "real_sub"
    )
    assert is_complete(sym_parent_state) is False

    # NUL byte in state_file / artifacts -> False (no uncaught ValueError).
    nul_state_cfg = {"steps": [{"registry_name": "norm", "state_file": "tokenizer\x00bad"}]}
    assert is_complete(_make_checkpoint(tmp_path / "nul_state", preprocessor=nul_state_cfg)) is False
    nul_art_cfg = {"steps": [{"registry_name": "tok", "artifacts": {"tok": "tokenizer\x00bad"}}]}
    assert is_complete(_make_checkpoint(tmp_path / "nul_art", preprocessor=nul_art_cfg)) is False

    # Directory named foo.safetensors/ in artifacts -> False.
    for art_ref in ("foo.safetensors", "foo.safetensors/"):
        slug = "slash" if art_ref.endswith("/") else "noslash"
        st_dir_art_cfg = {"steps": [{"registry_name": "bad", "artifacts": {"w": art_ref}}]}
        assert is_complete(
            _make_checkpoint(
                tmp_path / f"st_dir_art_{slug}",
                preprocessor=st_dir_art_cfg,
                extra_files={"pretrained_model/foo.safetensors/data.bin": b"abc"},
            )
        ) is False

    # FIFO inside tokenizer/ alongside valid file -> False.
    if hasattr(os, "mkfifo"):
        tok_fifo = _make_checkpoint(
            tmp_path / "tok_fifo",
            preprocessor=tok_cfg,
            extra_files={"pretrained_model/tokenizer/tokenizer.json": '{"version": "1.0"}'},
        )
        os.mkfifo(tok_fifo / "pretrained_model" / "tokenizer" / "pipe")
        assert is_complete(tok_fifo) is False

    # Broken symlink inside tokenizer/ -> False.
    tok_broken_sym = _make_checkpoint(
        tmp_path / "tok_broken_sym",
        preprocessor=tok_cfg,
        extra_files={"pretrained_model/tokenizer/tokenizer.json": '{"version": "1.0"}'},
    )
    (tok_broken_sym / "pretrained_model" / "tokenizer" / "dangling").symlink_to(
        tok_broken_sym / "pretrained_model" / "tokenizer" / "does_not_exist"
    )
    assert is_complete(tok_broken_sym) is False

    # Symlinked state_file -> False.
    sym_state = _make_checkpoint(
        tmp_path / "sym_state_file",
        preprocessor=proc_cfg,
        extra_files={"pretrained_model/real_step_0.safetensors": st_bytes},
    )
    (sym_state / "pretrained_model" / "policy_preprocessor_step_0.safetensors").symlink_to(
        sym_state / "pretrained_model" / "real_step_0.safetensors"
    )
    assert is_complete(sym_state) is False

    # Valid vs corrupt .safetensors artifact file in artifacts.
    st_art_cfg = {"steps": [{"registry_name": "stats", "artifacts": {"s": "extra.safetensors"}}]}
    assert is_complete(
        _make_checkpoint(
            tmp_path / "st_art_ok",
            preprocessor=st_art_cfg,
            extra_files={"pretrained_model/extra.safetensors": st_bytes},
        )
    ) is True
    assert is_complete(
        _make_checkpoint(
            tmp_path / "st_art_corrupt",
            preprocessor=st_art_cfg,
            extra_files={"pretrained_model/extra.safetensors": b"not-safetensors"},
        )
    ) is False

    # Postprocessor directory artifact (policy_postprocessor.json).
    assert is_complete(
        _make_checkpoint(
            tmp_path / "post_tok_ok",
            postprocessor=tok_cfg,
            extra_files={"pretrained_model/tokenizer/tokenizer.json": '{"version": "1.0"}'},
        )
    ) is True
    assert is_complete(_make_checkpoint(tmp_path / "post_tok_missing", postprocessor=tok_cfg)) is False

    # EMA enable flag: False does not require ema_state.safetensors; True (with/without file), {}, and non-bool do.
    assert is_complete(
        _make_checkpoint(tmp_path / "ema_disabled", ema={"enable": False}, omit=("training_state/ema_state.safetensors",))
    ) is True
    assert is_complete(
        _make_checkpoint(tmp_path / "ema_enabled_ok", ema={"enable": True})
    ) is True
    assert is_complete(
        _make_checkpoint(tmp_path / "ema_enabled_missing", ema={"enable": True}, omit=("training_state/ema_state.safetensors",))
    ) is False
    assert is_complete(
        _make_checkpoint(tmp_path / "ema_empty_dict_missing", ema={}, omit=("training_state/ema_state.safetensors",))
    ) is False
    assert is_complete(
        _make_checkpoint(tmp_path / "ema_nonbool_missing", ema={"enable": 0}, omit=("training_state/ema_state.safetensors",))
    ) is False

    # Symlink must be rejected.
    link = tmp_path / "last"
    link.symlink_to(tmp_path / "act_ok")
    assert is_complete(link) is False


def test_sync_completed_checkpoints_and_log(tmp_path: Path):
    h = _load_cell6_helpers()
    sync_ckpts = h["sync_completed_checkpoints"]
    sync_log = h["sync_log_file"]

    local_root = tmp_path / "local_ckpts"
    drive_root = tmp_path / "drive_ckpts"
    local_root.mkdir()

    _make_checkpoint(local_root / "010000")
    _make_checkpoint(local_root / "020000", omit=("training_state/optimizer_param_groups.json",))
    (local_root / "not_a_step").mkdir()
    (local_root / "last").symlink_to("010000")

    # Seed an incomplete checkpoint on Drive to ensure it gets replaced cleanly.
    _make_checkpoint(drive_root / "010000", omit=("training_state/optimizer_param_groups.json",))

    synced = sync_ckpts(local_root, drive_root)
    assert synced == ["010000"]
    assert not (drive_root / "last").exists()
    assert not (drive_root / "020000").exists()
    assert not (drive_root / "not_a_step").exists()
    assert h["is_checkpoint_complete"](drive_root / "010000")
    assert not any(p.name.startswith(".") for p in drive_root.iterdir())

    # Idempotent on second sync.
    assert sync_ckpts(local_root, drive_root) == []

    # Complete 020000 now and confirm it syncs.
    (local_root / "020000" / "training_state" / "optimizer_param_groups.json").write_text("[]", encoding="utf-8")
    assert sync_ckpts(local_root, drive_root) == ["020000"]
    assert h["find_latest_numeric_checkpoint"](drive_root).name == "020000"

    # Checkpoint with a tokenizer/ artifact directory containing a nested binary file syncs intact,
    # while a checkpoint with a symlink inside tokenizer/ is NOT synced.
    tok_cfg = {"steps": [{"registry_name": "tokenizer", "artifacts": {"tokenizer_name": "tokenizer"}}]}
    _make_checkpoint(
        local_root / "030000",
        preprocessor=tok_cfg,
        extra_files={
            "pretrained_model/tokenizer/tokenizer.json": '{"version": "1.0"}',
            "pretrained_model/tokenizer/sub/tokenizer.model": b"\x80\x81\x82",
        },
    )
    bad_tok_ckpt = _make_checkpoint(
        local_root / "040000",
        preprocessor=tok_cfg,
        extra_files={"pretrained_model/tokenizer/tokenizer.json": '{"version": "1.0"}'},
    )
    (bad_tok_ckpt / "pretrained_model" / "tokenizer" / "link").symlink_to(
        bad_tok_ckpt / "pretrained_model" / "tokenizer" / "tokenizer.json"
    )
    assert sync_ckpts(local_root, drive_root) == ["030000"]
    synced_tok_ckpt = drive_root / "030000"
    assert h["is_checkpoint_complete"](synced_tok_ckpt) is True
    assert (synced_tok_ckpt / "pretrained_model" / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8") == '{"version": "1.0"}'
    assert (synced_tok_ckpt / "pretrained_model" / "tokenizer" / "sub" / "tokenizer.model").read_bytes() == b"\x80\x81\x82"
    assert not (drive_root / "040000").exists()

    # Log sync test.
    local_log = tmp_path / "train.log"
    drive_log = tmp_path / "drive" / "train.log"
    local_log.write_text("step 100 loss=0.5\n", encoding="utf-8")
    assert sync_log(local_log, drive_log) is True
    assert drive_log.read_text(encoding="utf-8") == "step 100 loss=0.5\n"
    assert not any(p.name.startswith(".") for p in drive_log.parent.iterdir())


def test_cell2_config_warnings(capsys):
    import re

    nb = _load_notebook()
    cell = next(c for c in nb["cells"] if c.get("id") == "cell-2-config")
    base_src = _cell_source(cell)

    def _run_cell2(**overrides) -> str:
        src = base_src
        for key, val in overrides.items():
            src, count = re.subn(
                rf"^{key}\s*=\s*[^#\n]+",
                f"{key} = {val!r}  ",
                src,
                count=1,
                flags=re.MULTILINE,
            )
            assert count == 1, f"Did not find parameter {key} in Cell 2"
        ns: dict = {}
        exec(src, ns)
        return capsys.readouterr().out

    # SmolVLA + ACT_HIGH_RES_BACKBONE=True -> prints note, does not raise.
    smol_out = _run_cell2(POLICY_TYPE="smolvla", ACT_HIGH_RES_BACKBONE=True)
    assert "chỉ áp dụng cho ACT" in smol_out
    assert "SmolVLA" in smol_out
    assert "Cấu hình hợp lệ!" in smol_out

    # ACT + ACT_HIGH_RES_BACKBONE=True + BATCH_SIZE=16 -> prints VRAM/OOM warning, does not raise.
    act_out = _run_cell2(POLICY_TYPE="act", ACT_HIGH_RES_BACKBONE=True, BATCH_SIZE=16)
    assert "OOM" in act_out
    assert "VRAM" in act_out
    assert "2.402" in act_out or "2,402" in act_out
    assert "need_weights=True" in act_out
    assert "BATCH_SIZE=2" in act_out
    assert "ResNet50_Weights.IMAGENET1K_V2" in act_out
    assert "Cấu hình hợp lệ!" in act_out

    # ENABLE_WANDB=True with valid project/entity passes and prints summary.
    wandb_out = _run_cell2(ENABLE_WANDB=True, WANDB_PROJECT="b601-vla_test", WANDB_ENTITY="my-team")
    assert "ENABLE_WANDB     : True" in wandb_out
    assert "WANDB_PROJECT: b601-vla_test" in wandb_out
    assert "Cấu hình hợp lệ!" in wandb_out

    # ENABLE_WANDB=True with invalid WANDB_PROJECT / WANDB_ENTITY raises ValueError.
    with pytest.raises(ValueError):
        _run_cell2(ENABLE_WANDB=True, WANDB_PROJECT="bad/project")
    with pytest.raises(ValueError):
        _run_cell2(ENABLE_WANDB=True, WANDB_PROJECT="b601-vla", WANDB_ENTITY="bad entity")

    # Diffusion valid & invalid configs
    diff_out = _run_cell2(POLICY_TYPE="diffusion", ACT_HIGH_RES_BACKBONE=True)
    assert "chỉ áp dụng cho ACT" in diff_out
    assert "khi chạy Diffusion." in diff_out
    assert "Cấu hình hợp lệ!" in diff_out
    for bad_diff in (
        {"DIFFUSION_HORIZON": 60},
        {"DIFFUSION_HORIZON": True},
        {"DIFFUSION_N_ACTION_STEPS": 64},
        {"DIFFUSION_N_ACTION_STEPS": True},
        {"DIFFUSION_RESIZE_H": 32},
        {"DIFFUSION_RESIZE_H": 240.9},
        {"DIFFUSION_RESIZE_W": True},
        {"DIFFUSION_CROP_RATIO": 0.0},
        {"DIFFUSION_CROP_RATIO": True},
        {"DIFFUSION_NUM_INFERENCE_STEPS": 0},
        {"DIFFUSION_NUM_INFERENCE_STEPS": True},
    ):
        with pytest.raises(AssertionError):
            _run_cell2(POLICY_TYPE="diffusion", **bad_diff)

    # Multi-Task DiT valid & invalid configs
    dit_out = _run_cell2(POLICY_TYPE="multi_task_dit", ACT_HIGH_RES_BACKBONE=True, DIT_HORIZON=32, DIT_N_ACTION_STEPS=31)
    assert "chỉ áp dụng cho ACT" in dit_out
    assert "khi chạy Multi-Task DiT." in dit_out
    assert "Cấu hình hợp lệ!" in dit_out
    for bad_dit in (
        {"DIT_OBJECTIVE": "ddpm"},
        {"DIT_HORIZON": 0},
        {"DIT_HORIZON": 1},
        {"DIT_HORIZON": True},
        {"DIT_N_ACTION_STEPS": 32},
        {"DIT_N_ACTION_STEPS": 33},
        {"DIT_N_ACTION_STEPS": True},
        {"DIT_NUM_INFERENCE_STEPS": 0},
        {"DIT_NUM_INFERENCE_STEPS": True},
        {"DIT_IMAGE_RESIZE_SIZE": 128},
        {"DIT_IMAGE_RESIZE_SIZE": 240.5},
        {"DIT_IMAGE_RESIZE_SIZE": True},
    ):
        with pytest.raises(AssertionError):
            _run_cell2(POLICY_TYPE="multi_task_dit", **bad_dit)

    # X-VLA valid & invalid configs (only action_mode="auto" allowed for B601-RS 7-DoF)
    xvla_out = _run_cell2(POLICY_TYPE="xvla", ACT_HIGH_RES_BACKBONE=True, XVLA_ACTION_MODE="auto")
    assert "chỉ áp dụng cho ACT" in xvla_out
    assert "khi chạy X-VLA." in xvla_out
    assert "Cấu hình hợp lệ!" in xvla_out
    auto_dc_out = _run_cell2(AUTO_DISCONNECT_RUNTIME=True)
    assert "AUTO_DISCONNECT_RUNTIME: True" in auto_dc_out
    assert "Cấu hình hợp lệ!" in auto_dc_out
    for bad_xvla in (
        {"XVLA_BASE_PATH": " "},
        {"XVLA_ACTION_MODE": "joint"},
        {"XVLA_ACTION_MODE": "ee6d"},
        {"XVLA_ACTION_MODE": "invalid"},
        {"XVLA_RENAME_MAP": "{}"},
        {"XVLA_RENAME_MAP": '{"cam_ext": 1}'},
        {"XVLA_RENAME_MAP": '{" ": "observation.images.image"}'},
        {"XVLA_RENAME_MAP": '{"observation.images.cam_ext": "  "}'},
    ):
        with pytest.raises(AssertionError):
            _run_cell2(POLICY_TYPE="xvla", **bad_xvla)


def test_cell7_maybe_disconnect_runtime(monkeypatch, capsys):
    import types

    c7_ns = _load_cell_helpers("cell-7-verify-and-export", {"_B601_RUN_EXPORT": False})
    maybe_disconnect = c7_ns["_maybe_disconnect_runtime"]

    # 1. enabled=False never imports google.colab.
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    monkeypatch.delitem(sys.modules, "google", raising=False)
    assert maybe_disconnect(False) is False
    assert "google.colab" not in sys.modules

    # 2. enabled=True outside Colab returns False cleanly without raising.
    orig_import = __import__

    def _block_colab(name, *args, **kwargs):
        if name == "google.colab" or name.startswith("google.colab."):
            raise ImportError("no google.colab")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _block_colab)
    assert maybe_disconnect(True) is False
    assert "Không chạy trên Google Colab" in capsys.readouterr().out
    monkeypatch.setattr("builtins.__import__", orig_import)

    # 3. enabled=True on Colab flushes Drive strictly BEFORE calling runtime.unassign().
    order: list[str] = []
    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_colab.drive = types.SimpleNamespace(flush_and_unmount=lambda: order.append("flush"))
    fake_colab.runtime = types.SimpleNamespace(unassign=lambda: order.append("unassign"))
    fake_google.colab = fake_colab
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.setattr(c7_ns["time"], "sleep", lambda _s: order.append("sleep"))

    assert maybe_disconnect(True) is True
    assert order == ["flush", "sleep", "unassign"]
    assert "Đang flush & unmount Google Drive" in capsys.readouterr().out

    # 4. If drive.flush_and_unmount() fails, runtime.unassign() MUST NOT be called.
    order.clear()

    def _fail_flush():
        order.append("flush_fail")
        raise RuntimeError("FUSE busy")

    fake_colab.drive = types.SimpleNamespace(flush_and_unmount=_fail_flush)
    assert maybe_disconnect(True) is False
    assert order == ["flush_fail"]
    err_out = capsys.readouterr().out
    assert "KHÔNG tự ngắt runtime" in err_out
    assert "FUSE busy" in err_out


def test_parse_compact_number():
    h = _load_cell6_helpers()
    parse = h["parse_compact_number"]

    assert parse("200") == pytest.approx(200.0)
    assert parse("5K") == pytest.approx(5000.0)
    assert parse("1.2M") == pytest.approx(1_200_000.0)
    assert parse("3G") == pytest.approx(3_000_000_000.0)
    assert parse("2.5B") == pytest.approx(2_500_000_000.0)
    assert parse(" 4.5K ") == pytest.approx(4500.0)
    assert parse("-1.5") == pytest.approx(-1.5)
    assert parse("1e-4") == pytest.approx(1e-4)

    for bad in ("", "abc", "nan", "inf", "-inf", "1.2X", "1e309", "K"):
        assert parse(bad) is None


def test_train_log_metric_parser():
    h = _load_cell6_helpers()
    Parser = h["TrainLogMetricParser"]

    # Exact < 1000 step with ACT metrics.
    p = Parser()
    res = p.parse_line(
        "INFO step:200 smpl:3.2K ep:1 epch:0.25 loss:0.450 l1_loss:0.400 kld_loss:0.050 "
        "grdn:1.25 lr:1.0e-05 updt_s:0.12 data_s:0.01 smp/s:133.3 mem_gb:4.2"
    )
    assert res is not None
    step, metrics = res
    assert step == 200
    assert metrics == {
        "train/epoch": pytest.approx(0.25),
        "train/loss": pytest.approx(0.450),
        "train/l1_loss": pytest.approx(0.400),
        "train/kld_loss": pytest.approx(0.050),
        "train/grad_norm": pytest.approx(1.25),
        "train/lr": pytest.approx(1e-5),
        "train/updt_s": pytest.approx(0.12),
        "train/data_s": pytest.approx(0.01),
        "train/samples_per_s": pytest.approx(133.3),
        "sys/gpu_mem_gb": pytest.approx(4.2),
    }

    # tqdm prefix overrides compact step token.
    res_tqdm = p.parse_line(
        "Training:  25%| 10000/40000 [10:00<30:00, 16.6it/s] "
        "step:10K smpl:160K ep:5 epch:2.5 loss:0.111 flow_loss:0.099 grdn:0.5"
    )
    assert res_tqdm is not None
    assert res_tqdm[0] == 10000
    assert res_tqdm[1]["train/flow_loss"] == pytest.approx(0.099)
    assert res_tqdm[1]["train/loss"] == pytest.approx(0.111)

    # Non-metric, malformed, and warning lines return None.
    assert p.parse_line("WARNING: something harmless happened") is None
    assert p.parse_line("INFO loading dataset from disk") is None
    assert p.parse_line("step:10200 loss:nan") is None
    assert p.parse_line("INFO step:10200 loss:0.200foo grdn:0.5") is None

    # Compact suffix on non-step metric (e.g. smp/s:1.2K) and trailing boundaries.
    res_compact = p.parse_line(
        "INFO step:10200 smpl:160K ep:5 epch:2.5 loss:0.150, smp/s:1.2K]"
    )
    assert res_compact is not None
    assert res_compact[0] == 10200
    assert res_compact[1]["train/loss"] == pytest.approx(0.150)
    assert res_compact[1]["train/samples_per_s"] == pytest.approx(1200.0)

    # NO-tqdm (TQDM_DISABLE=1) across step:5K with log_freq=200.
    p_notqdm = Parser(initial_step=4400, log_freq=200)
    expected_steps = [4600, 4800, 5000, 5200, 5400]
    for exp_step in expected_steps:
        out = p_notqdm.parse_line("INFO step:5K smpl:80K ep:3 epch:1.5 loss:0.200 grdn:0.8")
        assert out is not None
        assert out[0] == exp_step
        assert out[1]["train/loss"] == pytest.approx(0.200)

    # Custom 'log_freq': 100 and JSON double-quoted "log_freq": 100 parsed from config lines.
    p_custom = Parser(initial_step=0, log_freq=200)
    assert p_custom.parse_line("{'log_freq': 100, 'save_freq': 10000}") is None
    assert p_custom.log_freq == 100
    p_json_freq = Parser(initial_step=0, log_freq=200)
    assert p_json_freq.parse_line('{"log_freq": 100, "save_freq": 10000}') is None
    assert p_json_freq.log_freq == 100

    # ckpt_match updates last_step only (not last_train_step).
    assert p_custom.parse_line("Checkpoint policy after step 1000") is None
    assert p_custom.last_step == 1000
    assert p_custom.last_train_step == 0
    out_after_ckpt = p_custom.parse_line("INFO step:1K smpl:16K ep:1 epch:1.0 loss:0.300")
    assert out_after_ckpt is not None and out_after_ckpt[0] == 1000
    assert p_custom.last_train_step == 1000
    out_next_after_ckpt = p_custom.parse_line("INFO step:1K smpl:18K ep:1 epch:1.1 loss:0.290")
    assert out_next_after_ckpt is not None and out_next_after_ckpt[0] == 1100

    # eval_loss line updates last_step only and emits eval/loss; out-of-order eval is skipped.
    eval_out = p_custom.parse_line("INFO step 2000: eval_loss=0.1234")
    assert eval_out == (2000, {"eval/loss": pytest.approx(0.1234)})
    assert p_custom.last_step == 2000
    assert p_custom.last_train_step == 1100
    assert p_custom.parse_line("INFO step 1900: eval_loss=0.9999") is None
    assert p_custom.last_step == 2000

    # eval_steps=500 with log_freq=200: 1400 -> eval 1500 -> step:2K = 1600 -> 1800 -> 2000.
    p_eval500 = Parser(initial_step=1200, log_freq=200)
    assert p_eval500.parse_line("INFO step:1K loss:0.400")[0] == 1400
    assert p_eval500.parse_line("INFO step 1500: eval_loss=0.350") == (1500, {"eval/loss": pytest.approx(0.350)})
    assert p_eval500.last_step == 1500
    assert p_eval500.last_train_step == 1400
    assert p_eval500.parse_line("INFO step:2K loss:0.320")[0] == 1600
    assert p_eval500.parse_line("INFO step:2K loss:0.310")[0] == 1800
    assert p_eval500.parse_line("INFO step:2K loss:0.300")[0] == 2000

    # eval_steps=1100 with log_freq=200: zero drift, no dropped eval/loss.
    p_eval1100 = Parser(initial_step=800, log_freq=200)
    assert p_eval1100.parse_line("INFO step:1000 loss:0.500")[0] == 1000
    assert p_eval1100.parse_line("INFO step 1100: eval_loss=0.450") == (1100, {"eval/loss": pytest.approx(0.450)})
    assert p_eval1100.parse_line("INFO step:1K loss:0.420")[0] == 1200
    assert p_eval1100.parse_line("INFO step:1K loss:0.400")[0] == 1400
    assert p_eval1100.parse_line("INFO step:2K loss:0.380")[0] == 1600
    assert p_eval1100.parse_line("INFO step:2K loss:0.360")[0] == 1800
    assert p_eval1100.parse_line("INFO step:2K loss:0.340")[0] == 2000
    assert p_eval1100.parse_line("INFO step:2K loss:0.320")[0] == 2200
    assert p_eval1100.parse_line("INFO step 2200: eval_loss=0.310") == (2200, {"eval/loss": pytest.approx(0.310)})

    # Non-multiple initial_step=10050 with log_freq=200 snaps next step:10K tick to 10200.
    p_nonmult = Parser(initial_step=10050, log_freq=200)
    r_nm1 = p_nonmult.parse_line("INFO step:10K loss:0.200")
    r_nm2 = p_nonmult.parse_line("INFO step:10K loss:0.190")
    assert r_nm1 is not None and r_nm1[0] == 10200
    assert r_nm2 is not None and r_nm2[0] == 10400

    # Resume from initial_step=10000 maintains monotonic exact steps.
    p_resume = Parser(initial_step=10000, log_freq=200)
    r1 = p_resume.parse_line("INFO step:10K smpl:160K ep:5 epch:5.0 loss:0.150 flow_loss:0.120")
    r2 = p_resume.parse_line("INFO step:10K smpl:163K ep:5 epch:5.1 loss:0.145 flow_loss:0.115")
    assert r1 is not None and r1[0] == 10200
    assert r2 is not None and r2[0] == 10400
    assert r2[1]["train/flow_loss"] == pytest.approx(0.115)


def test_load_or_create_wandb_run_id(tmp_path: Path):
    import re

    h = _load_cell6_helpers()
    load_or_create = h["load_or_create_wandb_run_id"]
    id_re = re.compile(r"^[A-Za-z0-9_-]{4,64}$")

    run_dir = tmp_path / "drive_run"
    id_file = run_dir / "wandb_run_id.txt"

    # Fresh run writes valid run ID atomically.
    fresh_id = load_or_create(run_dir, resume=False)
    assert id_re.fullmatch(fresh_id)
    assert id_file.is_file()
    assert id_file.read_text(encoding="utf-8").strip() == fresh_id
    assert not any(p.name.startswith(".") for p in run_dir.iterdir())

    # Resume reuses saved ID.
    reused_id = load_or_create(run_dir, resume=True)
    assert reused_id == fresh_id

    # Resume with corrupt ID regenerates and persists a valid ID.
    id_file.write_text("bad id!!\n", encoding="utf-8")
    regen_id = load_or_create(run_dir, resume=True)
    assert id_re.fullmatch(regen_id)
    assert regen_id != fresh_id
    assert id_file.read_text(encoding="utf-8").strip() == regen_id

    # Resume with missing ID file generates and persists a valid ID.
    id_file.unlink()
    missing_regen_id = load_or_create(run_dir, resume=True)
    assert id_re.fullmatch(missing_regen_id)
    assert id_file.is_file()


def test_wandb_log_bridge(tmp_path: Path, monkeypatch):
    import types

    h = _load_cell6_helpers()
    Bridge = h["WandbLogBridge"]

    # enabled=False must never import wandb.
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    disabled_bridge = Bridge(
        enabled=False,
        project="b601-vla",
        entity="",
        run_name="act_disabled",
        drive_run_dir=tmp_path / "disabled",
        resume=False,
        initial_step=0,
        config={"policy_type": "act"},
    )
    disabled_bridge.start()
    disabled_bridge.handle_line("INFO step:200 loss:0.5")
    disabled_bridge.finish(0)
    assert "wandb" not in sys.modules
    assert not (tmp_path / "disabled" / "wandb_run_id.txt").exists()

    # enabled=True with fake wandb module + WANDB_API_KEY env.
    events: dict = {"login": [], "init": [], "logs": [], "finish": [], "raise_once": True}

    fake_run = types.SimpleNamespace(url="https://wandb.ai/test/b601-vla/runs/abc123")
    fake_wandb = types.ModuleType("wandb")

    def _login(**kwargs):
        events["login"].append(kwargs)

    def _init(**kwargs):
        events["init"].append(kwargs)
        return fake_run

    def _log(metrics, step):
        if events["raise_once"]:
            events["raise_once"] = False
            raise RuntimeError("transient network error")
        events["logs"].append((step, metrics))

    def _finish(exit_code=0):
        events["finish"].append(exit_code)

    fake_wandb.login = _login
    fake_wandb.init = _init
    fake_wandb.log = _log
    fake_wandb.finish = _finish

    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setenv("WANDB_API_KEY", "test-secret-key")

    run_dir = tmp_path / "enabled"
    bridge = Bridge(
        enabled=True,
        project="b601-vla",
        entity="my-team",
        run_name="act_enabled",
        drive_run_dir=run_dir,
        resume=False,
        initial_step=0,
        config={"policy_type": "act"},
    )
    bridge.start()
    assert events["login"] == [{"key": "test-secret-key", "relogin": True}]
    assert len(events["init"]) == 1
    assert events["init"][0]["project"] == "b601-vla"
    assert events["init"][0]["entity"] == "my-team"
    assert events["init"][0]["resume"] is None

    # First metric call hits RuntimeError and must be swallowed safely.
    bridge.handle_line("INFO step:200 loss:0.500 grdn:1.0")
    # Subsequent metric calls still succeed at exact monotonic steps.
    bridge.handle_line("INFO step:400 loss:0.400 l1_loss:0.350")
    bridge.handle_line("INFO step 400: eval_loss=0.380")
    bridge.finish(0)

    assert len(events["logs"]) == 2
    assert events["logs"][0][0] == 400
    assert events["logs"][0][1]["train/loss"] == pytest.approx(0.400)
    assert events["logs"][0][1]["train/l1_loss"] == pytest.approx(0.350)
    assert events["logs"][1] == (400, {"eval/loss": pytest.approx(0.380)})
    assert events["finish"] == [0]

    # WANDB_API_KEY unset calls wandb.login() with no kwargs.
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    monkeypatch.delitem(sys.modules, "google", raising=False)
    login_args: list[tuple[tuple, dict]] = []
    fake_wandb.login = lambda *args, **kwargs: login_args.append((args, kwargs))
    no_key_bridge = Bridge(
        enabled=True,
        project="b601-vla",
        entity="",
        run_name="act_no_key",
        drive_run_dir=tmp_path / "no_key",
        resume=False,
        initial_step=0,
        config={"policy_type": "act"},
    )
    no_key_bridge.start()
    assert login_args == [((), {})]
    no_key_bridge.finish(0)


def test_resolve_wandb_api_key_colab_fallback(monkeypatch):
    import types

    h = _load_cell6_helpers()
    resolve = h["resolve_wandb_api_key"]
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_userdata = types.SimpleNamespace(get=lambda name: "  colab-secret-123  " if name == "WANDB_API_KEY" else None)
    fake_colab.userdata = fake_userdata
    fake_google.colab = fake_colab
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    assert resolve() == "colab-secret-123"

    # Exception in userdata.get returns None cleanly.
    def _boom(_name):
        raise RuntimeError("secret not found")

    fake_colab.userdata = types.SimpleNamespace(get=_boom)
    assert resolve() is None


def test_run_training_wandb_fresh_and_resume(tmp_path: Path, monkeypatch):
    import types

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def get_device_capability(_idx: int) -> tuple[int, int]:
            return (8, 9)

    class _FakeTorch:
        cuda = _FakeCuda()

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    monkeypatch.setenv("WANDB_API_KEY", "test-key-integration")

    state: dict = {"init_calls": [], "log_calls": [], "finish_calls": []}
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.login = lambda **_kwargs: None
    fake_wandb.init = lambda **kwargs: (
        state["init_calls"].append(kwargs)
        or types.SimpleNamespace(url="https://wandb.ai/test/b601-vla/runs/live")
    )
    fake_wandb.log = lambda metrics, step: state["log_calls"].append((step, metrics))
    fake_wandb.finish = lambda exit_code=0: state["finish_calls"].append(exit_code)
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    def _make_fake_popen(output_text: str):
        class _FakePopen:
            def __init__(self, cmd, stdout, stderr, text, bufsize, start_new_session, env):
                self.stdout = io.StringIO(output_text)
                self.pid = 23456
                self._rc = 0

            def poll(self):
                return self._rc

            def wait(self, timeout=None):
                return self._rc

        return _FakePopen

    def _make_ns(base_dir: Path, *, resume: bool) -> dict:
        h = _load_cell6_helpers()
        h.update(
            {
                "LOCAL_OUTPUT_DIR": base_dir / "outputs" / "act_wandb_run",
                "LOCAL_LOG_DIR": base_dir / "logs",
                "DRIVE_RUN_DIR": base_dir / "drive_run",
                "LOCAL_DATASET_DIR": tmp_path / "dataset",
                "RUN_NAME": "act_wandb_run",
                "POLICY_TYPE": "act",
                "DATASET_REPO_ID": "local/test",
                "BATCH_SIZE": 8,
                "STEPS": 20000,
                "SAVE_FREQ": 10000,
                "EVAL_SPLIT": 0.1,
                "EVAL_STEPS": 2000,
                "ACT_CHUNK_SIZE": 40,
                "USE_AMP": True,
                "MIXED_PRECISION": "auto",
                "NUM_WORKERS": 0,
                "RESUME": resume,
                "OVERWRITE_DRIVE_RUN": False,
                "SYNC_INTERVAL_SEC": 60,
                "SMOLVLA_BASE_PATH": "lerobot/smolvla_base",
                "SMOLVLA_RENAME_MAP": "",
                "ENABLE_IMAGE_AUGMENT": False,
                "ACT_HIGH_RES_BACKBONE": False,
                "ENABLE_WANDB": True,
                "WANDB_PROJECT": "b601-vla",
                "WANDB_ENTITY": "",
            }
        )
        return h

    # --- Fresh run writes wandb_run_id.txt and streams metrics ---
    run_dir = tmp_path / "run_shared"
    fresh_h = _make_ns(run_dir, resume=False)
    monkeypatch.setattr(
        fresh_h["subprocess"],
        "Popen",
        _make_fake_popen(
            "INFO step:200 loss:0.600 l1_loss:0.550\n"
            "INFO step 200: eval_loss=0.580\n"
        ),
    )
    fresh_h["_run_training"]()

    id_file = run_dir / "drive_run" / "wandb_run_id.txt"
    assert id_file.is_file()
    saved_run_id = id_file.read_text(encoding="utf-8").strip()
    assert len(state["init_calls"]) == 1
    assert state["init_calls"][0]["id"] == saved_run_id
    assert state["init_calls"][0]["resume"] is None
    assert state["init_calls"][0]["entity"] is None
    assert state["init_calls"][0]["config"]["act_chunk_size"] == 40
    assert state["init_calls"][0]["config"]["initial_step"] == 0
    assert state["log_calls"][0][0] == 200
    assert state["log_calls"][0][1]["train/loss"] == pytest.approx(0.600)
    assert state["log_calls"][1] == (200, {"eval/loss": pytest.approx(0.580)})
    assert state["finish_calls"] == [0]

    # --- Resume reuses saved wandb_run_id.txt with resume="allow" and seeds log_freq from train_config.json ---
    ckpt_10k = _make_checkpoint(
        run_dir / "drive_run" / "checkpoints" / "010000",
        overrides={
            "pretrained_model/train_config.json": json.dumps(
                {
                    "scheduler": None,
                    "accelerator": {"mixed_precision": "no"},
                    "ema": None,
                    "log_freq": 100,
                }
            )
        },
    )
    assert ckpt_10k.is_dir()
    resume_h = _make_ns(run_dir, resume=True)
    monkeypatch.setattr(
        resume_h["subprocess"],
        "Popen",
        _make_fake_popen(
            "INFO step:10K loss:0.250 l1_loss:0.220\n"
            "INFO step:10K loss:0.240 l1_loss:0.210\n"
        ),
    )
    resume_h["_run_training"]()

    assert len(state["init_calls"]) == 2
    assert state["init_calls"][1]["id"] == saved_run_id
    assert state["init_calls"][1]["resume"] == "allow"
    assert state["init_calls"][1]["config"]["initial_step"] == 10000
    assert state["log_calls"][2][0] == 10100
    assert state["log_calls"][2][1]["train/loss"] == pytest.approx(0.250)
    assert state["log_calls"][3][0] == 10200
    assert state["log_calls"][3][1]["train/loss"] == pytest.approx(0.240)
    assert state["finish_calls"] == [0, 0]

    # --- Exception in subprocess.Popen after wandb_bridge.start() still calls wandb.finish(exit_code=-1) ---
    err_dir = tmp_path / "run_popen_error"
    err_h = _make_ns(err_dir, resume=False)

    def _raise_popen(*_args, **_kwargs):
        raise OSError("failed to spawn lerobot-train")

    monkeypatch.setattr(err_h["subprocess"], "Popen", _raise_popen)
    with pytest.raises(OSError, match="failed to spawn lerobot-train"):
        err_h["_run_training"]()
    assert state["finish_calls"] == [0, 0, -1]


def test_run_training_diffusion_dit_xvla_wandb_and_globals(tmp_path: Path, monkeypatch, capsys):
    import types

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def get_device_capability(_idx: int) -> tuple[int, int]:
            return (8, 9)

    class _FakeTorch:
        cuda = _FakeCuda()

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    monkeypatch.setenv("WANDB_API_KEY", "test-key-multi")

    init_calls: list[dict] = []
    finish_calls: list[int] = []
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.login = lambda **_kwargs: None
    fake_wandb.init = lambda **kwargs: (
        init_calls.append(kwargs)
        or types.SimpleNamespace(url="https://wandb.ai/test/b601-vla/runs/multi")
    )
    fake_wandb.log = lambda *_args, **_kwargs: None
    fake_wandb.finish = lambda exit_code=0: finish_calls.append(exit_code)
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    seen_cmds: list[list[str]] = []

    class _FakePopen:
        def __init__(self, cmd, stdout, stderr, text, bufsize, start_new_session, env):
            seen_cmds.append(cmd)
            self.stdout = io.StringIO("INFO step:200 loss:0.500\n")
            self.pid = 34567
            self._rc = 0

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            return self._rc

    xvla_rm = '{"observation.images.cam_ext":"observation.images.image","observation.images.cam_wrist":"observation.images.image2"}'
    cases = [
        (
            "diffusion",
            "auto",
            {
                "DIFFUSION_HORIZON": 64,
                "DIFFUSION_N_ACTION_STEPS": 24,
                "DIFFUSION_RESIZE_H": 240,
                "DIFFUSION_RESIZE_W": 320,
                "DIFFUSION_CROP_RATIO": 0.9,
                "DIFFUSION_NUM_INFERENCE_STEPS": 12,
            },
            {
                "diffusion_horizon": 64,
                "diffusion_n_action_steps": 24,
                "diffusion_resize_shape": [240, 320],
                "diffusion_crop_ratio": 0.9,
                "diffusion_num_inference_steps": 12,
            },
            ["--policy.type=diffusion", "--policy.horizon=64", "--policy.n_action_steps=24", "--policy.resize_shape=[240,320]"],
        ),
        (
            "multi_task_dit",
            "auto",
            {
                "DIT_OBJECTIVE": "diffusion",
                "DIT_HORIZON": 32,
                "DIT_N_ACTION_STEPS": 31,
                "DIT_NUM_INFERENCE_STEPS": 10,
                "DIT_IMAGE_RESIZE_SIZE": 256,
            },
            {
                "dit_objective": "diffusion",
                "dit_horizon": 32,
                "dit_n_action_steps": 31,
                "dit_num_inference_steps": 10,
                "dit_image_resize_size": 256,
            },
            ["--policy.type=multi_task_dit", "--policy.objective=diffusion", "--policy.n_action_steps=31", "--policy.image_resize_shape=[256,256]"],
        ),
        (
            "xvla",
            "auto",
            {
                "XVLA_BASE_PATH": "lerobot/xvla-base",
                "XVLA_RENAME_MAP": xvla_rm,
                "XVLA_ACTION_MODE": "auto",
                "XVLA_FREEZE_VISION": True,
                "XVLA_FREEZE_LANGUAGE": False,
            },
            {
                "xvla_base_path": "lerobot/xvla-base",
                "xvla_action_mode": "auto",
                "xvla_dtype": "bfloat16",
                "xvla_freeze_vision": True,
                "xvla_freeze_language": False,
            },
            ["--policy.path=lerobot/xvla-base", "--policy.dtype=bfloat16", "--policy.action_mode=auto"],
        ),
        (
            "xvla",
            "fp16",
            {
                "XVLA_BASE_PATH": "lerobot/xvla-base",
                "XVLA_RENAME_MAP": xvla_rm,
                "XVLA_ACTION_MODE": "auto",
                "XVLA_FREEZE_VISION": False,
                "XVLA_FREEZE_LANGUAGE": True,
            },
            {
                "xvla_base_path": "lerobot/xvla-base",
                "xvla_action_mode": "auto",
                "xvla_dtype": "float32",
                "xvla_freeze_vision": False,
                "xvla_freeze_language": True,
            },
            ["--policy.path=lerobot/xvla-base", "--policy.dtype=float32", "--policy.action_mode=auto"],
        ),
    ]

    for idx, (policy_type, mp, extra_globals, expected_cfg, expected_args) in enumerate(cases):
        base_dir = tmp_path / f"case_{idx}_{policy_type}_{mp}"
        h = _load_cell6_helpers()
        h.update(
            {
                "LOCAL_OUTPUT_DIR": base_dir / "outputs" / f"run_{idx}",
                "LOCAL_LOG_DIR": base_dir / "logs",
                "DRIVE_RUN_DIR": base_dir / "drive_run",
                "LOCAL_DATASET_DIR": tmp_path / "dataset",
                "RUN_NAME": f"run_{idx}",
                "POLICY_TYPE": policy_type,
                "DATASET_REPO_ID": "local/test",
                "BATCH_SIZE": 8,
                "STEPS": 100,
                "SAVE_FREQ": 50,
                "EVAL_SPLIT": 0.0,
                "EVAL_STEPS": 0,
                "ACT_CHUNK_SIZE": 40,
                "USE_AMP": True,
                "MIXED_PRECISION": mp,
                "NUM_WORKERS": 0,
                "RESUME": False,
                "OVERWRITE_DRIVE_RUN": False,
                "SYNC_INTERVAL_SEC": 60,
                "SMOLVLA_BASE_PATH": "lerobot/smolvla_base",
                "SMOLVLA_RENAME_MAP": "",
                "ENABLE_IMAGE_AUGMENT": False,
                "ACT_HIGH_RES_BACKBONE": True,
                "ENABLE_WANDB": True,
                "WANDB_PROJECT": "b601-vla",
                "WANDB_ENTITY": "",
            }
        )
        h.update(extra_globals)
        monkeypatch.setattr(h["subprocess"], "Popen", _FakePopen)
        h["_run_training"]()

        out = capsys.readouterr().out
        assert f"ACT high-res backbone: n/a ({policy_type})" in out
        cfg = init_calls[-1]["config"]
        for key, val in expected_cfg.items():
            assert cfg[key] == val, f"{policy_type}/{mp}: expected {key}={val!r}, got {cfg.get(key)!r}"
        for arg in expected_args:
            assert arg in seen_cmds[-1]

    assert finish_calls == [0, 0, 0, 0]

    # Verify _run_training does NOT silently truncate float/bool globals before build_train_cmd checks them.
    bad_dir = tmp_path / "case_bad_float_global"
    bad_h = _load_cell6_helpers()
    bad_h.update(
        {
            "LOCAL_OUTPUT_DIR": bad_dir / "outputs" / "bad_run",
            "LOCAL_LOG_DIR": bad_dir / "logs",
            "DRIVE_RUN_DIR": bad_dir / "drive_run",
            "LOCAL_DATASET_DIR": tmp_path / "dataset",
            "RUN_NAME": "bad_run",
            "POLICY_TYPE": "diffusion",
            "DATASET_REPO_ID": "local/test",
            "BATCH_SIZE": 8,
            "STEPS": 100,
            "SAVE_FREQ": 50,
            "EVAL_SPLIT": 0.0,
            "EVAL_STEPS": 0,
            "ACT_CHUNK_SIZE": 40,
            "USE_AMP": True,
            "MIXED_PRECISION": "auto",
            "NUM_WORKERS": 0,
            "RESUME": False,
            "OVERWRITE_DRIVE_RUN": False,
            "SYNC_INTERVAL_SEC": 60,
            "SMOLVLA_BASE_PATH": "lerobot/smolvla_base",
            "SMOLVLA_RENAME_MAP": "",
            "ENABLE_IMAGE_AUGMENT": False,
            "ACT_HIGH_RES_BACKBONE": False,
            "DIFFUSION_RESIZE_H": 240.9,
        }
    )
    with pytest.raises(ValueError):
        bad_h["_run_training"]()


def test_lerobot_071_cli_parse_dry_run(tmp_path: Path):
    lerobot = pytest.importorskip("lerobot")
    if getattr(lerobot, "__version__", None) != "0.7.1":
        pytest.skip(f"Requires lerobot 0.7.1 (found {getattr(lerobot, '__version__', None)})")

    dummy_dataset_dir = tmp_path / "dummy_dataset"
    dummy_dataset_dir.mkdir()

    import torchvision.models

    weight_enum = torchvision.models.get_weight("ResNet50_Weights.IMAGENET1K_V2")
    assert weight_enum is not None

    import lerobot.policies  # noqa: F401
    from lerobot.configs import parser
    from lerobot.configs.train import TrainPipelineConfig

    h = _load_cell6_helpers()
    build_train_cmd = h["build_train_cmd"]

    def _parse(cmd: list[str]) -> TrainPipelineConfig:
        old_argv = sys.argv
        sys.argv = cmd
        parser._config_path_args.clear()
        parser._config_yaml_overrides.clear()
        try:
            @parser.wrap()
            def _inner(cfg: TrainPipelineConfig) -> TrainPipelineConfig:
                cfg.validate()
                return cfg
            return _inner()
        finally:
            sys.argv = old_argv

    act_cmd = build_train_cmd(
        policy_type="act",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root=dummy_dataset_dir,
        output_dir=tmp_path / "act_fresh_out",
        job_name="act_dry_run",
        batch_size=16,
        steps=40000,
        save_freq=10000,
        eval_split=0.1,
        eval_steps=2000,
        act_chunk_size=40,
        mixed_precision="bf16",
        num_workers=4,
        device="cpu",
    )
    act_cfg = _parse(act_cmd)
    assert act_cfg.policy.type == "act"
    assert act_cfg.policy.chunk_size == 40
    assert act_cfg.policy.n_action_steps == 40
    assert act_cfg.accelerator.mixed_precision == "bf16"
    assert act_cfg.dataset.eval_split == 0.1
    assert act_cfg.eval_steps == 2000
    assert act_cfg.policy.push_to_hub is False
    assert act_cfg.trackio.enable is False

    # Also dry-run resume against the saved train_config.json.
    ckpt_pretrained = tmp_path / "resume_src" / "checkpoints" / "010000" / "pretrained_model"
    ckpt_pretrained.mkdir(parents=True)
    act_cfg.save_pretrained(ckpt_pretrained)

    resume_cmd = build_train_cmd(
        policy_type="act",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root=dummy_dataset_dir,
        output_dir=tmp_path / "act_resume_out",
        job_name="act_dry_run",
        batch_size=16,
        steps=50000,
        save_freq=10000,
        resume=True,
        resume_config_path=ckpt_pretrained / "train_config.json",
    )
    resumed_cfg = _parse(resume_cmd)
    assert resumed_cfg.resume is True
    assert resumed_cfg.steps == 50000
    assert Path(resumed_cfg.dataset.root) == dummy_dataset_dir
    assert resumed_cfg.checkpoint_path == ckpt_pretrained.parent
    assert resumed_cfg.accelerator.mixed_precision == "bf16"
    assert resumed_cfg.policy.push_to_hub is False
    assert resumed_cfg.trackio.enable is False

    # SmolVLA CLI parse dry-run using a local config.json (no Hub download).
    smol_dir = tmp_path / "local_smolvla_base"
    smol_dir.mkdir()
    (smol_dir / "config.json").write_text(
        json.dumps(
            {
                "type": "smolvla",
                "n_obs_steps": 1,
                "input_features": {},
                "output_features": {},
                "device": "cpu",
                "use_amp": False,
                "push_to_hub": True,
                "chunk_size": 50,
                "n_action_steps": 50,
                "empty_cameras": 0,
            }
        ),
        encoding="utf-8",
    )
    rm = '{"observation.images.cam_ext":"observation.images.camera1","observation.images.cam_wrist":"observation.images.camera2"}'
    smol_cmd = build_train_cmd(
        policy_type="smolvla",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root=dummy_dataset_dir,
        output_dir=tmp_path / "smol_fresh_out",
        job_name="smol_dry_run",
        batch_size=8,
        steps=20000,
        save_freq=10000,
        eval_split=0.1,
        eval_steps=2000,
        mixed_precision="bf16",
        num_workers=4,
        device="cpu",
        smolvla_base_path=str(smol_dir),
        smolvla_rename_map=rm,
        enable_image_augment=True,
    )
    smol_cfg = _parse(smol_cmd)
    assert smol_cfg.policy.type == "smolvla"
    assert smol_cfg.policy.pretrained_path == smol_dir
    assert smol_cfg.dataset.image_transforms.enable is True
    assert smol_cfg.rename_map == {
        "observation.images.cam_ext": "observation.images.camera1",
        "observation.images.cam_wrist": "observation.images.camera2",
    }
    assert smol_cfg.accelerator.mixed_precision == "bf16"
    assert smol_cfg.policy.push_to_hub is False
    assert smol_cfg.trackio.enable is False

    smol_ckpt_pretrained = tmp_path / "smol_resume_src" / "checkpoints" / "010000" / "pretrained_model"
    smol_ckpt_pretrained.mkdir(parents=True)
    smol_cfg.save_pretrained(smol_ckpt_pretrained)
    smol_resume_cmd = build_train_cmd(
        policy_type="smolvla",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root=dummy_dataset_dir,
        output_dir=tmp_path / "smol_resume_out",
        job_name="smol_dry_run",
        batch_size=8,
        steps=30000,
        save_freq=10000,
        resume=True,
        resume_config_path=smol_ckpt_pretrained / "train_config.json",
    )
    smol_resumed_cfg = _parse(smol_resume_cmd)
    assert smol_resumed_cfg.resume is True
    assert smol_resumed_cfg.steps == 30000
    assert smol_resumed_cfg.checkpoint_path == smol_ckpt_pretrained.parent
    assert smol_resumed_cfg.accelerator.mixed_precision == "bf16"
    assert smol_resumed_cfg.policy.push_to_hub is False
    assert smol_resumed_cfg.trackio.enable is False

    # Diffusion CLI parse + save_pretrained() -> resume=True round-trip.
    diff_cmd = build_train_cmd(
        policy_type="diffusion",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root=dummy_dataset_dir,
        output_dir=tmp_path / "diff_fresh_out",
        job_name="diff_dry_run",
        batch_size=16,
        steps=40000,
        save_freq=10000,
        eval_split=0.1,
        eval_steps=2000,
        mixed_precision="bf16",
        num_workers=4,
        device="cpu",
        diffusion_horizon=64,
        diffusion_n_action_steps=32,
        diffusion_resize_shape=(240, 320),
        diffusion_crop_ratio=0.95,
        diffusion_num_inference_steps=16,
    )
    diff_cfg = _parse(diff_cmd)
    assert diff_cfg.policy.type == "diffusion"
    assert diff_cfg.policy.horizon == 64
    assert diff_cfg.policy.n_action_steps == 32
    assert tuple(diff_cfg.policy.resize_shape) == (240, 320)
    assert diff_cfg.policy.crop_ratio == pytest.approx(0.95)
    assert diff_cfg.policy.noise_scheduler_type == "DDIM"
    assert diff_cfg.policy.num_inference_steps == 16

    diff_ckpt_pretrained = tmp_path / "diff_resume_src" / "checkpoints" / "010000" / "pretrained_model"
    diff_ckpt_pretrained.mkdir(parents=True)
    diff_cfg.save_pretrained(diff_ckpt_pretrained)
    diff_resume_cmd = build_train_cmd(
        policy_type="diffusion",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root=dummy_dataset_dir,
        output_dir=tmp_path / "diff_resume_out",
        job_name="diff_dry_run",
        batch_size=16,
        steps=50000,
        save_freq=10000,
        resume=True,
        resume_config_path=diff_ckpt_pretrained / "train_config.json",
    )
    diff_resumed_cfg = _parse(diff_resume_cmd)
    assert diff_resumed_cfg.resume is True
    assert diff_resumed_cfg.policy.type == "diffusion"
    assert diff_resumed_cfg.policy.horizon == 64
    assert diff_resumed_cfg.policy.n_action_steps == 32
    assert diff_resumed_cfg.policy.noise_scheduler_type == "DDIM"
    assert diff_resumed_cfg.policy.num_inference_steps == 16

    # Multi-Task DiT (flow_matching + diffusion) CLI parse + save_pretrained() -> resume=True round-trip.
    for obj in ("flow_matching", "diffusion"):
        dit_cmd = build_train_cmd(
            policy_type="multi_task_dit",
            dataset_repo_id="local/b601_pick_corner_bracket",
            dataset_root=dummy_dataset_dir,
            output_dir=tmp_path / f"dit_{obj}_fresh_out",
            job_name=f"dit_{obj}_dry_run",
            batch_size=8,
            steps=40000,
            save_freq=10000,
            eval_split=0.1,
            eval_steps=2000,
            mixed_precision="bf16",
            num_workers=4,
            device="cpu",
            dit_objective=obj,
            dit_horizon=32,
            dit_n_action_steps=24,
            dit_num_inference_steps=16,
            dit_image_resize_size=240,
        )
        dit_cfg = _parse(dit_cmd)
        assert dit_cfg.policy.type == "multi_task_dit"
        assert dit_cfg.policy.objective == obj
        assert dit_cfg.policy.horizon == 32
        assert dit_cfg.policy.n_action_steps == 24
        assert tuple(dit_cfg.policy.image_resize_shape) == (240, 240)
        assert tuple(dit_cfg.policy.image_crop_shape) == (224, 224)
        if obj == "diffusion":
            assert dit_cfg.policy.noise_scheduler_type == "DDIM"
            assert dit_cfg.policy.num_inference_steps == 16
        else:
            assert dit_cfg.policy.num_integration_steps == 16

        dit_ckpt_pretrained = tmp_path / f"dit_{obj}_resume_src" / "checkpoints" / "010000" / "pretrained_model"
        dit_ckpt_pretrained.mkdir(parents=True)
        dit_cfg.save_pretrained(dit_ckpt_pretrained)
        dit_resume_cmd = build_train_cmd(
            policy_type="multi_task_dit",
            dataset_repo_id="local/b601_pick_corner_bracket",
            dataset_root=dummy_dataset_dir,
            output_dir=tmp_path / f"dit_{obj}_resume_out",
            job_name=f"dit_{obj}_dry_run",
            batch_size=8,
            steps=50000,
            save_freq=10000,
            resume=True,
            resume_config_path=dit_ckpt_pretrained / "train_config.json",
        )
        dit_resumed_cfg = _parse(dit_resume_cmd)
        assert dit_resumed_cfg.resume is True
        assert dit_resumed_cfg.policy.type == "multi_task_dit"
        assert dit_resumed_cfg.policy.objective == obj
        assert dit_resumed_cfg.policy.horizon == 32
        assert dit_resumed_cfg.policy.n_action_steps == 24

    # X-VLA CLI parse + save_pretrained() -> resume=True round-trip (local config.json).
    xvla_dir = tmp_path / "local_xvla_base"
    xvla_dir.mkdir()
    (xvla_dir / "config.json").write_text(
        json.dumps(
            {
                "type": "xvla",
                "n_obs_steps": 1,
                "input_features": {},
                "output_features": {},
                "device": "cpu",
                "use_amp": False,
                "push_to_hub": True,
                "dtype": "float32",
                "chunk_size": 32,
                "n_action_steps": 32,
                "action_mode": "auto",
            }
        ),
        encoding="utf-8",
    )
    xvla_rm = '{"observation.images.cam_ext":"observation.images.image","observation.images.cam_wrist":"observation.images.image2"}'
    xvla_cmd = build_train_cmd(
        policy_type="xvla",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root=dummy_dataset_dir,
        output_dir=tmp_path / "xvla_fresh_out",
        job_name="xvla_dry_run",
        batch_size=4,
        steps=20000,
        save_freq=10000,
        eval_split=0.1,
        eval_steps=2000,
        mixed_precision="bf16",
        num_workers=4,
        device="cpu",
        xvla_base_path=str(xvla_dir),
        xvla_rename_map=xvla_rm,
        xvla_action_mode="auto",
        xvla_freeze_vision=True,
        xvla_freeze_language=False,
    )
    xvla_cfg = _parse(xvla_cmd)
    assert xvla_cfg.policy.type == "xvla"
    assert xvla_cfg.policy.pretrained_path == xvla_dir
    assert str(xvla_cfg.policy.dtype) == "torch.bfloat16"
    assert xvla_cfg.policy.action_mode == "auto"
    assert xvla_cfg.policy.freeze_vision_encoder is True
    assert xvla_cfg.policy.freeze_language_encoder is False
    assert xvla_cfg.policy.train_policy_transformer is True
    assert xvla_cfg.policy.train_soft_prompts is True
    assert xvla_cfg.rename_map == {
        "observation.images.cam_ext": "observation.images.image",
        "observation.images.cam_wrist": "observation.images.image2",
    }

    xvla_ckpt_pretrained = tmp_path / "xvla_resume_src" / "checkpoints" / "010000" / "pretrained_model"
    xvla_ckpt_pretrained.mkdir(parents=True)
    xvla_cfg.save_pretrained(xvla_ckpt_pretrained)
    xvla_resume_cmd = build_train_cmd(
        policy_type="xvla",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root=dummy_dataset_dir,
        output_dir=tmp_path / "xvla_resume_out",
        job_name="xvla_dry_run",
        batch_size=4,
        steps=30000,
        save_freq=10000,
        resume=True,
        resume_config_path=xvla_ckpt_pretrained / "train_config.json",
    )
    xvla_resumed_cfg = _parse(xvla_resume_cmd)
    assert xvla_resumed_cfg.resume is True
    assert xvla_resumed_cfg.policy.type == "xvla"
    assert xvla_resumed_cfg.policy.action_mode == "auto"
    assert str(xvla_resumed_cfg.policy.dtype) == "torch.bfloat16"

    # And eval_split=0 dry-run.
    noeval_cmd = build_train_cmd(
        policy_type="act",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root=dummy_dataset_dir,
        output_dir=tmp_path / "act_noeval_out",
        job_name="act_dry_run",
        batch_size=16,
        steps=40000,
        save_freq=10000,
        eval_split=0.0,
        eval_steps=2000,
        mixed_precision="no",
        device="cpu",
    )
    noeval_cfg = _parse(noeval_cmd)
    assert noeval_cfg.dataset.eval_split == 0.0
    assert noeval_cfg.eval_steps == 0
    assert noeval_cfg.accelerator.mixed_precision == "no"

    # High-res ACT backbone + image augmentation CLI parse dry-run.
    act_hr_cmd = build_train_cmd(
        policy_type="act",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root=dummy_dataset_dir,
        output_dir=tmp_path / "act_hr_out",
        job_name="act_hr_dry_run",
        batch_size=16,
        steps=40000,
        save_freq=10000,
        eval_split=0.1,
        eval_steps=2000,
        act_chunk_size=40,
        mixed_precision="bf16",
        num_workers=4,
        device="cpu",
        enable_image_augment=True,
        act_high_res_backbone=True,
    )
    act_hr_cfg = _parse(act_hr_cmd)
    assert act_hr_cfg.dataset.image_transforms.enable is True
    assert act_hr_cfg.policy.vision_backbone == "resnet50"
    assert act_hr_cfg.policy.pretrained_backbone_weights == "ResNet50_Weights.IMAGENET1K_V2"
    assert act_hr_cfg.policy.replace_final_stride_with_dilation == 1

    # Verify save_pretrained() -> resume=True round-trip preserves image_transforms and backbone.
    act_hr_ckpt_pretrained = tmp_path / "act_hr_resume_src" / "checkpoints" / "010000" / "pretrained_model"
    act_hr_ckpt_pretrained.mkdir(parents=True)
    act_hr_cfg.save_pretrained(act_hr_ckpt_pretrained)
    act_hr_resume_cmd = build_train_cmd(
        policy_type="act",
        dataset_repo_id="local/b601_pick_corner_bracket",
        dataset_root=dummy_dataset_dir,
        output_dir=tmp_path / "act_hr_resume_out",
        job_name="act_hr_dry_run",
        batch_size=16,
        steps=50000,
        save_freq=10000,
        resume=True,
        resume_config_path=act_hr_ckpt_pretrained / "train_config.json",
    )
    act_hr_resumed_cfg = _parse(act_hr_resume_cmd)
    assert act_hr_resumed_cfg.resume is True
    assert act_hr_resumed_cfg.dataset.image_transforms.enable is True
    assert act_hr_resumed_cfg.policy.vision_backbone == "resnet50"
    assert act_hr_resumed_cfg.policy.pretrained_backbone_weights == "ResNet50_Weights.IMAGENET1K_V2"
    assert act_hr_resumed_cfg.policy.replace_final_stride_with_dilation == 1

    # Confirm ACTPolicy builds and runs a forward pass with ResNet50 + dilation=1.
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    tiny_cfg = ACTConfig(
        vision_backbone="resnet50",
        pretrained_backbone_weights=None,
        replace_final_stride_with_dilation=1,
        dim_model=64,
        n_heads=4,
        dim_feedforward=128,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        chunk_size=4,
        n_action_steps=4,
        device="cpu",
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.cam_ext": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(6,)),
        },
    )
    tiny_policy = ACTPolicy(tiny_cfg)
    tiny_policy.eval()
    with torch.no_grad():
        dummy_img = torch.zeros(1, 3, 128, 128)
        fmap = tiny_policy.model.backbone(dummy_img)["feature_map"]
        assert tuple(fmap.shape) == (1, 2048, 8, 8)
        actions = tiny_policy.predict_action_chunk(
            {
                "observation.state": torch.zeros(1, 6),
                "observation.images.cam_ext": dummy_img,
            }
        )
        assert tuple(actions.shape) == (1, 4, 6)
