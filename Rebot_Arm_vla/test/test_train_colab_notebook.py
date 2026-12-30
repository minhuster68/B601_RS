"""Tests for Rebot_Arm_vla/notebooks/train_colab.ipynb (Step 2)."""

import ast
import io
import json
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

    # M6: Cell 1 must NOT import torch or numpy before Cell 4 installs lerobot.
    cell1_tree = ast.parse(cells_by_id["cell-1-gpu-check"])
    for node in ast.walk(cell1_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in ("torch", "numpy")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in ("torch", "numpy")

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

    # m10: Cell 7 uses find_latest_complete_checkpoint.
    assert "find_latest_complete_checkpoint" in cells_by_id["cell-7-verify-and-export"]

    # N12: Cell 8 checklist mentions processor safetensors.
    assert "policy_preprocessor_step_*.safetensors" in cells_by_id["cell-8-disconnect-reminder"]
    assert "policy_postprocessor_step_*.safetensors" in cells_by_id["cell-8-disconnect-reminder"]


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
    assert "ACT_HIGH_RES_BACKBONE" in smol_out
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
