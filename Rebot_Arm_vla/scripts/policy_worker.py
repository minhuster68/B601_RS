#!/usr/bin/env python3
"""Isolated LeRobot inference worker communicating over framed binary stdio IPC.

This script runs inside the LeRobot conda Python environment (e.g.
``~/miniforge3/envs/lerobot/bin/python``). Standard output (fd 1) is duplicated
for binary IPC and redirected to stderr (fd 2) before importing ``torch`` or
``lerobot`` so stray library output can never corrupt the framing protocol.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

# Ensure sibling policy_common.py is importable regardless of cwd.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import numpy as np  # noqa: E402
from policy_common import JOINT_NAMES, read_frame, validate_checkpoint_dir, write_frame  # noqa: E402

_LANGUAGE_POLICIES = frozenset({'smolvla', 'multi_task_dit', 'xvla'})
_SUBSET_IMAGE_KEY_POLICIES = frozenset({'smolvla', 'xvla'})
_NO_DEFAULT_AMP_POLICIES = frozenset({'smolvla', 'xvla'})


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _select_device(torch_mod: Any, requested: str) -> Any:
    req = str(requested or 'cuda').strip().lower()
    if req.startswith('cuda') and not torch_mod.cuda.is_available():
        _log(f'CUDA requested ({requested!r}) but unavailable; falling back to cpu.')
        return torch_mod.device('cpu')
    return torch_mod.device(req)


def _build_warmup_observation(cfg: Any, FeatureType: Any) -> dict[str, np.ndarray]:
    obs: dict[str, np.ndarray] = {}
    for key, feature in (cfg.input_features or {}).items():
        shape = tuple(int(dim) for dim in feature.shape)
        if feature.type == FeatureType.VISUAL:
            if len(shape) != 3:
                raise ValueError(f'Expected 3D VISUAL feature for {key}, got shape {shape}')
            c, h, w = shape
            obs[key] = np.zeros((h, w, c), dtype=np.uint8)
        elif feature.type == FeatureType.STATE:
            state_shape = (len(JOINT_NAMES),) if key == 'observation.state' else shape
            obs[key] = np.zeros(state_shape, dtype=np.float32)
    return obs


def _extract_action_list(action_tensor: Any, torch_mod: Any) -> list[float]:
    if isinstance(action_tensor, torch_mod.Tensor):
        flat = action_tensor.detach().to(device='cpu', dtype=torch_mod.float64).reshape(-1).numpy()
    else:
        flat = np.asarray(action_tensor, dtype=np.float64).reshape(-1)
    if flat.shape != (len(JOINT_NAMES),):
        raise ValueError(
            f'Policy returned action of shape {flat.shape}, expected ({len(JOINT_NAMES)},)'
        )
    if not np.isfinite(flat).all():
        raise ValueError(f'Policy returned non-finite action values: {flat.tolist()}')
    return [float(v) for v in flat]


def _apply_rename_map(
    observation: dict[str, np.ndarray],
    rename_map: dict[str, str],
) -> dict[str, np.ndarray]:
    if not rename_map:
        return observation
    return {rename_map.get(k, k): v for k, v in observation.items()}


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_and_apply_init_options(
    cfg: Any,
    te_coeff: Any,
    n_action_steps: Any,
) -> None:
    """Validate and apply ``temporal_ensemble_coeff`` / ``n_action_steps`` on ``cfg``."""
    if te_coeff is not None:
        if getattr(cfg, 'type', None) != 'act':
            raise ValueError(
                f'temporal_ensemble_coeff chỉ hỗ trợ ACTPolicy, không hỗ trợ {getattr(cfg, "type", None)!r}'
            )
        if isinstance(te_coeff, bool):
            raise ValueError(f'temporal_ensemble_coeff must be a finite number >= 0, got {te_coeff!r}')
        te_val = float(te_coeff)
        if not math.isfinite(te_val) or te_val < 0.0:
            raise ValueError(f'temporal_ensemble_coeff must be finite and >= 0, got {te_coeff!r}')
        cfg.temporal_ensemble_coeff = te_val
        cfg.n_action_steps = 1
    elif n_action_steps is not None:
        if not _is_strict_int(n_action_steps):
            raise ValueError(
                f'n_action_steps must be a positive integer, got {n_action_steps!r}'
            )
        steps = int(n_action_steps)
        upper_bound = getattr(cfg, 'chunk_size', None)
        if upper_bound is None:
            horizon = getattr(cfg, 'horizon', None)
            if horizon is not None:
                upper_bound = int(horizon)
                if getattr(cfg, 'type', None) in ('diffusion', 'multi_task_dit'):
                    n_obs_steps = int(getattr(cfg, 'n_obs_steps', 1))
                    upper_bound = upper_bound - n_obs_steps + 1
                    if upper_bound < 1:
                        raise ValueError(
                            f'Invalid policy config: horizon={int(horizon)} < '
                            f'n_obs_steps={n_obs_steps} for {cfg.type!r}'
                        )
        if steps < 1 or (upper_bound is not None and steps > int(upper_bound)):
            limit_desc = f'1..{int(upper_bound)}' if upper_bound is not None else '>= 1'
            raise ValueError(
                f'n_action_steps={steps} out of valid range ({limit_desc})'
            )
        cfg.n_action_steps = steps


def _inspect_preprocessor_rename(ckpt_dir: Path) -> tuple[bool, dict[str, str]]:
    """Return ``(has_rename_processor, baked_rename_map)`` from ``policy_preprocessor.json``."""
    pre_path = Path(ckpt_dir) / 'policy_preprocessor.json'
    if not pre_path.is_file():
        return False, {}
    data = json.loads(pre_path.read_text(encoding='utf-8'))
    for step in data.get('steps', []):
        if isinstance(step, dict) and step.get('registry_name') == 'rename_observations_processor':
            cfg = step.get('config') or {}
            baked = cfg.get('rename_map') or {}
            return True, {str(k): str(v) for k, v in baked.items()}
    return False, {}


def _resolve_use_amp(cfg_type: str, requested: Any, device_type: str) -> bool:
    """Resolve AMP enablement: defaults to False for ``smolvla``/``xvla``, True for others on CUDA."""
    enabled = (cfg_type not in _NO_DEFAULT_AMP_POLICIES) if requested is None else bool(requested)
    return enabled and device_type == 'cuda'


def _decode_image_blob(meta: dict[str, Any], blob: bytes) -> tuple[str, np.ndarray]:
    """Validate strict positive H/W/C and decode a raw uint8 image blob."""
    key = str(meta['key'])
    raw_h = meta['height']
    raw_w = meta['width']
    raw_c = meta['channels']
    if not (_is_strict_int(raw_h) and _is_strict_int(raw_w) and _is_strict_int(raw_c)):
        raise ValueError(
            f'Invalid image dimension types for {key!r}: '
            f'height={raw_h!r}, width={raw_w!r}, channels={raw_c!r}'
        )
    height = int(raw_h)
    width = int(raw_w)
    channels = int(raw_c)
    if height <= 0 or width <= 0 or channels <= 0 or height * width * channels != len(blob):
        raise ValueError(
            f'Invalid image dimensions/blob size for {key!r}: '
            f'({height}, {width}, {channels}) vs {len(blob)} bytes'
        )
    return key, np.frombuffer(blob, dtype=np.uint8).reshape((height, width, channels)).copy()


def _validate_image_keys(
    actual_keys: set[str],
    expected_image_keys: list[str],
    *,
    allow_subset: bool = False,
) -> None:
    if not expected_image_keys:
        return
    expected_set = set(expected_image_keys)
    if allow_subset:
        valid = bool(actual_keys) and actual_keys.issubset(expected_set)
    else:
        valid = expected_set == actual_keys
    if not valid:
        raise ValueError(
            f'Image keys mismatch after rename_map: '
            f'expected {sorted(expected_image_keys)}, got {sorted(actual_keys)}'
        )


def main() -> int:
    # FIRST: isolate binary IPC streams before importing torch / lerobot.
    ipc_in = os.fdopen(os.dup(0), 'rb')
    ipc_out = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    # Lazy imports after stdout redirection.
    import torch
    from lerobot.common.control_utils import predict_action
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    state: dict[str, Any] = {
        'policy': None,
        'policy_type': None,
        'preprocessor': None,
        'postprocessor': None,
        'device': None,
        'use_amp': False,
        'task': '',
        'rename_map': {},
        'effective_rename_map': {},
        'has_rename_processor': False,
        'expected_image_keys': [],
        'last_empty_task_warn': 0.0,
    }

    def handle_init(req: dict[str, Any]) -> dict[str, Any]:
        ckpt = validate_checkpoint_dir(req['checkpoint'])
        cfg = PreTrainedConfig.from_pretrained(str(ckpt), local_files_only=True)
        device = _select_device(torch, req.get('device', 'cuda'))
        cfg.device = str(device)

        _validate_and_apply_init_options(
            cfg,
            req.get('temporal_ensemble_coeff'),
            req.get('n_action_steps'),
        )

        policy_cls = get_policy_class(cfg.type)
        policy = policy_cls.from_pretrained(str(ckpt), config=cfg, local_files_only=True)
        policy.to(device)
        policy.eval()
        policy.reset()

        has_rename_proc, baked_rename_map = _inspect_preprocessor_rename(ckpt)
        rename_map = {str(k): str(v) for k, v in dict(req.get('rename_map') or {}).items()}
        preprocessor_overrides: dict[str, Any] = {'device_processor': {'device': str(device)}}
        if rename_map and has_rename_proc:
            preprocessor_overrides['rename_observations_processor'] = {'rename_map': rename_map}
            effective_rename_map = dict(rename_map)
        else:
            effective_rename_map = dict(rename_map) if rename_map else dict(baked_rename_map)

        preprocessor, postprocessor = make_pre_post_processors(
            cfg,
            pretrained_path=str(ckpt),
            preprocessor_overrides=preprocessor_overrides,
            postprocessor_overrides={'device_processor': {'device': 'cpu'}},
        )

        use_amp = _resolve_use_amp(cfg.type, req.get('use_amp'), device.type)
        task = str(req.get('task', '') or '')
        if cfg.type in _LANGUAGE_POLICIES and not task.strip():
            _log(f'[worker] CẢNH BÁO: {cfg.type} chạy với --task rỗng!')

        expected_image_keys = [
            key
            for key, ft in (cfg.input_features or {}).items()
            if ft.type == FeatureType.VISUAL
        ]

        warmup_obs = _build_warmup_observation(cfg, FeatureType)
        if warmup_obs:
            # If the checkpoint has a baked-in rename processor, warmup_obs already uses
            # post-rename expected keys so avoid triggering an unwanted double rename.
            warmup_pre = preprocessor
            t0 = time.perf_counter()
            if has_rename_proc and effective_rename_map:
                # Reverse map only if needed for warmup keys; skip warmup rename mismatch safely.
                inv_map: dict[str, str] = {}
                for src, dst in effective_rename_map.items():
                    if dst in warmup_obs and dst not in inv_map:
                        inv_map[dst] = src
                warmup_obs = {inv_map.get(k, k): v for k, v in warmup_obs.items()}
            warmup_out = predict_action(
                warmup_obs,
                policy,
                device,
                warmup_pre,
                postprocessor,
                use_amp=use_amp,
                task=task or None,
            )
            warmup_ms = (time.perf_counter() - t0) * 1000.0
            _log(
                f'Loaded {cfg.type} on {device} (amp={use_amp}, '
                f'warmup={warmup_ms:.1f}ms, out_shape={tuple(warmup_out.shape)})'
            )
        policy.reset()

        state.update(
            {
                'policy': policy,
                'policy_type': cfg.type,
                'preprocessor': preprocessor,
                'postprocessor': postprocessor,
                'device': device,
                'use_amp': use_amp,
                'task': task,
                'rename_map': rename_map,
                'effective_rename_map': effective_rename_map,
                'has_rename_processor': has_rename_proc,
                'expected_image_keys': expected_image_keys,
                'last_empty_task_warn': 0.0,
            }
        )
        return {
            'ok': True,
            'policy_type': cfg.type,
            'device': str(device),
            'chunk_size': getattr(cfg, 'chunk_size', None),
            'horizon': getattr(cfg, 'horizon', None),
            'n_action_steps': getattr(cfg, 'n_action_steps', None),
            'temporal_ensemble_coeff': getattr(cfg, 'temporal_ensemble_coeff', None),
            'expected_image_keys': expected_image_keys,
        }

    def handle_predict(req: dict[str, Any], payloads: list[bytes]) -> dict[str, Any]:
        policy = state['policy']
        if policy is None:
            raise RuntimeError('Worker not initialized; call op="init" first')
        qpos = np.asarray(req['qpos'], dtype=np.float32)
        if qpos.shape != (len(JOINT_NAMES),) or not np.isfinite(qpos).all():
            raise ValueError(f'Invalid qpos in predict request: shape={qpos.shape}')

        observation: dict[str, np.ndarray] = {'observation.state': qpos}
        blobs_meta = req.get('blobs', [])
        if len(blobs_meta) != len(payloads):
            raise ValueError(
                f'Predict request blob count mismatch: {len(blobs_meta)} != {len(payloads)}'
            )
        for meta, blob in zip(blobs_meta, payloads):
            key, arr = _decode_image_blob(meta, blob)
            observation[key] = arr

        req_rename = req.get('rename_map')
        if state['has_rename_processor']:
            if req_rename is not None:
                parsed_req = {str(k): str(v) for k, v in dict(req_rename).items()}
                if parsed_req != state['rename_map']:
                    raise ValueError(
                        'Per-request rename_map override is not supported when the checkpoint '
                        'contains rename_observations_processor; pass rename_map in op="init".'
                    )
            eff_map = state['effective_rename_map']
            post_image_keys = {
                eff_map.get(k, k) for k in observation if k != 'observation.state'
            }
            _validate_image_keys(
                post_image_keys,
                state['expected_image_keys'],
                allow_subset=(state['policy_type'] in _SUBSET_IMAGE_KEY_POLICIES),
            )
        else:
            active_map = (
                state['rename_map']
                if req_rename is None
                else {str(k): str(v) for k, v in dict(req_rename).items()}
            )
            observation = _apply_rename_map(observation, active_map)
            _validate_image_keys(
                {k for k in observation if k != 'observation.state'},
                state['expected_image_keys'],
                allow_subset=(state['policy_type'] in _SUBSET_IMAGE_KEY_POLICIES),
            )

        task = req.get('task')
        active_task = state['task'] if task is None else str(task)
        if state['policy_type'] in _LANGUAGE_POLICIES and not active_task.strip():
            now = time.monotonic()
            if now - state['last_empty_task_warn'] >= 5.0:
                _log(f"[worker] CẢNH BÁO: {state['policy_type']} predict với task rỗng!")
                state['last_empty_task_warn'] = now

        t0 = time.perf_counter()
        action_tensor = predict_action(
            observation,
            policy,
            state['device'],
            state['preprocessor'],
            state['postprocessor'],
            use_amp=state['use_amp'],
            task=active_task or None,
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0
        action_list = _extract_action_list(action_tensor, torch)
        return {'ok': True, 'action': action_list, 'infer_ms': infer_ms}

    def handle_reset() -> dict[str, Any]:
        policy = state['policy']
        if policy is None:
            raise RuntimeError('Worker not initialized; call op="init" first')
        policy.reset()
        return {'ok': True}

    try:
        while True:
            frame = read_frame(ipc_in)
            if frame is None:
                break
            req, payloads = frame
            op = req.get('op')
            try:
                if op == 'init':
                    reply = handle_init(req)
                elif op == 'predict':
                    reply = handle_predict(req, payloads)
                elif op == 'reset':
                    reply = handle_reset()
                elif op == 'shutdown':
                    write_frame(ipc_out, {'ok': True})
                    break
                else:
                    reply = {'ok': False, 'error': f'ValueError: Unknown op {op!r}'}
            except Exception as exc:  # noqa: BLE001
                reply = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
            write_frame(ipc_out, reply)
    finally:
        try:
            ipc_in.close()
        except OSError:
            pass
        try:
            ipc_out.close()
        except OSError:
            pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
