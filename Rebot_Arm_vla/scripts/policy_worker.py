#!/usr/bin/env python3
"""Isolated LeRobot inference worker communicating over framed binary stdio IPC.

This script runs inside the LeRobot conda Python environment (e.g.
``~/miniforge3/envs/lerobot/bin/python``). Standard output (fd 1) is duplicated
for binary IPC and redirected to stderr (fd 2) before importing ``torch`` or
``lerobot`` so stray library output can never corrupt the framing protocol.
"""

from __future__ import annotations

from contextlib import nullcontext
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
_GUIDED_RTC_POLICIES = frozenset({'smolvla'})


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


def _validate_and_apply_rtc_options(
    cfg: Any,
    rtc_enabled: Any,
    rtc_execution_horizon: Any,
    rtc_max_guidance_weight: Any,
    te_coeff: Any,
) -> tuple[bool, bool]:
    """Validate RTC settings and return ``(rtc_enabled, rtc_guided)``."""
    if not rtc_enabled:
        return False, False
    if te_coeff is not None:
        raise ValueError('rtc_enabled không thể dùng cùng temporal_ensemble_coeff')
    if not _is_strict_int(rtc_execution_horizon) or int(rtc_execution_horizon) < 1:
        raise ValueError(
            f'rtc_execution_horizon must be a positive integer, got {rtc_execution_horizon!r}'
        )
    if isinstance(rtc_max_guidance_weight, bool):
        raise ValueError(
            f'rtc_max_guidance_weight must be finite and > 0, got {rtc_max_guidance_weight!r}'
        )
    guidance_w = float(rtc_max_guidance_weight)
    if not math.isfinite(guidance_w) or guidance_w <= 0.0:
        raise ValueError(
            f'rtc_max_guidance_weight must be finite and > 0, got {rtc_max_guidance_weight!r}'
        )
    return True, (getattr(cfg, 'type', None) in _GUIDED_RTC_POLICIES)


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
    from lerobot.common.control_utils import (
        policy_output_to_transition,
        predict_action,
        prepare_observation_for_inference,
        transition_to_policy_action,
    )
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.policies.utils import populate_queues
    from lerobot.utils.constants import ACTION, OBS_IMAGES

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
        'rtc_enabled': False,
        'rtc_guided': False,
        'rtc_execution_horizon': 10,
        'n_obs_steps': 1,
        'next_chunk_id': 1,
        'last_raw_chunk_id': None,
        'last_raw_chunk': None,
    }

    def _build_observation(
        qpos_raw: Any,
        blobs_meta: list[dict[str, Any]],
        payloads: list[bytes],
        req_rename: Any,
    ) -> dict[str, np.ndarray]:
        qpos = np.asarray(qpos_raw, dtype=np.float32)
        if qpos.shape != (len(JOINT_NAMES),) or not np.isfinite(qpos).all():
            raise ValueError(f'Invalid qpos in request: shape={qpos.shape}')
        if len(blobs_meta) != len(payloads):
            raise ValueError(
                f'Request blob count mismatch: {len(blobs_meta)} != {len(payloads)}'
            )

        observation: dict[str, np.ndarray] = {'observation.state': qpos}
        for meta, blob in zip(blobs_meta, payloads):
            key, arr = _decode_image_blob(meta, blob)
            observation[key] = arr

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
        return observation

    def _resolve_active_task(req: dict[str, Any]) -> str:
        task = req.get('task')
        active_task = state['task'] if task is None else str(task)
        if state['policy_type'] in _LANGUAGE_POLICIES and not active_task.strip():
            now = time.monotonic()
            if now - state['last_empty_task_warn'] >= 5.0:
                _log(f"[worker] CẢNH BÁO: {state['policy_type']} predict với task rỗng!")
                state['last_empty_task_warn'] = now
        return active_task

    def handle_init(req: dict[str, Any]) -> dict[str, Any]:
        ckpt = validate_checkpoint_dir(req['checkpoint'])
        cfg = PreTrainedConfig.from_pretrained(str(ckpt), local_files_only=True)
        device = _select_device(torch, req.get('device', 'cuda'))
        cfg.device = str(device)

        te_coeff = req.get('temporal_ensemble_coeff')
        _validate_and_apply_init_options(
            cfg,
            te_coeff,
            req.get('n_action_steps'),
        )
        rtc_exec_horizon = req.get('rtc_execution_horizon', 10)
        rtc_max_guidance = req.get('rtc_max_guidance_weight', 10.0)
        rtc_enabled, rtc_guided = _validate_and_apply_rtc_options(
            cfg,
            bool(req.get('rtc_enabled', False)),
            rtc_exec_horizon,
            rtc_max_guidance,
            te_coeff,
        )
        if rtc_guided:
            cfg.rtc_config = RTCConfig(
                enabled=True,
                mode='guided',
                execution_horizon=int(rtc_exec_horizon),
                max_guidance_weight=float(rtc_max_guidance),
            )

        policy_cls = get_policy_class(cfg.type)
        policy = policy_cls.from_pretrained(str(ckpt), config=cfg, local_files_only=True)
        if rtc_guided and getattr(policy, 'rtc_processor', None) is None and hasattr(policy, 'init_rtc_processor'):
            policy.init_rtc_processor()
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
            if rtc_guided:
                with (
                    torch.no_grad(),
                    torch.autocast(device_type=device.type)
                    if device.type == 'cuda' and use_amp
                    else nullcontext(),
                ):
                    prepared = prepare_observation_for_inference(
                        dict(warmup_obs), device, task or None, None
                    )
                    batch = warmup_pre(prepared)
                    if ACTION in batch:
                        batch = dict(batch)
                        batch.pop(ACTION)
                    raw_chunk = policy.predict_action_chunk(batch)
                    raw_2d = raw_chunk[0].detach() if raw_chunk.ndim == 3 else raw_chunk.detach()
                    warmup_out = postprocessor(
                        transition_to_policy_action(policy_output_to_transition(raw_2d[:1]))
                    )
            else:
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
                f'Loaded {cfg.type} on {device} (amp={use_amp}, rtc={rtc_enabled}, '
                f'rtc_guided={rtc_guided}, warmup={warmup_ms:.1f}ms, out_shape={tuple(warmup_out.shape)})'
            )
        policy.reset()

        n_obs_steps = int(getattr(cfg, 'n_obs_steps', 1) or 1)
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
                'rtc_enabled': rtc_enabled,
                'rtc_guided': rtc_guided,
                'rtc_execution_horizon': int(rtc_exec_horizon),
                'n_obs_steps': n_obs_steps,
                'next_chunk_id': 1,
                'last_raw_chunk_id': None,
                'last_raw_chunk': None,
            }
        )
        return {
            'ok': True,
            'policy_type': cfg.type,
            'device': str(device),
            'chunk_size': getattr(cfg, 'chunk_size', None),
            'horizon': getattr(cfg, 'horizon', None),
            'n_action_steps': getattr(cfg, 'n_action_steps', None),
            'n_obs_steps': n_obs_steps,
            'temporal_ensemble_coeff': getattr(cfg, 'temporal_ensemble_coeff', None),
            'rtc_enabled': rtc_enabled,
            'rtc_guided': rtc_guided,
            'expected_image_keys': expected_image_keys,
        }

    def handle_predict(req: dict[str, Any], payloads: list[bytes]) -> dict[str, Any]:
        policy = state['policy']
        if policy is None:
            raise RuntimeError('Worker not initialized; call op="init" first')
        if state['rtc_guided']:
            raise ValueError('Guided RTC mode requires op="predict_chunk" instead of op="predict".')
        observation = _build_observation(
            req['qpos'], req.get('blobs', []), payloads, req.get('rename_map')
        )
        active_task = _resolve_active_task(req)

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

    def handle_predict_chunk(req: dict[str, Any], payloads: list[bytes]) -> dict[str, Any]:
        policy = state['policy']
        if policy is None:
            raise RuntimeError('Worker not initialized; call op="init" first')

        blobs_meta = req.get('blobs', [])
        req_rename = req.get('rename_map')
        frames_meta = req.get('frames')
        observations: list[dict[str, np.ndarray]] = []
        if frames_meta is not None:
            if not isinstance(frames_meta, list) or len(frames_meta) < 1:
                raise ValueError('frames must be a non-empty list in predict_chunk request')
            offset = 0
            for idx, frame in enumerate(frames_meta):
                if not isinstance(frame, dict):
                    raise ValueError(f'frames[{idx}] must be a dict')
                blob_count = int(frame.get('blob_count', 0))
                if blob_count < 0 or offset + blob_count > len(blobs_meta):
                    raise ValueError(f'frames[{idx}] has invalid blob_count={blob_count}')
                observations.append(
                    _build_observation(
                        frame['qpos'],
                        blobs_meta[offset : offset + blob_count],
                        payloads[offset : offset + blob_count],
                        req_rename,
                    )
                )
                offset += blob_count
            if offset != len(blobs_meta) or offset != len(payloads):
                raise ValueError(
                    f'frames blob count sum {offset} != total blobs {len(blobs_meta)}/{len(payloads)}'
                )
        else:
            observations.append(_build_observation(req['qpos'], blobs_meta, payloads, req_rename))

        active_task = _resolve_active_task(req)
        device = state['device']
        preprocessor = state['preprocessor']
        postprocessor = state['postprocessor']
        policy_type = state['policy_type']
        rtc_guided_used = False

        t0 = time.perf_counter()
        # Use torch.no_grad() (NOT torch.inference_mode()) so SmolVLA RTCProcessor
        # can run torch.enable_grad() + torch.autograd.grad() internally.
        with (
            torch.no_grad(),
            torch.autocast(device_type=device.type)
            if device.type == 'cuda' and state['use_amp']
            else nullcontext(),
        ):
            batches: list[dict[str, Any]] = []
            for obs in observations:
                prepared = prepare_observation_for_inference(
                    dict(obs), device, active_task or None, None
                )
                batch = preprocessor(prepared)
                if ACTION in batch:
                    batch = dict(batch)
                    batch.pop(ACTION)
                batches.append(batch)

            if policy_type == 'smolvla':
                last_batch = batches[-1]
                rtc_kwargs: dict[str, Any] = {}
                if state['rtc_guided']:
                    prev_id = req.get('prev_chunk_id')
                    prev_idx = int(req.get('prev_chunk_index', 0) or 0)
                    prev_raw = state['last_raw_chunk']
                    if (
                        prev_id is not None
                        and prev_id == state['last_raw_chunk_id']
                        and prev_raw is not None
                        and 0 <= prev_idx < int(prev_raw.shape[0])
                    ):
                        leftover = prev_raw[prev_idx:]
                        inf_delay = int(req.get('inference_delay', 0) or 0)
                        inf_delay = max(0, min(inf_delay, int(leftover.shape[0])))
                        exec_h = int(
                            req.get('execution_horizon', state['rtc_execution_horizon'])
                            or state['rtc_execution_horizon']
                        )
                        rtc_kwargs = {
                            'prev_chunk_left_over': leftover,
                            'inference_delay': inf_delay,
                            'execution_horizon': exec_h,
                        }
                        rtc_guided_used = True
                raw_chunk = policy.predict_action_chunk(last_batch, **rtc_kwargs)
            elif policy_type in ('diffusion', 'multi_task_dit'):
                policy.reset()
                last_batch = batches[-1]
                for batch in batches:
                    if policy_type == 'diffusion':
                        if getattr(policy.config, 'image_features', None):
                            batch = dict(batch)
                            batch[OBS_IMAGES] = torch.stack(
                                [batch[k] for k in policy.config.image_features], dim=-4
                            )
                    elif hasattr(policy, '_prepare_batch'):
                        batch = policy._prepare_batch(batch)
                    policy._queues = populate_queues(
                        policy._queues, batch, exclude_keys=[ACTION]
                    )
                    last_batch = batch
                raw_chunk = policy.predict_action_chunk(last_batch)
            else:
                raw_chunk = policy.predict_action_chunk(batches[-1])

            if raw_chunk.ndim == 3:
                raw_2d = raw_chunk[0].detach()
            elif raw_chunk.ndim == 2:
                raw_2d = raw_chunk.detach()
            else:
                raise ValueError(f'Unexpected chunk shape from {policy_type}: {tuple(raw_chunk.shape)}')

            n_act = min(
                int(getattr(policy.config, 'n_action_steps', raw_2d.shape[0]) or raw_2d.shape[0]),
                int(raw_2d.shape[0]),
            )
            if n_act < 1:
                raise ValueError(f'Empty action chunk returned by {policy_type}: {tuple(raw_2d.shape)}')

            actions_out: list[list[float]] = []
            for idx in range(n_act):
                step_action = transition_to_policy_action(
                    policy_output_to_transition(raw_2d[idx : idx + 1])
                )
                post_action = postprocessor(step_action)
                actions_out.append(_extract_action_list(post_action, torch))

        infer_ms = (time.perf_counter() - t0) * 1000.0
        chunk_id = int(state['next_chunk_id'])
        state['next_chunk_id'] = chunk_id + 1
        if state['rtc_guided']:
            state['last_raw_chunk_id'] = chunk_id
            state['last_raw_chunk'] = raw_2d.detach().clone()
        return {
            'ok': True,
            'chunk_id': chunk_id,
            'actions': actions_out,
            'infer_ms': infer_ms,
            'rtc_guided': rtc_guided_used,
        }

    def handle_reset() -> dict[str, Any]:
        policy = state['policy']
        if policy is None:
            raise RuntimeError('Worker not initialized; call op="init" first')
        policy.reset()
        state['last_raw_chunk_id'] = None
        state['last_raw_chunk'] = None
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
                elif op == 'predict_chunk':
                    reply = handle_predict_chunk(req, payloads)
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
