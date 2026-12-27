#!/usr/bin/env python3
"""Inspect and optionally play back a recorded B601-RS HDF5 episode."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import h5py
import numpy as np

from episode_io import inspect_hdf5


def print_report(report: dict) -> None:
    attrs = report['attrs']
    print(f"File       : {report['path']} ({report['size_mb']:.2f} MB)")
    print(
        f"Task       : {attrs.get('task', '')} | teleop={attrs.get('teleop_mode', '')} | "
        f"frames={report['num_frames']} | duration={report['duration_s']:.2f}s"
    )
    print(f"Instruction: {attrs.get('language_instruction', '')}")
    print(
        f"FPS        : target={attrs.get('fps', 0):.1f} | actual={attrs.get('actual_fps', 0):.1f} | "
        f"max_skew={attrs.get('max_sync_skew_ms', 0):.1f} ms | dropped={attrs.get('dropped_ticks', 0)}"
    )
    print(
        f"Shapes     : qpos={report['qpos_shape']} qvel={report['qvel_shape']} "
        f"action={report['action_shape']} finite={not report['has_non_finite']}"
    )
    if report['hold_ratio']:
        hr = report['hold_ratio']
        print(f"Hold ratio : arm={hr['arm'] * 100:.1f}% | gripper={hr['gripper'] * 100:.1f}%")
    if report['action_qpos_diff_max']:
        diffs = ', '.join(f'{v:.3f}' for v in report['action_qpos_diff_max'])
        print(f"Max |a-q|  : [{diffs}]")
    for name, stats in report['camera_stats'].items():
        print(
            f"Camera {name:<10}: shape={stats['shape']} dtype={stats['dtype']} "
            f"brightness={stats['mean_brightness']:.1f} frozen={stats['frozen_ratio'] * 100:.1f}%"
        )
    for name, stats in report['tactile_stats'].items():
        print(
            f"Tactile {name:<9}: shape={stats['shape']} dtype={stats['dtype']} "
            f"brightness={stats['mean_brightness']:.1f} frozen={stats['frozen_ratio'] * 100:.1f}%"
        )
    if report['num_backgrounds']:
        print(f"Backgrounds: {report['num_backgrounds']} ảnh nền tactile")
    if report['issues']:
        print('CẢNH BÁO:')
        for issue in report['issues']:
            print(f'  - {issue}')
    else:
        print('Trạng thái : OK (không phát hiện lỗi).')


def play_episode(path: Path, fps: float) -> None:
    import cv2

    with h5py.File(path, 'r') as root:
        cam_names = sorted(root['observations/images'].keys()) if 'observations/images' in root else []
        tac_names = (
            sorted(k for k in root['observations/tactile'].keys() if not k.startswith('bg_'))
            if 'observations/tactile' in root
            else []
        )
        if not cam_names and not tac_names:
            print('Episode không có dữ liệu ảnh để phát.')
            return
        total = int(root['action'].shape[0])
        timestamps = np.asarray(root['timestamps'])
        qpos = np.asarray(root['observations/qpos'])
        action = np.asarray(root['action'])
        print('Phím xem: Space = tạm dừng/tiếp tục | q / Esc = thoát')
        idx = 0
        paused = False
        delay_ms = max(1, int(round(1000.0 / max(fps, 1.0))))
        while idx < total:
            tiles = []
            for name in cam_names:
                rgb = np.asarray(root['observations/images'][name][idx])
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.putText(bgr, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                tiles.append(bgr)
            for name in tac_names:
                rgb = np.asarray(root['observations/tactile'][name][idx])
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if tiles:
                    target_h = tiles[0].shape[0]
                    scale = target_h / bgr.shape[0]
                    bgr = cv2.resize(bgr, (max(1, int(bgr.shape[1] * scale)), target_h))
                cv2.putText(bgr, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                tiles.append(bgr)
            canvas = np.hstack(tiles)
            cv2.putText(
                canvas,
                f'#{idx}/{total - 1} t={timestamps[idx]:.2f}s g_q={qpos[idx, 6]:.4f} g_a={action[idx, 6]:.4f}',
                (8, canvas.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            cv2.imshow(f'B601 Episode: {path.name}', canvas)
            started = time.monotonic()
            key = cv2.waitKey(delay_ms if not paused else 50) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord(' '):
                paused = not paused
            if not paused:
                idx += 1
            else:
                _ = started
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path, help='Đường dẫn tới file episode_XXXX.hdf5')
    parser.add_argument('--play', action='store_true', help='Phát lại video episode bằng OpenCV.')
    parser.add_argument('--fps', type=float, default=0.0, help='Tốc độ phát lại (mặc định dùng FPS ghi).')
    args = parser.parse_args()
    path = args.episode.expanduser()
    report = inspect_hdf5(path)
    print_report(report)
    if args.play:
        fps = args.fps or float(report['attrs'].get('fps', 20.0)) or 20.0
        play_episode(path, fps)
    return 1 if report['issues'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
