"""Keep ROS Humble and FRAX in separate Python environments."""

import json
import os
from pathlib import Path
import select
import subprocess
import time

import numpy as np
import pinocchio as pin

from teleop_core import Kinematics, NAMES


class FraxKinematics(Kinematics):
    def __init__(self, urdf, motors, python):
        super().__init__(urdf, motors)
        self._forward(np.zeros(7))
        last_joint = self.model.getJointId(NAMES[5])
        offset = (self.data.oMi[last_joint].inverse() * self.data.oMf[self.frame]).homogeneous
        worker = Path(__file__).with_name('frax_ik_worker.py')
        env = dict(os.environ, JAX_PLATFORMS='cpu', JAX_ENABLE_X64='1', OPENBLAS_NUM_THREADS='1',
                   XLA_FLAGS='--xla_cpu_multi_thread_eigen=false '
                             '--xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_MEMORY_OPTIMIZED')
        self.process = subprocess.Popen([str(Path(python).expanduser()), '-I', str(worker)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                                        start_new_session=True)
        self.pending = bytearray()
        self.worker_error = None
        try:
            ready = self.exchange({'urdf': str(urdf), 'joints': NAMES[:6], 'ee_offset': offset.tolist(),
                                   'warm_q': ((self.lower[:6] + self.upper[:6]) * 0.5).tolist(),
                                   'lower': self.lower[:6].tolist(), 'upper': self.upper[:6].tolist()}, 45)
            if ready != {'ready': True}:
                raise ValueError('Invalid FRAX startup response')
        except BaseException:
            self.close()
            raise

    def exchange(self, request, timeout):
        stdout = self.process.stdout.fileno()
        self.process.stdin.write((json.dumps(request, allow_nan=False) + '\n').encode())
        self.process.stdin.flush()
        deadline = time.monotonic() + timeout
        while b'\n' not in self.pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([stdout], [], [], remaining)[0]:
                raise TimeoutError(f'FRAX reply exceeded {timeout:g} s')
            chunk = os.read(stdout, 4096)
            if not chunk:
                raise OSError('FRAX worker exited')
            self.pending.extend(chunk)
            if len(self.pending) > 4096:
                raise ValueError('FRAX reply too large')
        line, _, self.pending = self.pending.partition(b'\n')
        return json.loads(line)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()

    def solve(self, position, rotation, measured, margin=.02):
        self.last_ik_diagnostic = None
        lower = np.minimum(self.lower[:6] + margin, measured[:6])
        upper = np.maximum(self.upper[:6] - margin, measured[:6])
        if self.worker_error is None:
            try:
                result = self.exchange({'ee_pos': position.tolist(), 'ee_rmat': rotation.tolist(),
                                        'measured': measured[:6].tolist(),
                                        'lower': lower.tolist(), 'upper': upper.tolist()}, 0.015)
                arm = np.asarray(result['q'], dtype=float)
                iterations = int(result['iterations'])
                qp_ok = result['qp_ok']
                if (arm.shape != (6,) or not np.isfinite(arm).all() or
                        np.any(arm < lower - 1e-9) or np.any(arm > upper + 1e-9) or
                        type(qp_ok) is not bool or not 0 <= iterations <= 20):
                    raise ValueError('Invalid FRAX IK result')
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.worker_error = str(error)

        if self.worker_error is not None:
            self.last_ik_diagnostic = {'reason': 'IK_BACKEND_ERROR', 'backend': 'frax',
                                       'detail': self.worker_error}
            return None

        q = measured.copy()
        q[:6] = np.clip(arm, lower, upper)
        actual_position, actual_rotation = self.fk(q)
        position_error = float(np.linalg.norm(position - actual_position))
        rotation_error = float(np.linalg.norm(pin.log3(rotation @ actual_rotation.T)))
        if qp_ok and position_error < .0005 and rotation_error < .005:
            return q

        near_limit = np.flatnonzero((np.abs(arm - lower) <= 1e-6) | (np.abs(arm - upper) <= 1e-6))
        self.last_ik_diagnostic = {
            'reason': 'IK_BOUND_CLIPPED' if len(near_limit) else 'IK_NOT_CONVERGED', 'backend': 'frax',
            'evaluated_iteration': iterations, 'qp_converged': qp_ok,
            'position_residual_m': position_error, 'orientation_residual_rad': rotation_error,
            'clipped_joints': [NAMES[i] for i in near_limit], 'target_xyz_m': position.tolist(),
        }
        return None
