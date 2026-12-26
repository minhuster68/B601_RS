"""Solve Quest Cartesian targets in the separate FRAX/JAX Python environment."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np
from frax import Manipulator
from frax.ik import DiffIKSolver, EETask, InequalityConstraint


class IKStepLimits(InequalityConstraint):
    """Bound the numerical IK step and use the current clutch's soft limits."""

    def __init__(self, robot):
        self.robot = robot
        self.num_rows = 2 * robot.nv
        self.penalty = 1e6
        self.matrix = np.vstack((np.eye(robot.nv), -np.eye(robot.nv)))

    def rows(self, q, ref):
        return self.matrix, jnp.minimum(
            0.06, jnp.concatenate((ref['upper'] - q, q - ref['lower'])))


def build_solver(config):
    urdf = ET.parse(config['urdf'])
    for joint in urdf.findall('joint'):
        if joint.get('name') in {'gripper_joint1', 'gripper_joint2'}:
            joint.set('type', 'fixed')
            mimic = joint.find('mimic')
            if mimic is not None:
                joint.remove(mimic)

    with TemporaryDirectory(prefix='b601-frax-urdf-') as directory:
        path = Path(directory) / 'arm.urdf'
        urdf.write(path, encoding='utf-8')
        robot = Manipulator(str(path), joint_ordering=config['joints'], ee_offset=config['ee_offset'])

    solver = DiffIKSolver(robot, [EETask(robot, weight_rot=0.3)], [IKStepLimits(robot)],
                          regularization=1e-4)

    @jax.jit
    def solve(measured, ref):
        def pose_ok(q):
            pose = robot.ee_transform(q)
            error_m = jnp.linalg.norm(pose[:3, 3] - ref['ee_pos'])
            trace = jnp.trace(pose[:3, :3].T @ ref['ee_rmat'])
            return (error_m < 0.0005) & (trace > 1 + 2 * np.cos(0.005))

        def should_step(carry):
            iteration, state, qp_ok = carry
            return (iteration < 20) & qp_ok & ~pose_ok(state.q)

        def step(carry):
            iteration, state, _ = carry
            state, _, info = solver.step(state, ref, 1.0)
            q = jnp.clip(state.q, ref['lower'], ref['upper'])
            qp_ok = jnp.asarray(info.qp_converged, dtype=bool) & jnp.all(jnp.isfinite(state.q))
            return iteration + 1, state._replace(q=q), qp_ok

        iterations, state, qp_ok = jax.lax.while_loop(should_step, step, (0, solver.init(measured), True))
        return state.q, iterations, qp_ok

    measured = jnp.asarray(config['warm_q'], dtype=jnp.float64)
    pose = robot.ee_transform(measured)
    # Exercise the QP as well as the compiled loop before starting ROS teleop.
    ref = {'ee_pos': pose[:3, 3] + jnp.array([0.01, 0.0, 0.0]), 'ee_rmat': pose[:3, :3],
           'lower': jnp.asarray(config['lower'], dtype=jnp.float64),
           'upper': jnp.asarray(config['upper'], dtype=jnp.float64)}
    jax.block_until_ready(solve(measured, ref))
    return solve


def main():
    solve = build_solver(json.loads(sys.stdin.readline()))
    print(json.dumps({'ready': True}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        measured = jnp.asarray(request.pop('measured'), dtype=jnp.float64)
        ref = {key: jnp.asarray(value, dtype=jnp.float64) for key, value in request.items()}
        q, iterations, qp_ok = solve(measured, ref)
        print(json.dumps({'q': np.asarray(q).tolist(), 'iterations': int(iterations),
                          'qp_ok': bool(qp_ok)}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
