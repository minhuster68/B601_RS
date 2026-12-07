"""Damped pose IK and torque control for the bundled B601-RS scene."""
import mujoco
import numpy as np


class ArmSimulation:
    def __init__(self, model, data, tcp):
        self.model, self.data, self.tcp = model, data, tcp
        self.work = mujoco.MjData(model)
        joints = [model.joint(f'joint{i}') for i in range(1, 8)]
        self.qadr = np.array([int(j.qposadr[0]) for j in joints])
        self.dadr = np.array([int(j.dofadr[0]) for j in joints])
        self.act = np.array([model.actuator(f'joint{i}_motor').id for i in range(1, 8)])
        self.limits = np.array([j.range.copy() for j in joints])
        # Command limits only; physical joint ranges and feedback stay unchanged.
        self.soft_limits = self.limits[:6].copy()
        self.soft_limits[:, 0] += .02
        self.soft_limits[:, 1] -= .02
        data.qpos[self.qadr[:6]] = [0, 1., 1.2, 0, 0, 0]
        mujoco.mj_forward(model, data)
        self.goal = data.qpos[self.qadr].copy()
        self.gripper_target = self.goal[6]
        self.mass = np.zeros((model.nv, model.nv))
        self.kp = np.array([400, 400, 400, 2500, 10000, 10000, 2000])
        self.kd = np.array([40, 40, 40, 100, 200, 200, 80])

    def solve(self, position, quat):
        m, w = self.model, self.work
        w.qpos[:] = self.data.qpos
        w.qpos[self.qadr[:6]] = np.clip(self.goal[:6], self.soft_limits[:, 0], self.soft_limits[:, 1])
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, quat)
        rot = rot.reshape(3, 3)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(60):
            mujoco.mj_kinematics(m, w)
            mujoco.mj_comPos(m, w)
            current = w.site_xmat[self.tcp].reshape(3, 3)
            # World-frame rotation vector; no orientation from the controller.
            delta_rot = rot @ current.T
            dq = np.empty(4)
            mujoco.mju_mat2Quat(dq, delta_rot.ravel())
            dr = np.empty(3)
            mujoco.mju_quat2Vel(dr, dq, 1.)
            dp = position - w.site_xpos[self.tcp]
            if np.linalg.norm(dp) < .0005 and np.linalg.norm(dr) < .005:
                self.goal[:6] = w.qpos[self.qadr[:6]]
                return True
            mujoco.mj_jacSite(m, w, jp, jr, self.tcp)
            jac = np.vstack([jp[:, self.dadr[:6]], .3 * jr[:, self.dadr[:6]]])
            err = np.r_[dp, .3 * dr]
            step = jac.T @ np.linalg.solve(jac @ jac.T + .0001 * np.eye(6), err)
            step *= min(1., .1 / max(np.max(np.abs(step)), 1e-12))
            w.qpos[self.qadr[:6]] = np.clip(w.qpos[self.qadr[:6]] + step,
                                          self.soft_limits[:, 0], self.soft_limits[:, 1])
        # Unreachable goals leave the last valid joint target unchanged.
        return False

    def goal_pose(self):
        self.work.qpos[:] = self.data.qpos
        self.work.qpos[self.qadr[:6]] = self.goal[:6]
        mujoco.mj_kinematics(self.model, self.work)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self.work.site_xmat[self.tcp])
        return self.work.site_xpos[self.tcp].copy(), quat

    def teleop_solve(self, position, quat):
        """Accept reachable progress toward a goal, preserving orientation path."""
        if self.solve(position, quat):
            return True
        start, start_quat = self.goal_pose()
        saved = self.goal.copy()
        # Backtrack rather than jump to a remote IK branch at an unreachable goal.
        for fraction in [.5, .25, .125, .0625, .03125]:
            candidate = quat.copy()
            if np.dot(start_quat, candidate) < 0:
                candidate = -candidate
            candidate = (1 - fraction) * start_quat + fraction * candidate
            candidate /= np.linalg.norm(candidate)
            if self.solve(start + fraction * (position - start), candidate):
                return False
            self.goal[:] = saved
        return False

    def hold(self):
        self.goal[:6] = self.data.qpos[self.qadr[:6]]

    def gripper(self, closed):
        self.gripper_target = self.limits[6, 0] if closed else min(.04, self.limits[6, 1])

    def hold_gripper(self):
        self.gripper_target = self.data.qpos[self.qadr[6]]
        self.goal[6] = self.gripper_target

    def step(self, count=10):
        m, d = self.model, self.data
        for _ in range(count):
            step = .02 * m.opt.timestep  # metres per finger, per physics step
            self.goal[6] += np.clip(self.gripper_target - self.goal[6], -step, step)
            mujoco.mj_fullM(m, d, self.mass)
            accel = np.zeros(m.nv)
            accel[self.dadr] = (self.kp * (self.goal - d.qpos[self.qadr])
                               - self.kd * d.qvel[self.dadr])
            torque = (self.mass @ accel + d.qfrc_bias - d.qfrc_passive)[self.dadr]
            # joint7 drives two fingers through equality constraints. Its own
            # inertia excludes their constrained load, so use force PD here.
            torque[6] = (2000 * (self.goal[6] - d.qpos[self.qadr[6]])
                         - 40 * d.qvel[self.dadr[6]] + d.qfrc_bias[self.dadr[6]])
            d.ctrl[self.act] = np.clip(torque, m.actuator_ctrlrange[self.act, 0],
                                      m.actuator_ctrlrange[self.act, 1])
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
