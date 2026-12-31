"""URDF kinematics with XYZ and optional six-axis relative-pose teleop."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

NAMES = [f'joint{i}' for i in range(1, 7)] + ['gripper_joint1']


class Kinematics:
    def __init__(self, urdf, motors):
        self.model = pin.buildModelFromUrdf(str(urdf))
        self.data = self.model.createData()
        self.frame = self.model.getFrameId('gripper_end')
        self.last_ik_diagnostic = None
        if self.frame >= self.model.nframes:
            raise ValueError('URDF has no gripper_end')
        self.qidx, self.vidx = [], []
        root = ET.parse(urdf).getroot()
        self.lower, self.upper, self.velocity, self.tracking = [], [], [], []
        for name in NAMES:
            jid = self.model.getJointId(name)
            if jid >= self.model.njoints:
                raise ValueError(f'Missing joint {name}')
            self.qidx.append(self.model.joints[jid].idx_q)
            self.vidx.append(self.model.joints[jid].idx_v)
            limit = root.find(f"joint[@name='{name}']/limit")
            config = motors['joints'][name]
            lo = max(float(limit.get('lower')), config.get('position_min', -np.inf))
            hi = min(float(limit.get('upper')), config.get('position_max', np.inf))
            velocity = min(float(limit.get('velocity')), config['max_velocity'])
            tracking = config['max_tracking_error']
            if not np.isfinite([lo, hi, velocity, tracking]).all() or lo >= hi or min(velocity, tracking) <= 0:
                raise ValueError(f'Invalid limits for {name}')
            self.lower.append(lo); self.upper.append(hi)
            self.velocity.append(velocity); self.tracking.append(tracking)
        self.qidx = np.array(self.qidx); self.vidx = np.array(self.vidx)
        self.lower, self.upper = np.array(self.lower), np.array(self.upper)
        self.velocity, self.tracking = np.array(self.velocity), np.array(self.tracking)
        follower = self.model.getJointId('gripper_joint2')
        self.follower = self.model.joints[follower].idx_q if follower < self.model.njoints else None
        # Warm up Pinocchio/BLAS paths once at startup without dispatching to subclass solve().
        q_mid = np.clip(0.5 * (self.lower + self.upper), self.lower, self.upper)
        Kinematics.solve(self, *self.fk(q_mid), q_mid, margin=0.0)
        self.last_ik_diagnostic = None

    def _forward(self, q):
        full = pin.neutral(self.model)
        full[self.qidx] = q
        if self.follower is not None:
            full[self.follower] = q[6]
        pin.forwardKinematics(self.model, self.data, full)
        pin.updateFramePlacements(self.model, self.data)
        return full

    def fk(self, q):
        self._forward(q)
        pose = self.data.oMf[self.frame]
        return pose.translation.copy(), pose.rotation.copy()

    def solve(self, position, rotation, measured, margin=.02):
        # Starting at a hard boundary must not cause an unsolicited jump inward.
        lo = np.minimum(self.lower[:6] + margin, measured[:6])
        hi = np.maximum(self.upper[:6] - margin, measured[:6])
        q = measured.copy()
        self.last_ik_diagnostic = None
        clipped = np.zeros(6, dtype=bool)
        for iteration in range(20):
            full = self._forward(q)
            pose = self.data.oMf[self.frame]
            dp = position - pose.translation
            dr = pin.log3(rotation @ pose.rotation.T)
            if np.linalg.norm(dp) < .0005 and np.linalg.norm(dr) < .005:
                return q
            jac = pin.computeFrameJacobian(self.model, self.data, full, self.frame,
                                            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, self.vidx[:6]]
            jac = jac.copy(); jac[3:] *= .3
            error = np.r_[dp, .3 * dr]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
            dq *= min(1., .06 / max(np.max(np.abs(dq)), 1e-12))
            proposed = q[:6] + dq
            clipped |= (proposed < lo) | (proposed > hi)
            q[:6] = np.clip(proposed, lo, hi)
        # Diagnostics describe the last evaluated iterate, before the final
        # update. They do not change convergence tolerances or the IK result.
        self.last_ik_diagnostic = {
            'reason': 'IK_BOUND_CLIPPED' if np.any(clipped) else 'IK_NOT_CONVERGED',
            'evaluated_iteration': iteration + 1,
            'position_residual_m': float(np.linalg.norm(dp)),
            'orientation_residual_rad': float(np.linalg.norm(dr)),
            'weighted_jacobian_sigma_min': float(np.linalg.svd(jac, compute_uv=False)[-1]),
            'clipped_joints': [NAMES[i] for i in np.flatnonzero(clipped)],
            'bounds_rad': {NAMES[i]: [float(lo[i]), float(hi[i])]
                           for i in np.flatnonzero(clipped)},
            'target_xyz_m': np.asarray(position, float).tolist(),
        }
        return None


class TeleopPolicy:
    def __init__(self, kin, timeout=.3, feedback_timeout=.15, live=False,
                 acceleration=.5, gripper_acceleration=.03, margin=.02,
                 rotation_mode='fixed', compliant_gripper=False,
                 home_velocity=.7, home_acceleration=1.,
                 home_gripper_velocity=.06, home_gripper_acceleration=.15):
        if rotation_mode not in ('fixed', 'rpy'):
            raise ValueError('rotation_mode must be fixed or rpy')
        if min(timeout, feedback_timeout, acceleration, gripper_acceleration, margin) <= 0:
            raise ValueError('Timeouts, accelerations and soft margin must be positive')
        home_limits = (home_velocity, home_acceleration, home_gripper_velocity, home_gripper_acceleration)
        if any(
            not isinstance(v, (int, float, np.integer, np.floating)) or isinstance(v, bool)
            or not np.isfinite(v) or v <= 0
            for v in home_limits
        ):
            raise ValueError('Home velocities and accelerations must be finite and positive')
        if np.any(kin.upper[:6] - kin.lower[:6] <= 2 * margin):
            raise ValueError('Soft margin consumes joint range')
        self.kin, self.timeout, self.feedback_timeout, self.live = kin, timeout, feedback_timeout, live
        self.acceleration = np.array([acceleration] * 6 + [gripper_acceleration])
        self.home_velocity = np.array([home_velocity] * 6 + [home_gripper_velocity], dtype=float)
        self.home_acceleration = np.array([home_acceleration] * 6 + [home_gripper_acceleration], dtype=float)
        self.margin = margin
        self.rotation_mode = rotation_mode
        self.compliant_gripper = compliant_gripper
        self.hand_rotation = None
        self.measured = self.command = None
        self.speed = np.zeros(7)
        self.at = dict(feedback=-np.inf, pose=-np.inf, grip=-np.inf, trigger=-np.inf)
        self.hand = None
        self.pressed = self.trigger = self.active = False
        self.need_release = True
        self.frozen = False
        self.status = 'WAIT_FEEDBACK'
        self.home_active = self.home_holding = False
        self.home_pressed = self.home_released = False
        self.home_at = -np.inf
        self.home_gripper_hold = False
        self.home_gripper_closed = False
        self.diagnostic = None

    def feedback(self, values, now):
        q = np.asarray(values, float)
        if q.shape != (7,) or not np.isfinite(q).all() or np.any(q < self.kin.lower - 1e-8) or np.any(q > self.kin.upper + 1e-8):
            self.at['feedback'] = -np.inf
            return False
        self.measured = q.copy(); self.at['feedback'] = now
        if self.command is None:
            self.command = q.copy()
        return True

    def pose(self, values, now, quaternion=None):
        hand = np.asarray(values, float)
        if hand.shape != (3,) or not np.isfinite(hand).all():
            self.at['pose'] = -np.inf
            return False
        if self.rotation_mode == 'rpy':
            quat = np.asarray(quaternion, float)
            if quat.shape != (4,) or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-8:
                self.at['pose'] = -np.inf
                return False
            # Pinocchio/Eigen coefficient order is x,y,z,w, as in ROS.
            self.hand_rotation = pin.Quaternion(quat / np.linalg.norm(quat)).toRotationMatrix()
        self.hand = hand.copy(); self.at['pose'] = now
        return True

    def fresh(self, now):
        return (now - self.at['feedback'] <= self.feedback_timeout and
                all(now - self.at[k] <= self.timeout for k in ['pose', 'grip', 'trigger']) and
                (not self.home_active or now - self.home_at <= self.timeout))

    def input_ages(self, now):
        stamps = dict(self.at)
        if self.home_active or self.status == 'STALE_HOME_BUTTON':
            stamps['home_button'] = self.home_at
        return {key: (now - stamp if np.isfinite(stamp) else None)
                for key, stamp in stamps.items()}

    def grip(self, pressed, now):
        rising = pressed and not self.pressed
        self.pressed = bool(pressed); self.at['grip'] = now
        if pressed and self.home_active:
            self._disconnect('HOME_CANCELLED_BY_GRIP')
            return
        if not pressed:
            self.need_release = False
            if self.active:
                self._hold()
            self.active = False
        elif rising and not self.need_release and self.fresh(now):
            self.home_holding = False
            self.anchor = self.hand.copy()
            self.origin, self.rotation = self.kin.fk(self.measured)
            if self.rotation_mode == 'rpy':
                self.anchor_rotation = self.hand_rotation.copy()
            self.command[:6] = self.measured[:6]
            self.speed[:6] = 0
            self.active = True
            self.frozen = False

    def trigger_state(self, pressed, now):
        if bool(pressed) != self.trigger and not self.home_active:
            self.home_gripper_hold = False
            self.home_gripper_closed = False
        self.trigger = bool(pressed); self.at['trigger'] = now

    def home_button_state(self, pressed, now):
        rising = pressed and not self.home_pressed
        self.home_pressed = bool(pressed)
        self.home_at = now
        if not pressed:
            self.home_released = True
        if not rising or not self.home_released:
            return None
        if self.home_active:
            self._disconnect('HOME_CANCELLED_BY_A')
            return 'HOME_CANCELLED_BY_A'
        if self.pressed:
            return 'HOME_BLOCKED_RELEASE_GRIP'
        if self.need_release or self.command is None or not self.fresh(now):
            return 'HOME_BLOCKED_INPUT_NOT_READY'
        if np.any(self.kin.lower > 0) or np.any(self.kin.upper < 0):
            return 'HOME_BLOCKED_ZERO_OUTSIDE_LIMITS'
        # This named joint goal intentionally reaches zero at the URDF boundary
        # (joint2/3); it never changes calibration or widens hard limits.
        self.command[:] = self.measured
        self.speed[:] = 0
        self.active = self.home_holding = False
        self.home_active = True
        self.home_gripper_hold = False
        self.home_gripper_closed = True
        self.frozen = False
        return 'HOME_STARTED'

    def _hold(self):
        if self.measured is not None:
            self.command[:6] = self.measured[:6]
        self.speed[:6] = 0

    def _disconnect(self, reason):
        self.active = False; self.need_release = True
        if self.home_gripper_closed:
            self.home_gripper_closed = False
            self.home_gripper_hold = True
        self.home_active = self.home_holding = False
        self.home_released = False
        if not self.frozen and self.measured is not None:
            self.command[:] = self.measured
            self.speed[:] = 0
        self.frozen = True; self.status = reason

    def invalidate(self, stream):
        self.at[stream] = -np.inf
        self._disconnect('INVALID_' + stream.upper())

    def requested_pose(self):
        target = self.origin + (self.hand - self.anchor) * [-1, -1, 1]
        rotation = self.rotation
        if self.rotation_mode == 'rpy':
            axes = np.diag([-1., -1., 1.])
            delta = self.hand_rotation @ self.anchor_rotation.T
            rotation = axes @ delta @ axes.T @ self.rotation
        return target, rotation

    def tick(self, now, dt):
        self.diagnostic = None
        if self.command is None:
            self.status = 'WAIT_FEEDBACK'; return None
        if not np.isfinite(dt) or not 0 < dt <= .05:
            self.diagnostic = {'reason': 'LOOP_DELAY',
                               'period_s': float(dt) if np.isfinite(dt) else None, 'limit_s': .05}
            self._disconnect('LOOP_DELAY'); return self.command.copy()
        if self.home_active and now - self.home_at > self.timeout:
            self._disconnect('STALE_HOME_BUTTON'); return self.command.copy()
        if not self.fresh(now):
            self._disconnect('STALE_INPUT'); return self.command.copy()
        if self.need_release:
            self.status = 'RELEASE_GRIP_TO_ARM'; return self.command.copy()
        self.frozen = False
        if self.live and np.any(np.abs(self.command - self.measured) > .5 * self.kin.tracking):
            # Capture BEFORE _disconnect replaces the requested hold positions.
            error = self.command - self.measured
            violated = np.flatnonzero(np.abs(error) > .5 * self.kin.tracking)
            self.diagnostic = {
                'reason': 'TRACKING_GUARD',
                'comparison': 'node_command_minus_reported_encoder_before_controller_limiter',
                'joints': [{'joint': NAMES[i], 'unit': 'rad' if i < 6 else 'm_per_finger',
                            'node_command': float(self.command[i]),
                            'reported_encoder': float(self.measured[i]),
                            'signed_error': float(error[i]),
                            'guard_threshold': float(.5 * self.kin.tracking[i]),
                            'driver_tracking_threshold': float(self.kin.tracking[i])}
                           for i in violated],
            }
            self._disconnect('TRACKING_GUARD'); return self.command.copy()
        desired = self.command.copy()
        self.status = 'HOLD'
        if self.home_active or self.home_holding:
            desired[:6] = 0.
            self.status = 'HOME_MOVING' if self.home_active else 'HOME_REACHED'
        elif self.active:
            target, target_rotation = self.requested_pose()
            solved = self.kin.solve(target, target_rotation, self.command, self.margin)
            if solved is None:
                # Preserve the full-goal failure; fallback solve() calls can
                # succeed or fail for another reason and overwrite its record.
                self.diagnostic = dict(self.kin.last_ik_diagnostic)
                self.diagnostic['accepted_fraction'] = 0.
                self.status = 'SOFT_LIMIT_OR_IK'
                base, base_rotation = self.kin.fk(self.command)
                for fraction in [.5, .25, .125, .0625]:
                    if self.kin.last_ik_diagnostic['reason'] == 'IK_BACKEND_ERROR':
                        break
                    partial_rotation = self.rotation
                    if self.rotation_mode == 'rpy':
                        partial_rotation = pin.exp3(fraction * pin.log3(target_rotation @ base_rotation.T)) @ base_rotation
                    solved = self.kin.solve(base + fraction * (target - base), partial_rotation,
                                            self.command, self.margin)
                    if solved is not None:
                        self.diagnostic['accepted_fraction'] = fraction
                        break
                if solved is None and self.kin.last_ik_diagnostic['reason'] == 'IK_BACKEND_ERROR':
                    self.diagnostic = dict(self.kin.last_ik_diagnostic)
                    self._disconnect('IK_BACKEND_ERROR')
                    return self.command.copy()
                self.diagnostic['response'] = ('partial_target' if solved is not None
                                               else 'hold_previous_target')
            else:
                self.status = 'TELEOP_6D' if self.rotation_mode == 'rpy' else 'TELEOP_XYZ'
            if solved is not None:
                desired[:6] = solved[:6]
            if self.status == 'SOFT_LIMIT_OR_IK':
                self.origin, accepted_rotation = self.kin.fk(desired)
                self.anchor = self.hand.copy()
                if self.rotation_mode == 'rpy':
                    self.rotation = accepted_rotation
                    self.anchor_rotation = self.hand_rotation.copy()
        if self.home_gripper_closed:
            desired[6] = 0.
        elif not self.home_gripper_hold:
            desired[6] = min(.04, self.kin.upper[6]) if self.trigger else self.kin.lower[6]
        if self.compliant_gripper:
            # Limit the lead of the position request while the torque-limited
            # gripper catches up or is blocked by an object.
            lead = .25 * self.kin.tracking[6]
            measured = self.measured[6]
            desired[6] = np.clip(desired[6], measured - lead, measured + lead)
        # Braking-distance speed envelope plus acceleration and hard position bounds.
        step_velocity = np.minimum(self.kin.velocity, self.home_velocity) if self.home_active else self.kin.velocity
        step_accel = np.minimum(self.acceleration, self.home_acceleration) if self.home_active else self.acceleration
        delta = desired - self.command
        limit_speed = np.minimum(step_velocity, np.sqrt(2 * step_accel * np.abs(delta)))
        wanted = np.sign(delta) * np.minimum(np.abs(delta) / dt, limit_speed)
        speed = np.clip(wanted, self.speed - step_accel * dt, self.speed + step_accel * dt)
        next_q = self.command + speed * dt
        crossed = (desired - self.command) * (desired - next_q) <= 0
        next_q[crossed] = desired[crossed]
        speed[crossed] = 0
        self.command = np.clip(next_q, self.kin.lower, self.kin.upper)
        self.speed = speed
        if self.home_active and np.max(np.abs(self.command)) < 1e-6:
            if not self.live or (np.max(np.abs(self.measured[:6])) < .005 and abs(self.measured[6]) < .0005):
                self.home_active = False
                self.home_holding = True
                self.status = 'HOME_REACHED'
        return self.command.copy()
