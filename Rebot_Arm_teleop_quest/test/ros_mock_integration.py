#!/usr/bin/env python3
"""ROS integration in isolated domains with mock hardware only; no SocketCAN."""
import argparse
import os
import json
from pathlib import Path
import re
import signal
import subprocess
import time

import numpy as np
import rclpy
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
import pinocchio as pin
from std_msgs.msg import Bool, String
from rebot_arm_teleop_quest.msg import TeleopCommand
from tf2_ros import Buffer, TransformListener
from ament_index_python.packages import get_package_share_directory
import yaml


def run(mode, domain, rotation='fixed', ik_backend='pinocchio'):
    env = os.environ.copy(); env['ROS_DOMAIN_ID'] = str(domain); env['ROS_LOCALHOST_ONLY'] = '1'
    # rclpy context uses the process environment, independent of launch's env.
    os.environ['ROS_DOMAIN_ID'] = str(domain); os.environ['ROS_LOCALHOST_ONLY'] = '1'
    logpath = Path(f'/tmp/b601-quest-{mode}-{rotation}-{ik_backend}-integration.log')
    log = logpath.open('w')
    proc = subprocess.Popen(['ros2', 'launch', 'rebot_arm_teleop_quest', 'quest_hardware.launch.py',
        f'mode:={mode}', f'rotation:={rotation}', f'ik_backend:={ik_backend}',
        'mock:=true', 'endpoint:=false', 'rviz:=false'],
        env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rclpy.init(); node = rclpy.create_node('mock_quest_test')
    actual, target, statuses = {}, {}, []
    target_poses = []
    target_timestamps = []
    diagnostics = []
    node.create_subscription(String, '/quest/teleop_diagnostics', lambda m: diagnostics.append(json.loads(m.data)), 10)
    node.create_subscription(PoseStamped, '/quest/target_pose', lambda m: target_poses.append(m), 10)
    tf_buffer = Buffer()
    tf_listener = TransformListener(tf_buffer, node)
    node.create_subscription(JointState, '/joint_states', lambda m: actual.update(zip(m.name, m.position)), 10)
    node.create_subscription(JointState, '/quest/target_joint_states', lambda m: target.update(zip(m.name,m.position)), 10)
    node.create_subscription(JointState, '/quest/target_joint_states', lambda _m: target_timestamps.append(time.monotonic()), 50)
    node.create_subscription(String, '/quest/teleop_status', lambda m: statuses.append(m.data), 10)
    pose = node.create_publisher(Odometry, '/right_controller_odom', 1)
    grip = node.create_publisher(Bool, '/right_grip_button_state', 1)
    trigger = node.create_publisher(Bool, '/right_trigger_button_state', 1)
    a_button = node.create_publisher(Bool, '/right_a_button_state', 1)
    names = [f'joint{i}' for i in range(1, 7)] + ['gripper_joint1']
    def vector(values): return np.array([values[n] for n in names])
    def pump(seconds, hand=0., pressed=False, opened=False, publish=True, yaw=0., home=False):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if publish:
                msg=Odometry();msg.header.frame_id='quest';msg.pose.pose.position.x=hand
                msg.pose.pose.orientation.w=float(np.cos(yaw/2));msg.pose.pose.orientation.z=float(np.sin(yaw/2));pose.publish(msg)
                grip.publish(Bool(data=pressed));trigger.publish(Bool(data=opened));a_button.publish(Bool(data=home))
            rclpy.spin_once(node,timeout_sec=.005)
            time.sleep(.015)
    try:
        deadline=time.monotonic() + (55 if ik_backend == 'frax' else 12)
        while len(actual)<8 or len(target)<8:
            pump(.1)
            if time.monotonic()>deadline: raise RuntimeError(logpath.read_text()[-3500:])
        pump(1.)
        assert f'Quest IK backend: {ik_backend}' in logpath.read_text(), logpath.read_text()[-2000:]
        rviz = yaml.safe_load((Path(get_package_share_directory('rebot_arm_teleop_quest')) / 'config/quest_preview.rviz').read_text())
        ghost = next(d for d in rviz['Visualization Manager']['Displays'] if d['Name']=='Target robot (preview)')
        # RViz appends its own slash. Match the actual TF lookup it performs.
        frame = ghost['TF Prefix'] + '/gripper_end'
        assert tf_buffer.can_transform('base_link', frame, rclpy.time.Time()), frame
        assert tf_buffer.can_transform('base_link', 'gripper_end', rclpy.time.Time())
        start_actual, start_target=vector(actual),vector(target)
        pump(.3,pressed=True)
        pump(2.,hand=-.01,pressed=True,opened=True)
        assert ('TELEOP_6D' if rotation=='rpy' else 'TELEOP_XYZ') in statuses, statuses[-20:]
        assert np.linalg.norm(vector(target)[:6]-start_target[:6])>.005
        if mode=='preview':
            np.testing.assert_allclose(vector(actual),start_actual,atol=1e-8)
            assert node.count_publishers('/quest_joint_controller/commands')==0
        else:
            assert node.count_publishers('/quest_joint_controller/commands')==1
            assert np.linalg.norm(vector(actual)[:6]-start_actual[:6])>.005
            assert vector(actual)[6]>.005
            # Measure /quest/target_joint_states rate and dynamic tracking during a smooth ramp.
            drain_until = time.monotonic() + .2
            while time.monotonic() < drain_until:
                rclpy.spin_once(node, timeout_sec=.001)
            target_timestamps.clear()
            start_measure_actual = vector(actual).copy()
            max_track_err = 0.
            measure_start = time.monotonic()
            next_pub = measure_start
            while time.monotonic() - measure_start < 1.0:
                now = time.monotonic()
                if now >= next_pub:
                    frac = min(1., (now - measure_start) / 1.0)
                    hand_x = -.01 - .03 * frac
                    msg = Odometry(); msg.header.frame_id = 'quest'; msg.pose.pose.position.x = hand_x
                    msg.pose.pose.orientation.w = 1.; pose.publish(msg)
                    grip.publish(Bool(data=True)); trigger.publish(Bool(data=True)); a_button.publish(Bool(data=False))
                    next_pub = now + .01
                rclpy.spin_once(node, timeout_sec=.002)
                max_track_err = max(max_track_err, float(np.max(np.abs(vector(actual)[:6] - vector(target)[:6]))))
            assert len(target_timestamps) >= 10, f'Too few target samples: {len(target_timestamps)}'
            elapsed = target_timestamps[-1] - target_timestamps[0]
            rate_hz = (len(target_timestamps) - 1) / elapsed
            assert 80. <= rate_hz <= 120., f'Expected /quest/target_joint_states ~100 Hz, got {rate_hz:.1f} Hz'
            moved = float(np.linalg.norm(vector(actual)[:6] - start_measure_actual[:6]))
            assert moved > .005, f'Expected arm motion during ramp, moved only {moved:.4f} rad'
            assert max_track_err < .02, f'Expected tight dynamic tracking (<0.02 rad), got {max_track_err:.4f} rad'
            print(f'PASS {mode} rotation={rotation}: /quest/target_joint_states rate={rate_hz:.1f} Hz, ramp moved={moved:.3f} rad, max_err={max_track_err:.4f} rad', flush=True)
            if rotation == 'rpy':
                pump(.4, hand=-.04, pressed=True, opened=True)
        if rotation == 'rpy':
            before = target_poses[-1].pose
            pump(2., hand=(-.04 if mode == 'control' else -.01), pressed=True, opened=True, yaw=.05)
            after = target_poses[-1].pose
            def matrix(orientation):
                return pin.Quaternion(np.array([orientation.x,orientation.y,orientation.z,orientation.w])).toRotationMatrix()
            angle = np.linalg.norm(pin.log3(matrix(after.orientation) @ matrix(before.orientation).T))
            assert .025 < angle < .075, angle
            if mode == 'control':
                np.testing.assert_allclose(vector(actual)[:6], vector(target)[:6], atol=.003)
            assert np.linalg.norm(np.array([after.position.x-before.position.x,after.position.y-before.position.y,after.position.z-before.position.z])) < .003
        if mode == 'preview':
            pump(.3, hand=-10., pressed=True, opened=True)
            failures = [d for d in diagnostics if d.get('reason') in ('IK_BOUND_CLIPPED','IK_NOT_CONVERGED')]
            assert failures, diagnostics[-10:]
            assert 'accepted_fraction' in failures[-1]
            assert 'position_residual_m' in failures[-1]
        pump(.8,publish=False)
        assert statuses[-1]=='STALE_INPUT',statuses[-10:]
        stopped=vector(actual).copy()
        pump(.3,publish=False)
        np.testing.assert_allclose(vector(actual),stopped,atol=.001)
        # A held grip after reconnect must not restart the arm or close gripper.
        pump(.5,hand=-.1,pressed=True,opened=False)
        assert statuses[-1]=='RELEASE_GRIP_TO_ARM',statuses[-10:]
        if mode=='control': np.testing.assert_allclose(vector(actual),stopped,atol=.001)
        pump(.2,pressed=False)
        if rotation == 'rpy':
            pump(.1, home=True)
            deadline = time.monotonic() + 10
            while statuses[-1] != 'HOME_REACHED':
                pump(.2)
                if time.monotonic() > deadline:
                    raise AssertionError(('Home did not finish', statuses[-20:], actual))
            # Drain any target/actual messages already queued behind HOME_REACHED at 100 Hz.
            drain_until = time.monotonic() + .15
            while time.monotonic() < drain_until:
                rclpy.spin_once(node, timeout_sec=.001)
            np.testing.assert_allclose(vector(target), 0., atol=1e-6)
            if mode == 'control':
                np.testing.assert_allclose(vector(actual)[:6], 0., atol=.005)
                assert abs(vector(actual)[6]) < .0005
            print(f'PASS {mode}: A homes all six joints to URDF zero and closes gripper', flush=True)
        pump(.2,pressed=True)
        if mode=='control':
            pump(.3,hand=-.02,pressed=True)
            # Kill only the teleop node. Controller watchdog must arrest motion.
            match=re.search(r'\[quest_hardware.py-\d+\]: process started with pid \[(\d+)\]',logpath.read_text())
            assert match,logpath.read_text()[:1000]
            os.kill(int(match.group(1)),signal.SIGKILL)
            pump(.4,publish=False)
            held=vector(actual).copy()
            pump(.4,publish=False)
            np.testing.assert_allclose(vector(actual),held,atol=.001)
            commands = node.create_publisher(TeleopCommand, '/quest_joint_controller/commands', 1)
            pump(.2,publish=False)
            # Malformed/non-finite and stale packets cannot move the mock robot.
            bad=TeleopCommand();bad.joint_names=names;bad.positions=list(map(float,held))
            bad.header.stamp=node.get_clock().now().to_msg();bad.positions[0]=float('nan')
            commands.publish(bad);pump(.2,publish=False)
            np.testing.assert_allclose(vector(actual),held,atol=.001)
            bad.positions=list(map(float,held));bad.positions[0]+=.1
            bad.header.stamp.sec=0;bad.header.stamp.nanosec=0
            commands.publish(bad);pump(.2,publish=False)
            np.testing.assert_allclose(vector(actual),held,atol=.001)
            # Explicit hold groups ignore even a finite remote target.
            bad.header.stamp=node.get_clock().now().to_msg()
            bad.hold_arm=True;bad.hold_gripper=True
            commands.publish(bad);pump(.2,publish=False)
            np.testing.assert_allclose(vector(actual),held,atol=.001)
        print(f'PASS {mode} rotation={rotation}: pose, trigger, stale input, rearm' + (' and independent controller watchdog' if mode=='control' else ' and zero motor command publishers'),flush=True)
    finally:
        node.destroy_node();rclpy.shutdown()
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGINT)
            try:proc.wait(timeout=7)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        log.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ik-backend', default='pinocchio', choices=['pinocchio', 'frax'])
    args = parser.parse_args()
    run('preview', 194, ik_backend=args.ik_backend)
    run('control', 195, ik_backend=args.ik_backend)
    run('preview', 196, 'rpy', ik_backend=args.ik_backend)
    run('control', 197, 'rpy', ik_backend=args.ik_backend)
