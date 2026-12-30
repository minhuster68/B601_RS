"""Manual end-to-end test in a private user/network namespace; never use physical CAN."""

import argparse
import collections
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import threading
import tempfile
import time

import rclpy
from control_msgs.msg import DynamicJointState
from sensor_msgs.msg import JointState
import yaml

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--motors-file', type=Path, default=root / 'Rebot_Arm_hardware/config/motors.yaml')
parser.add_argument('--gravity-mode', choices=('off', 'preview', 'on', 'freedrive'))
parser.add_argument('--gravity-scale', type=float)
parser.add_argument('--freedrive-damping-scale', type=float)
args = parser.parse_args()
out = Path(tempfile.mkdtemp(prefix='rebot-vcan-'))
print('Validation logs:', out, flush=True)
assert subprocess.run(['ip', 'link', 'show', 'can0'], capture_output=True).returncode != 0, 'Host can0 must not be visible'
subprocess.run(['ip', 'link', 'add', 'vcan_test', 'type', 'vcan'], check=True)
subprocess.run(['ip', 'link', 'set', 'vcan_test', 'up'], check=True)
subprocess.run(['ip', 'link', 'set', 'lo', 'up'], check=True)
configuration = yaml.safe_load(args.motors_file.read_text())
configuration['can_interface'] = 'vcan_test'
configuration['calibration_confirmed'] = True
if args.gravity_mode is not None and args.gravity_mode != 'freedrive':
    configuration['gravity_mode'] = args.gravity_mode
gravity_mode = args.gravity_mode if args.gravity_mode is not None else configuration.get('gravity_mode', 'off')
freedrive = gravity_mode == 'freedrive'
if args.gravity_scale is not None:
    configuration['gravity_scale'] = args.gravity_scale
mit = configuration.get('control_mode') == 'mit'
initial = yaml.safe_load((root/'Rebot_Arm_moveit/config/initial_positions.yaml').read_text())['initial_positions']
motor_position = {}
last_replied_pos = {}
motors_by_id = {}
registers = collections.defaultdict(dict)
running = {}
for i, (name, config) in enumerate(configuration['joints'].items(), 1):
    config.update(motor_id=i, direction=1, motor_zero_rad=0.0,
                  motor_radians_per_joint_unit=100.0 if i == 7 else 1.0, current_limit_a=1.0)
    motor_position[i] = initial[name] * config['motor_radians_per_joint_unit']
    last_replied_pos[i] = motor_position[i]
    motors_by_id[i] = config
    running[i] = False
config_path = out/'vcan_motors.yaml'
config_path.write_text(yaml.safe_dump(configuration))
bus = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
bus.bind(('vcan_test',))
bus.settimeout(0.01)
stop = threading.Event()
types = collections.Counter()
errors = []
mit_motors = set()
gravity_frames = set()

def frame(identifier, payload):
    bus.send(struct.pack('=IB3x8s', 0x80000000 | identifier, 8, payload))

def emulator():
    try:
        while not stop.is_set():
            try:
                message = bus.recv(16)
            except socket.timeout:
                continue
            identifier, dlc, data = struct.unpack('=IB3x8s', message)
            kind = (identifier >> 24) & 31
            motor = identifier & 255
            host = (identifier >> 8) & 255
            if motor not in motor_position or not identifier & 0x80000000:
                continue
            types[kind] += 1
            index = struct.unpack('<H', data[:2])[0]
            if kind == 17:
                if index == 0x7019:
                    replied = motor_position[motor]
                    last_replied_pos[motor] = replied
                    value = struct.pack('<f', replied)
                elif index == 0x701B:
                    value = struct.pack('<f', 0.0)
                else:
                    value = registers[motor].get(index, bytes(4))
                frame((17 << 24) | (motor << 8) | host, data[:4] + value)
            elif kind == 18:
                registers[motor][index] = data[4:]
                if index == 0x7016:
                    assert not mit, 'MIT wrote the CSP position target'
                    motor_position[motor] = struct.unpack('<f', data[4:])[0]
                frame((2 << 24) | ((2 if running[motor] else 0) << 22) | (motor << 8) | host, bytes(8))
            elif kind == 1:
                assert mit and running[motor], 'MIT frame received outside Run mode'
                assert not (freedrive and motor == 7), 'Gripper must not receive MIT frames in freedrive'
                position, velocity, kp, kd = struct.unpack('>4H', data)
                torque_code = (identifier >> 8) & 0xffff
                assert velocity == 0x7fff
                if motor == 7:
                    damping = motors_by_id[motor].get('mit_motor_damping', 0)
                    assert kp == 0 and kd == int(damping / 5 * 65535), (kp, kd)
                    torque = (torque_code / 32767 - 1) * 14
                    assert abs(torque) <= 1.001, 'Emulated gripper is stationary'
                    motor_position[motor] = min(5.0, max(0.0, motor_position[motor] + 0.02 * torque))
                elif freedrive:
                    config = motors_by_id[motor]
                    kd_max = 100 if config['model'] == 'RS06' else 5
                    damping_scale = args.freedrive_damping_scale if args.freedrive_damping_scale is not None else 0.3
                    expected_kd = int(float(damping_scale * config['mit_kd']) / kd_max * 65535)
                    assert kp == 0, (motor, kp)
                    assert expected_kd > 0, (motor, expected_kd)
                    assert abs(kd - expected_kd) <= 1, (motor, kd, expected_kd)
                    cmd_pos = (position / 32767 - 1) * 12.566370614359172
                    assert abs(cmd_pos - last_replied_pos[motor]) < 0.05, (motor, cmd_pos, last_replied_pos[motor])
                    if motor not in mit_motors:
                        assert torque_code == 0x7fff, 'Freedrive gravity feedforward starts at zero'
                    torque_max = 36 if config['model'] == 'RS06' else 14
                    torque = (torque_code / 32767 - 1) * torque_max
                    assert abs(torque) <= 0.8 * config['mit_torque_limit_nm'] + torque_max / 32767, torque
                    if abs(torque) > .05:
                        gravity_frames.add(motor)
                else:
                    assert kp and kd
                    config = motors_by_id[motor]
                    if motor not in mit_motors:
                        kp_max, kd_max = (5000, 100) if config['model'] == 'RS06' else (500, 5)
                        assert kp == int(config['mit_kp'] / kp_max * 65535), (motor, kp)
                        assert kd == int(config['mit_kd'] / kd_max * 65535), (motor, kd)
                        assert torque_code == 0x7fff, 'Gravity feedforward starts at zero'
                    if gravity_mode == 'on':
                        torque_max = 36 if config['model'] == 'RS06' else 14
                        torque = (torque_code / 32767 - 1) * torque_max
                        assert abs(torque) <= 0.8 * config['mit_torque_limit_nm'] + torque_max / 32767, torque
                        if abs(torque) > .05:
                            gravity_frames.add(motor)
                    else:
                        assert torque_code == 0x7fff, 'Unexpected gravity feedforward'
                    motor_position[motor] = (position / 32767 - 1) * 12.566370614359172
                mit_motors.add(motor)
                frame((2 << 24) | (2 << 22) | (motor << 8) | configuration['host_id'], bytes(8))
            elif kind in (3, 4):
                running[motor] = kind == 3
                frame((2 << 24) | ((2 if running[motor] else 0) << 22) | (motor << 8) | host, bytes(8))
            else:
                errors.append('Unexpected request type ' + str(kind))
    except Exception as error:
        errors.append(repr(error))

thread = threading.Thread(target=emulator)
thread.start()
process = None
log = None
rclpy.init()
node = rclpy.create_node('vcan_driver_validation')
positions = {}
subscription = node.create_subscription(JointState, '/joint_states', lambda msg: positions.update(zip(msg.name, msg.position)), 10)
gravity_feedback = {}

def read_gravity(message):
    for joint, values in zip(message.joint_names, message.interface_values):
        state = dict(zip(values.interface_names, values.values))
        if 'gravity_torque' in state:
            gravity_feedback[joint] = (state['gravity_torque'], state['gravity_feedforward'])

gravity_sub = node.create_subscription(DynamicJointState, '/dynamic_joint_states', read_gravity, 10)

def shutdown_launch():
    global process, log
    if process is not None:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
        process = None
    if log:
        log.close()
        log = None

def launch(mode, moveit):
    global process, log
    log = (out/f'vcan_{mode}.log').open('w')
    command = ['ros2', 'launch', 'rebot_arm_moveit', 'hardware.launch.py', f'motors_file:={config_path}',
               f'mode:={mode}', f'moveit:={str(moveit).lower()}', 'rviz:=false']
    if mode == 'monitor' and freedrive:
        command.append('gravity_mode:=preview')
    if mode == 'freedrive':
        if args.gravity_scale is not None:
            command.append(f'gravity_scale:={args.gravity_scale}')
        if args.freedrive_damping_scale is not None:
            command.append(f'freedrive_damping_scale:={args.freedrive_damping_scale}')
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    positions.clear()
    gravity_feedback.clear()
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        assert process.poll() is None, 'Launch exited early'
        rclpy.spin_once(node, timeout_sec=0.1)
        if len(positions) >= 8 and (gravity_mode == 'off' or len(gravity_feedback) == 6):
            return
    raise AssertionError('Did not receive real-plugin joint feedback')

try:
    probe = subprocess.run(['ros2', 'run', 'rebot_arm_rs_hardware', 'can_probe', '--interface', 'vcan_test', '--scan'],
                           capture_output=True, text=True, timeout=10)
    assert probe.returncode == 0, probe.stdout + probe.stderr
    assert 'Responding motor IDs: 1 2 3 4 5 6 7' in probe.stdout, probe.stdout
    assert set(types) == {17}, types
    print('PASS: can_probe scans IDs 1..254 through a real Linux vcan socket using parameter reads only', flush=True)
    types.clear()
    launch('monitor', False)
    for name, expected in initial.items():
        assert abs(positions[name] - expected) < 1e-5, positions
    if gravity_mode != 'off':
        assert all(sent == 0.0 for _, sent in gravity_feedback.values()), gravity_feedback
        assert abs(gravity_feedback['joint3'][0]) > .1, gravity_feedback
        print('PASS: encoder monitor publishes URDF gravity estimates with zero CAN feedforward', flush=True)
    shutdown_launch()
    assert set(types) == {17}, types
    assert not any(running.values())
    print('PASS: real RSSystem plugin -> SocketCAN -> 7 emulated motors -> 8 joint states; monitoring sends no enable/stop/write', flush=True)
    if freedrive:
        # Pass moveit:=true to verify freedrive automatically disables MoveIt.
        launch('freedrive', True)
        assert gravity_feedback['joint2'][0] < 0, gravity_feedback['joint2']
        assert gravity_feedback['joint3'][0] > 0, gravity_feedback['joint3']
        scale = configuration.get('gravity_scale', 0.25)
        budget = 0.8 * configuration['joints']['joint3']['mit_torque_limit_nm']
        deadline = time.monotonic() + configuration.get('gravity_ramp_s', 2.0) + 2.0
        while time.monotonic() < deadline:
            assert process.poll() is None, 'Freedrive exited early during ramp'
            rclpy.spin_once(node, timeout_sec=0.1)
            estimate, sent_torque = gravity_feedback['joint3']
            expected = max(-budget, min(budget, scale * estimate))
            if abs(expected) > .1 and abs(sent_torque - expected) < .05:
                print(f'PASS: freedrive joint3 gravity {estimate:.3f} N m, MIT feedforward {sent_torque:.3f} N m',
                      flush=True)
                break
        else:
            raise AssertionError(gravity_feedback)
        assert mit_motors == set(range(1, 7)), mit_motors
        assert not running[7], 'Gripper must stay disabled in freedrive'
        assert 7 not in registers, 'Gripper must not receive register writes in freedrive'
        # Move emulated motor 2 well beyond max_tracking_error (1.57 -> 2.37 rad, delta 0.8 > 0.6).
        before_j2 = gravity_feedback['joint2']
        initial_j2 = motor_position[2]
        motor_position[2] = min(3.0, motor_position[2] + 0.8)
        assert abs(motor_position[2] - initial_j2) > configuration['joints']['joint2']['max_tracking_error'], \
            (initial_j2, motor_position[2])
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            assert process.poll() is None, 'Freedrive faulted when moving joint2 past max_tracking_error'
            rclpy.spin_once(node, timeout_sec=0.1)
            if abs(gravity_feedback['joint2'][0] - before_j2[0]) > 0.1 and \
               abs(gravity_feedback['joint2'][1] - before_j2[1]) > 0.05 * scale:
                print(f'PASS: moving joint2 ({initial_j2:.3f} -> {motor_position[2]:.3f} rad, '
                      f'past max_tracking_error) updated feedforward '
                      f'{before_j2[1]:.3f} -> {gravity_feedback["joint2"][1]:.3f} N m without fault',
                      flush=True)
                break
        else:
            raise AssertionError((before_j2, gravity_feedback['joint2']))
        assert all(registers[m][0x7028] == struct.pack('<I', 4000) for m in range(1, 7))
        assert all(registers[m][0x7005] == struct.pack('<I', 0) for m in range(1, 7))
        log_text = (out / 'vcan_freedrive.log').read_text()
        assert 'MoveIt is disabled in mode:=freedrive' in log_text, log_text
        assert 'move_group' not in log_text, log_text
        shutdown_launch()
        assert not any(running.values()), running
        assert not errors, errors
        print('PASS: freedrive -> RSSystem -> SocketCAN -> motor emulator, MoveIt auto-disabled, '
              'gripper read-only, continuous ramp, cmd_angle tracks feedback, no tracking-error fault, '
              'and shutdown stops for IDs 1..6', flush=True)
        print('CAN requests observed:', dict(types), flush=True)
    else:
        launch('control', True)
        if gravity_mode == 'on':
            scale = configuration.get('gravity_scale', 0.25)
            budget = 0.8 * configuration['joints']['joint3']['mit_torque_limit_nm']
            deadline = time.monotonic() + configuration.get('gravity_ramp_s', 2.0) + 2.0
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
                estimate, sent_torque = gravity_feedback['joint3']
                expected = max(-budget, min(budget, scale * estimate))
                if abs(expected) > .1 and abs(sent_torque - expected) < .02:
                    print(f'PASS: joint3 gravity {estimate:.3f} N m, MIT feedforward {sent_torque:.3f} N m',
                          flush=True)
                    break
            else:
                raise AssertionError(gravity_feedback)
        smoke = subprocess.Popen(['ros2', 'run', 'rebot_arm_moveit', 'smoke_test.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in smoke.stdout:
                print(line.rstrip(), flush=True)
            assert smoke.wait(timeout=5) == 0, 'MoveIt smoke test failed'
        finally:
            if smoke.poll() is None:
                smoke.terminate()
        assert all(registers[m][0x7028] == struct.pack('<I', 4000) for m in range(1,8))
        assert all(registers[m][0x7005] == struct.pack('<I', 0 if mit else 5) for m in range(1,8))
        if mit:
            assert mit_motors == set(range(1, 8)), mit_motors
        if gravity_mode == 'on':
            assert 3 in gravity_frames, gravity_frames
            print('PASS: nonzero MIT gravity feedforward follows the startup ramp and torque bounds', flush=True)
        shutdown_launch()
        assert not any(running.values()), running
        assert not errors, errors
        print(f"PASS: MoveIt -> controllers -> RSSystem -> SocketCAN -> motor emulator, "
              f"including {'MIT' if mit else 'CSP'} mode/watchdog readback, mimic and shutdown stops", flush=True)
        print('CAN requests observed:', dict(types), flush=True)
finally:
    shutdown_launch()
    node.destroy_node()
    rclpy.try_shutdown()
    stop.set()
    thread.join(timeout=2)
    bus.close()
