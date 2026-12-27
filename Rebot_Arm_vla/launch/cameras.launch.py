"""Launch RealSense RGB-only camera nodes for B601-RS VLA data collection."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


def _resolve_bool(arg_value, default_value):
    if arg_value == 'config':
        return bool(default_value)
    return arg_value == 'true'


def _camera_node(node_name, cfg, serial_override):
    serial = str(serial_override or cfg.get('serial_no', '')).strip()
    if serial.startswith('_'):
        serial = serial[1:]
    module = cfg['module']
    if module not in ('depth_module', 'rgb_camera'):
        raise ValueError(f'{node_name}: module must be depth_module or rgb_camera, got {module!r}')
    auto_exposure = bool(cfg.get('auto_exposure', True))
    params = {
        'camera_name': node_name,
        'enable_color': True,
        'enable_depth': False,
        'enable_infra': False,
        'enable_infra1': False,
        'enable_infra2': False,
        'enable_sync': False,
        'enable_rgbd': False,
        'enable_gyro': False,
        'enable_accel': False,
        'publish_tf': False,
        'pointcloud.enable': False,
        f'{module}.color_profile': str(cfg.get('profile', '640x480x30')),
        f'{module}.color_format': str(cfg.get('color_format', 'RGB8')),
        f'{module}.enable_auto_exposure': auto_exposure,
    }
    if serial:
        # RealSense ROS 2 requires a leading '_' so numeric/leading-zero serials stay strings in YAML.
        params['serial_no'] = f'_{serial}'
    if not auto_exposure:
        params[f'{module}.exposure'] = int(cfg['exposure'])
        params[f'{module}.gain'] = int(cfg['gain'])
    return Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        namespace='',
        name=node_name,
        parameters=[params],
        output='screen',
        emulate_tty=True,
    )


def _setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    config_path = Path(value('config_file')).expanduser()
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    cameras = config.get('cameras', {})

    actions = []
    enabled = []
    for key, node_name, toggle_arg, serial_arg in (
        ('wrist', 'cam_wrist', 'enable_wrist', 'wrist_serial'),
        ('ext', 'cam_ext', 'enable_ext', 'ext_serial'),
    ):
        cfg = cameras[key]
        if _resolve_bool(value(toggle_arg), cfg.get('enabled', False)):
            actions.append(_camera_node(node_name, cfg, value(serial_arg)))
            enabled.append((node_name, f'/{node_name}/color/image_raw'))

    if not enabled:
        raise RuntimeError('Không có camera nào được bật. Kiểm tra config/cameras.yaml hoặc tham số launch.')

    actions.insert(0, LogInfo(msg='B601-RS RGB cameras: ' + ', '.join(topic for _, topic in enabled)))
    if value('view') == 'true':
        viewers = [
            Node(
                package='rqt_image_view',
                executable='rqt_image_view',
                name=f'view_{node_name}',
                arguments=[topic],
                output='screen',
            )
            for node_name, topic in enabled
        ]
        actions.append(TimerAction(period=2.5, actions=viewers))
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory('rebot_arm_vla'))
    return LaunchDescription([
        DeclareLaunchArgument(
            'config_file',
            default_value=str(share / 'config' / 'cameras.yaml'),
            description='Đường dẫn file YAML cấu hình camera.',
        ),
        DeclareLaunchArgument(
            'enable_wrist', default_value='config', choices=['config', 'true', 'false'],
            description='Bật/tắt camera cổ tay D405 (/cam_wrist/color/image_raw).',
        ),
        DeclareLaunchArgument(
            'enable_ext', default_value='config', choices=['config', 'true', 'false'],
            description='Bật/tắt camera ngoài D435 (/cam_ext/color/image_raw).',
        ),
        DeclareLaunchArgument(
            'wrist_serial', default_value='',
            description='Ghi đè serial number cho D405.',
        ),
        DeclareLaunchArgument(
            'ext_serial', default_value='',
            description='Ghi đè serial number cho D435.',
        ),
        DeclareLaunchArgument(
            'view', default_value='false', choices=['true', 'false'],
            description='Mở rqt_image_view để xem trực tiếp ảnh camera.',
        ),
        OpaqueFunction(function=_setup),
    ])
