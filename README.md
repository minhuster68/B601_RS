# B601-RS — ROS 2 Humble, Teleoperation & VLA Stack

Repository triển khai toàn bộ phần mềm điều khiển tay máy **reBot Arm B601-RS** (6 bậc tự do + kẹp 1 bậc tự do, motor RobStride qua SocketCAN): URDF/MoveIt 2, freedrive bù trọng lực (MIT), teleoperation với Meta Quest 3 và Leader–Follower Arm, cùng pipeline LeRobot 0.7.1 cho ACT & SmolVLA (thu HDF5, chuyển đổi MP4, huấn luyện Google Colab Pro và suy luận trên robot thật).

## Mục lục

- [Cấu trúc workspace](#cấu-trúc-workspace)
- [1. Chuẩn bị & Build](#1-chuẩn-bị--build)
- [2. URDF & MoveIt 2](#2-urdf--moveit-2)
- [3. Công cụ CAN, hiệu chuẩn & tinh chỉnh MIT](#3-công-cụ-can-hiệu-chuẩn--tinh-chỉnh-mit)
- [4. Teleoperation](#4-teleoperation)
  - [4.1. Meta Quest 3](#41-meta-quest-3)
  - [4.2. Leader–Follower Arm](#42-leaderfollower-arm)
- [5. Pipeline VLA (ACT & SmolVLA)](#5-pipeline-vla-act--smolvla)
  - [5.1. Camera RealSense RGB](#51-camera-realsense-rgb)
  - [5.2. Thu dữ liệu HDF5](#52-thu-dữ-liệu-hdf5)
  - [5.3. Xem & phát lại episode](#53-xem--phát-lại-episode)
  - [5.4. Chuyển đổi HDF5 sang LeRobot MP4](#54-chuyển-đổi-hdf5-sang-lerobot-mp4)
  - [5.5. Huấn luyện trên Google Colab Pro](#55-huấn-luyện-trên-google-colab-pro)
  - [5.6. Suy luận (Inference) trên B601-RS](#56-suy-luận-inference-trên-b601-rs)
- [License](#license)

## Cấu trúc workspace

| Package | Thư mục / Tài liệu | Vai trò chính |
| --- | --- | --- |
| `rebot_arm_rs_description` | [Rebot_Arm_description/RS_description](Rebot_Arm_description/RS_description/README.md) | URDF, mesh, MJCF và RViz hiển thị mô hình B601-RS |
| `rebot_arm_rs_hardware` | [Rebot_Arm_hardware](Rebot_Arm_hardware/README.md) | Driver `ros2_control` RobStride SocketCAN, `can_probe`, hiệu chuẩn zero và tinh chỉnh MIT |
| `rebot_arm_gravity_compensation` | [Rebot_Arm_gravity_compensation](Rebot_Arm_gravity_compensation/README.md) | Mô hình bù trọng lực từ URDF cho chế độ MIT và freedrive |
| `rebot_arm_moveit` | [Rebot_Arm_moveit](Rebot_Arm_moveit/README.md) | Cấu hình MoveIt 2, demo mock và launch phần cứng (`monitor` / `control` / `freedrive`) |
| `rebot_arm_teleop_quest` | [Rebot_Arm_teleop_quest](Rebot_Arm_teleop_quest/README.md) | Teleop Meta Quest 3 (3D/6D, Pinocchio/FRAX IK) và `PositionStreamController` |
| `rebot_arm_teleop_leader_follower` | [Rebot_Arm_teleop_leader_follower](Rebot_Arm_teleop_leader_follower/README.md) | Đọc encoder servo Feetech (FE-URT-1), hiệu chuẩn và bám Leader–Follower |
| `rebot_arm_vla` | [Rebot_Arm_vla](Rebot_Arm_vla/README.md) | Bringup camera RealSense, thu HDF5, chuyển đổi LeRobot MP4, Colab notebook và policy runner |
| `ros_tcp_endpoint` | [third_party/ROS-TCP-Endpoint](third_party/ROS-TCP-Endpoint/README.md) | Server TCP cổng `10000` kết nối ứng dụng Unity trên Meta Quest |

## 1. Chuẩn bị & Build

Build toàn bộ workspace và nạp môi trường ROS 2 Humble:

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

Mỗi terminal mới đều cần nạp môi trường: `source /opt/ros/humble/setup.bash && source ~/B601_RS/install/setup.bash`.

Bật giao diện SocketCAN `can0` ở tốc độ 1 Mbps (dùng cho mọi chế độ phần cứng thật):

```bash
sudo ip link set can0 up type can bitrate 1000000
```

## 2. URDF & MoveIt 2

Xem mô hình URDF trên RViz với thanh trượt góc khớp:

```bash
ros2 launch rebot_arm_rs_description display.launch.py
```

Chạy MoveIt 2 ở chế độ mô phỏng (mock):

```bash
ros2 launch rebot_arm_moveit demo.launch.py

# Kiểm thử nhanh các đích mẫu arm/gripper (thêm --plan-only để chỉ lập kế hoạch)
ros2 run rebot_arm_moveit smoke_test.py
ros2 run rebot_arm_moveit smoke_test.py --plan-only
```

Chạy trên phần cứng thật qua `hardware.launch.py`:

```bash
# Chỉ đọc encoder & hiển thị RViz/MoveIt (không kích hoạt motor)
ros2 launch rebot_arm_moveit hardware.launch.py mode:=monitor

# Kích hoạt motor và điều khiển Plan & Execute bằng MoveIt 2 (tùy chọn gravity_mode:=preview hoặc on)
ros2 launch rebot_arm_moveit hardware.launch.py mode:=control

# Chế độ freedrive bù trọng lực MIT (kẹp chỉ đọc, vẫn phải cấp nguồn trên CAN; đỡ tay khi bắt đầu/thoát)
ros2 launch rebot_arm_moveit hardware.launch.py mode:=freedrive \
  gravity_scale:=0.25 freedrive_damping_scale:=0.3
```

Tính nhanh momen bù trọng lực từ URDF tại tư thế bất kỳ (bỏ qua tham số để dùng URDF zero):

```bash
ros2 run rebot_arm_gravity_compensation gravity_at_pose [q1 q2 q3 q4 q5 q6 gripper]
```

## 3. Công cụ CAN, hiệu chuẩn & tinh chỉnh MIT

Quét địa chỉ motor và đọc giá trị encoder thô trên `can0`:

```bash
# Quét toàn bộ ID 1–254
ros2 run rebot_arm_rs_hardware can_probe --interface can0 --scan

# Đọc trực tiếp các ID 1–7
ros2 run rebot_arm_rs_hardware can_probe --interface can0 --ids 1,2,3,4,5,6,7
```

Kiểm tra trạng thái và đặt mốc zero cho motor:

```bash
# Kiểm tra thông số motor
ros2 run rebot_arm_rs_hardware motor_calibrate.py inspect --ids 1,2,3,4,5,6,7

# Xem trước thao tác đặt zero khớp tay (không ghi vào motor)
ros2 run rebot_arm_rs_hardware motor_calibrate.py zero --ids 1,2,3,4,5,6

# Ghi thực tế zero cho khớp tay ID 1–6 (bắt buộc kèm --backup tới file JSON mới)
ros2 run rebot_arm_rs_hardware motor_calibrate.py zero --ids 1,2,3,4,5,6 \
  --apply --backup ~/b601_zero_backup.json

# Ghi thực tế zero cho kẹp ID 7 (bắt buộc thêm --startup-range unsigned)
ros2 run rebot_arm_rs_hardware motor_calibrate.py zero --ids 7 \
  --startup-range unsigned --apply --backup ~/b601_gripper_zero_backup.json
```

> **Lưu ý an toàn:** Luôn đỡ chắc tay máy ở đúng tư thế zero URDF trước khi chạy `--apply`. Nếu firmware không trả ACK cho lệnh lưu hoặc cần xác minh giữ zero sau tắt/bật nguồn (`--allow-unacknowledged-save`), xem quy trình chi tiết tại [`Rebot_Arm_hardware/CALIBRATION.md`](Rebot_Arm_hardware/CALIBRATION.md).

Ghi log dòng điện hoặc tính hệ số kẹp từ hai cặp số đo góc motor / độ mở ngàm:

```bash
# Ghi log dòng điện 1 motor ra file CSV mới
ros2 run rebot_arm_rs_hardware motor_calibrate.py current-log --ids <ID> --output <file.csv>

# Tính tỷ lệ motor_radians_per_joint_unit cho kẹp
ros2 run rebot_arm_rs_hardware motor_calibrate.py gripper-scale \
  --theta1 <rad1> --theta2 <rad2> --gap1-mm <mm1> --gap2-mm <mm2>
```

Tinh chỉnh gain MIT (`mit_kp`, `mit_kd`) từng khớp:

```bash
# Terminal 1 — mock (đổi hardware:=true để chạy trên robot thật)
ros2 launch rebot_arm_rs_hardware mit_tune.launch.py hardware:=false

# Terminal 2 — công cụ tương tác (show | select 1..7 | gain KP KD | test [DELTA] | restore | save | quit)
ros2 run rebot_arm_rs_hardware mit_tune.py
```

## 4. Teleoperation

### 4.1. Meta Quest 3

```bash
# Mock preview (không cần CAN)
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py mode:=preview mock:=true

# Real encoder preview (chỉ đọc encoder thật, không kích hoạt motor)
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py mode:=preview

# Điều khiển robot thật 6D (rotation:=rpy, ik_backend:=pinocchio)
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py \
  mode:=control rotation:=rpy ik_backend:=pinocchio
```

Tùy chọn khác: dùng `rotation:=fixed` để chỉ dịch XYZ giữ hướng (mặc định của launch), `ik_backend:=frax` để chuyển sang bộ giải QP FRAX, hoặc mô phỏng nhanh trên MuJoCo:

```bash
ros2 run rebot_arm_teleop_quest quest_target.py --simulate
```

Chạy riêng TCP endpoint (cổng `10000`) khi cần tách khỏi launch teleop (truyền thêm `endpoint:=false` cho `quest_hardware.launch.py`):

```bash
ros2 launch rebot_arm_teleop_quest quest_endpoint.launch.py
```

| Nút tay phải Quest | Chức năng |
| --- | --- |
| **Grip** | Giữ để bám chuyển động tay cầm; thả để giữ vị trí (hoặc hủy về home nếu đang chạy) |
| **Trigger** | Giữ để mở kẹp, thả để đóng kẹp |
| **A** | Nhấn một lần (khi đang thả Grip) để đưa tay về home URDF zero `(0, 0, 0, 0, 0, 0, 0)`; nhấn lại khi đang về home để hủy |

### 4.2. Leader–Follower Arm

Đọc encoder leader qua FE-URT-1 và hiệu chuẩn trước khi chạy (thay `/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0` bằng `/dev/ttyUSB0` hoặc đường dẫn adapter của bạn nếu khác):

```bash
# Theo dõi encoder leader liên tục
ros2 run rebot_arm_teleop_leader_follower leader_probe.py \
  --port /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0 --watch

# Hiệu chuẩn mốc zero, chiều quay và hành trình kẹp
ros2 run rebot_arm_teleop_leader_follower leader_joint_states.py calibrate \
  --port /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0 \
  --calibration ~/.config/b601_rs/leader_calibration.json

# Xem mô hình leader trên RViz
ros2 launch rebot_arm_teleop_leader_follower leader_preview.launch.py \
  port:=/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0 \
  calibration:=$HOME/.config/b601_rs/leader_calibration.json
```

Chạy follower ở chế độ monitor hoặc control (mặc định của package dùng sẵn file đã hiệu chuẩn `Rebot_Arm_teleop_leader_follower/config/leader_calibration.json`; có thể truyền `calibration:=...` để ghi đè và `arm_speed` [rad/s], `gripper_speed` [m/s] để giới hạn tốc độ):

```bash
# Chỉ đọc encoder follower
ros2 launch rebot_arm_teleop_leader_follower leader_hardware.launch.py \
  mode:=monitor port:=/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0 \
  calibration:=$HOME/.config/b601_rs/leader_calibration.json

# Điều khiển follower bám theo leader
ros2 launch rebot_arm_teleop_leader_follower leader_hardware.launch.py \
  mode:=control port:=/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0 \
  calibration:=$HOME/.config/b601_rs/leader_calibration.json \
  arm_speed:=1.0 gripper_speed:=0.06
```

Điều khiển trong terminal đang chạy launch:
- `Enter`: bật / tắt bám (khi đang về home thì nhấn `Enter` để hủy và giữ vị trí).
- `h` hoặc `home`: đưa follower về home URDF zero `(0, 0, 0, 0, 0, 0, 0)`.

Hoặc gọi service ROS 2 (hữu ích khi chạy với `terminal_enter:=false`):

```bash
ros2 service call /leader_follower/enable_following std_srvs/srv/SetBool '{data: true}'
ros2 service call /leader_follower/enable_following std_srvs/srv/SetBool '{data: false}'
ros2 service call /leader_follower/go_home std_srvs/srv/Trigger '{}'
```

## 5. Pipeline VLA (ACT & SmolVLA)

### 5.1. Camera RealSense RGB

Khởi động 2 camera RGB (`D405` cổ tay -> `/cam_wrist/color/image_raw`, `D435` ngoài -> `/cam_ext/color/image_raw`, `640×480`, `rgb8`, `30 Hz`) kèm cửa sổ xem ảnh:

```bash
ros2 launch rebot_arm_vla cameras.launch.py view:=true
```

### 5.2. Thu dữ liệu HDF5

`collect_data.launch.py` bật đồng thời camera RGB, teleop và cửa sổ **B601 HDF5 Recorder**:

```bash
# Thu dữ liệu bằng Leader–Follower
ros2 launch rebot_arm_vla collect_data.launch.py \
  teleop:=leader \
  port:=/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0 \
  output_dir:=~/b601_datasets/pick_and_place_tray \
  task:=pick_and_place_tray \
  instruction:="pick up the object and place it into the tray"

# Thu dữ liệu bằng Meta Quest 3 (mặc định rotation:=rpy, ik_backend:=frax)
ros2 launch rebot_arm_vla collect_data.launch.py \
  teleop:=quest \
  output_dir:=~/b601_datasets/pick_and_place_tray \
  task:=pick_and_place_tray \
  instruction:="pick up the object and place it into the tray"
```

| Phím trong `B601 HDF5 Recorder` | Chức năng |
| --- | --- |
| `Enter` / `r` | Bắt đầu ghi / dừng ghi episode |
| `s` | Lưu episode vừa ghi (`episode_XXXX.hdf5`) tại dấu nhắc `Lưu episode này? [s=lưu / d=hủy]` |
| `d` | Hủy episode vừa ghi tại dấu nhắc `Lưu episode này? [s=lưu / d=hủy]` |
| `f` / `f on` / `f off` | Bật / tắt bám leader–follower (`f off` dùng được khi đang ghi) |
| `h` / `home` | Đưa follower về home URDF zero / hủy khi chưa ghi |
| `c` | Kiểm tra trạng thái & độ tươi các stream |
| `bg` | Chụp ảnh nền (10 frame trung bình) cho cảm biến tactile |
| `q` | Thoát cửa sổ recorder |

Hoặc chạy riêng `episode_recorder.py` khi camera và teleop đã mở sẵn (tùy chọn `--tactile`, `--resize`, `--image-qos` xem tại [`Rebot_Arm_vla/README.md`](Rebot_Arm_vla/README.md)):

```bash
ros2 run rebot_arm_vla episode_recorder.py --teleop leader \
  --output-dir ~/b601_datasets/pick_and_place_tray \
  --task pick_and_place_tray \
  --instruction "pick up the object and place it into the tray" --rate 20
```
*(Đổi `--teleop quest` nếu thu bằng Meta Quest 3.)*

### 5.3. Xem & phát lại episode

Chạy với `unset PYTHONNOUSERSITE` để dùng đúng thư viện `h5py` và OpenCV (bỏ `--play` nếu chỉ muốn xem thống kê tóm tắt; khi phát lại dùng `Space` để tạm dừng/tiếp tục, `q`/`Esc` để thoát):

```bash
unset PYTHONNOUSERSITE
ros2 run rebot_arm_vla inspect_episode.py \
  ~/b601_datasets/pick_and_place_tray/episode_0000.hdf5 --play
```

### 5.4. Chuyển đổi HDF5 sang LeRobot MP4

```bash
~/miniforge3/envs/lerobot/bin/python ~/B601_RS/Rebot_Arm_vla/scripts/convert_hdf5_to_lerobot.py \
  --input-dir ~/b601_datasets/pick_and_place_tray \
  --output-dir ~/b601_datasets/lerobot_pick_and_place_tray \
  --repo-id local/b601_pick_and_place_tray \
  --trim-still-leading --archive --overwrite
```

### 5.5. Huấn luyện trên Google Colab Pro

Mở notebook [`Rebot_Arm_vla/notebooks/train_colab.ipynb`](Rebot_Arm_vla/notebooks/train_colab.ipynb) trên Google Colab Pro:

- Upload file `.tar` tạo ở mục 5.4 lên Google Drive và chỉnh `DATASET_TAR_NAME`, `DATASET_DIR_NAME`, `DATASET_REPO_ID`, `RUN_NAME` ở **Cell 2** cho khớp với mục 5.4.
- Chọn `POLICY_TYPE`: `"act"` hoặc `"smolvla"`.
- Cấu hình tùy chọn `ENABLE_IMAGE_AUGMENT` (tăng cường ảnh) và `ENABLE_WANDB` (gửi loss trực tuyến lên Weights & Biases).
- Chạy tới **Cell 7** để kiểm tra checkpoint cuối và đóng gói file `<RUN_NAME>_step<STEP>.tar` lưu về Google Drive; tải về máy và giải nén trước khi chạy suy luận:

```bash
mkdir -p ~/b601_checkpoints && tar -xf <RUN_NAME>_step<STEP>.tar -C ~/b601_checkpoints/
```

### 5.6. Suy luận (Inference) trên B601-RS

`run_policy.launch.py` yêu cầu đường dẫn tới thư mục checkpoint đã giải nén (`~/b601_checkpoints/<RUN_NAME>`):

```bash
# Chế độ monitor (dry-run, xem dự đoán trên RViz)
ros2 launch rebot_arm_vla run_policy.launch.py \
  checkpoint:=~/b601_checkpoints/<RUN_NAME> \
  mode:=monitor

# Chế độ control — ACT
ros2 launch rebot_arm_vla run_policy.launch.py \
  checkpoint:=~/b601_checkpoints/<RUN_NAME> \
  mode:=control \
  temporal_ensemble_coeff:=0.01

# Chế độ control — SmolVLA
ros2 launch rebot_arm_vla run_policy.launch.py \
  checkpoint:=~/b601_checkpoints/<RUN_NAME> \
  mode:=control \
  n_action_steps:=25 \
  task:="pick up the object and place it into the tray"
```

| Phím trong `B601 VLA Policy Runner` | Chức năng |
| --- | --- |
| `g` | ARM — cho phép chạy policy (reset policy & neo vị trí hiện tại) |
| `Enter` / `h` | HOLD — ngắt ARM ngay và giữ vị trí hiện tại |
| `reset` | Reset bộ đệm / temporal ensemble của policy (chỉ khi đang HOLD) |
| `c` | Xem trạng thái stream, safety và độ trễ suy luận |
| `q` | Disarm, gửi lệnh HOLD cuối và thoát an toàn |

## License

Dự án phát hành theo giấy phép [`LICENSE`](LICENSE), phát triển dựa trên nền tảng phần cứng và mã nguồn gốc [Seeed Studio reBot Arm B601-RS](https://github.com/Seeed-Projects/reBot-DevArm).
