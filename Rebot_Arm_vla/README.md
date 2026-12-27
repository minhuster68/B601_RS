# Rebot_Arm_vla — Bringup Camera cho B601-RS

Package quản lý camera RGB-only (`D405` gắn cổ tay, `D435` nhìn toàn cảnh) để chuẩn bị thu dữ liệu HDF5 cho ACT / SmolVLA.

## Build

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select rebot_arm_vla
source install/setup.bash
```

## Chạy camera D405 (mặc định hiện tại)

```bash
ros2 launch rebot_arm_vla cameras.launch.py
# Hoặc mở kèm cửa sổ xem ảnh:
ros2 launch rebot_arm_vla cameras.launch.py view:=true
```

Topic xuất ra: `/cam_wrist/color/image_raw` (`640×480`, `rgb8`, `30 Hz`). Depth/IR/IMU/pointcloud đều tắt để giảm tải USB.

## Kiểm tra topic và FPS

```bash
ros2 topic hz /cam_wrist/color/image_raw
ros2 topic echo /cam_wrist/color/image_raw --once --no-arr
```

## Bật thêm camera D435 sau khi có cáp USB data

1. Cắm D435 vào cổng USB 3.2 (mặt sau hoặc USB-C cạnh trái) và lấy serial:
   ```bash
   rs-enumerate-devices -s
   ```
2. Cập nhật `serial_no` của mục `ext` và đổi `enabled: true` trong `config/cameras.yaml` (hoặc truyền trực tiếp qua lệnh):
   ```bash
   ros2 launch rebot_arm_vla cameras.launch.py enable_ext:=true ext_serial:=<SERIAL_D435>
   ```

Topic xuất ra: `/cam_ext/color/image_raw`.

## Khóa phơi sáng (Exposure / Gain)

Trước khi thu dữ liệu thật, chỉnh ánh sáng bàn ổn định rồi mở `realsense-viewer` để tìm mức `exposure` và `gain` rõ nét không bị nhòe chuyển động. Sau đó đặt `auto_exposure: false` cùng giá trị tương ứng trong `config/cameras.yaml`.

## Thu dữ liệu HDF5 gọn trong 1 lệnh (`collect_data.launch.py`)

Lệnh dưới tự bật đồng thời **2 camera RGB + Teleop + cửa sổ Recorder**:

```bash
# Cách 1: Leader-Follower
ros2 launch rebot_arm_vla collect_data.launch.py teleop:=leader

# Cách 2: Meta Quest 6D (tự cách ly PYTHONNOUSERSITE=1 cho Pinocchio)
ros2 launch rebot_arm_vla collect_data.launch.py teleop:=quest
```

Tùy chọn thường dùng: `view:=true` (mở thêm 2 cửa sổ xem camera), `rviz:=true`, `mock:=true`, `arm_speed:=1.0 gripper_speed:=0.06`, `output_dir:=...`, `task:=...`, `instruction:="... "`, `recorder:=false`.

Trong cửa sổ **B601 HDF5 Recorder**:
- `f` : bật / tắt bám leader-follower (với Quest dùng nút Grip trên tay cầm)
- `c` : kiểm tra độ tươi các stream
- `Enter` : bắt đầu / dừng ghi episode → `s` lưu (`episode_XXXX.hdf5`) hoặc `d` hủy
- `bg` : chụp ảnh nền cho cảm biến tactile (khi bật `tactile:=...`)
- `q` : thoát cửa sổ recorder

## Chạy lẻ từng phần (`episode_recorder.py`)

Mở **3 terminal**:
1. Terminal 1 — camera RGB:
   ```bash
   ros2 launch rebot_arm_vla cameras.launch.py
   ```
2. Terminal 2 — teleop (`leader` hoặc `quest`):
   ```bash
   ros2 launch rebot_arm_teleop_leader_follower leader_hardware.launch.py mode:=control port:=/dev/ttyUSB0
   ```
3. Terminal 3 — ghi dữ liệu HDF5:
   ```bash
   ros2 run rebot_arm_vla episode_recorder.py --teleop leader \
     --output-dir ~/b601_datasets/pick_and_place_tray \
     --task pick_and_place_tray \
     --instruction "pick up the object and place it into the tray" \
     --rate 20
   ```
   *(Với Quest: đổi `--teleop quest`.)*

Phím trong terminal recorder: `Enter` bắt đầu/dừng ghi, `s` lưu (`episode_XXXX.hdf5`), `d` hủy, `c` kiểm tra độ tươi stream, `bg` chụp ảnh nền cho tactile (khi bật `--tactile`), `q` thoát.

## Kiểm tra & phát lại episode

```bash
ros2 run rebot_arm_vla inspect_episode.py ~/b601_datasets/pick_and_place_tray/episode_0000.hdf5
ros2 run rebot_arm_vla inspect_episode.py ~/b601_datasets/pick_and_place_tray/episode_0000.hdf5 --play
```

## Cấu trúc HDF5

- Root attrs: `sim=False`, `task`, `language_instruction`, `fps`, `actual_fps`, `teleop_mode`, `joint_names`, `camera_names`, `tactile_names`, `created_at`, `max_sync_skew_ms`, `dropped_ticks`
- `timestamps` `(T,)` `float64`
- `action` `(T, 7)` `float32` (lấy từ `TeleopCommand` thực tế, tự gán bằng `qpos` cho nhóm đang hold)
- `action_is_hold` `(T, 2)` `bool` (`[hold_arm, hold_gripper]`)
- `observations/qpos` `(T, 7)` `float32`, `observations/qvel` `(T, 7)` `float32`
- `observations/images/{cam_ext,cam_wrist}` `(T, H, W, 3)` `uint8`
- Tùy chọn sau này: `observations/tactile/{tactile_left,tactile_right}` và `bg_{tactile_left,tactile_right}` khi truyền `--tactile tactile_left:/tactile/left/image_raw,tactile_right:/tactile/right/image_raw`.
