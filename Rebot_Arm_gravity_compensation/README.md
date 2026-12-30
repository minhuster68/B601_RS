# Bù trọng lực từ URDF cho B601-RS

Orocos KDL đọc cây động học, khối lượng và tâm khối lượng từ URDF B601-RS.
Với góc khớp hiện tại, nó tính mô-men chống trọng lực bằng nghịch động lực học
tại vận tốc và gia tốc bằng 0. Mô hình tính cả khối lượng và vị trí hai ngón
kẹp. Driver chỉ gửi bù trọng lực cho sáu khớp quay.

## Xem mô-men từ mô hình

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to rebot_arm_rs_hardware
source install/setup.bash

ros2 run rebot_arm_gravity_compensation gravity_at_pose
ros2 run rebot_arm_gravity_compensation gravity_at_pose 0 1.57 1.57 0 0 0 0.02
```

Sáu đối số đầu là góc khớp theo radian. Đối số thứ bảy là độ mở mỗi ngón kẹp
theo mét. Công cụ chỉ tính từ URDF và in ra sáu mô-men theo N·m.

## Xem theo encoder thật

Trong chế độ monitor, driver đọc encoder và phát mô-men dự đoán trên
`/dynamic_joint_states` qua interface `gravity_torque`.

```bash
ros2 launch rebot_arm_moveit hardware.launch.py mode:=monitor \
  gravity_mode:=preview moveit:=false rviz:=false
```

```bash
ros2 topic echo /dynamic_joint_states --once
```

## Dùng trong MIT

`gravity_mode` mặc định là `"off"`. Leader–follower, Quest và MoveIt hỗ trợ
`gravity_mode:=on` để gửi mô-men bù trong chế độ control MIT. Bù tăng dần từ
0 sau khi activate, với `gravity_scale: 0.25` và `gravity_ramp_s: 2.0` trong
`motors.yaml`. `gravity_feedforward` báo mô-men lệnh gửi đến motor. Trong
chế độ chỉ đọc, `gravity_mode:=on` hiển thị dự đoán như `preview`.

Driver đổi dấu và tỉ lệ mô-men theo ánh xạ motor. Giới hạn chung cho mô-men
feedforward và thành phần Kp ước tính lấy từ `mit_torque_limit_nm`. Feedforward
được chặn ở 80% mức đó để dành phần điều khiển cho Kp. Kd được firmware tính riêng.
Mô hình dùng khối lượng trong URDF và cần kiểm chứng trên từng cấu hình đế, kẹp
và tải trước khi sử dụng với robot thật.

## Chế độ Free-Drive (bù trọng lực thuần)

Chế độ `mode:=freedrive` điều khiển 6 khớp tay bằng MIT thuần bù trọng lực
(`Kp = 0`, `Kd = freedrive_damping_scale * mit_kd`, `t_ff` tăng dần theo
`gravity_ramp_s` với tỉ lệ `gravity_scale` và chặn tại 80% `mit_torque_limit_nm`).
Không xuất command interface, MoveIt tự động tắt, chỉ chạy `joint_state_broadcaster`.

Yêu cầu cấu hình:
- `can0` đã UP ở 1 Mbps.
- `motors.yaml` có `control_mode: mit` và `calibration_confirmed: true`.
- Không được đặt `gravity_mode: freedrive` trong `motors.yaml` (phải truyền qua `mode:=freedrive`).
- `gravity_scale`: mặc định từ `motors.yaml` (`0.25`), phạm vi `(0, 1]`. Nên tăng dần theo từng bước: `0.25 -> 0.5 -> 0.8 -> 1.0`.
- `gravity_ramp_s`: mặc định từ `motors.yaml` (`2.0`), tối thiểu `0.5 s`.
- `freedrive_damping_scale`: mặc định `0.3`, phạm vi `[0.05, 1.0]`.

```bash
ros2 launch rebot_arm_moveit hardware.launch.py mode:=freedrive \
  gravity_scale:=0.25 freedrive_damping_scale:=0.3 rviz:=false
```

**Danh mục kiểm tra an toàn trước khi chạy thật:**
- **Đỡ tay robot bằng tay** trước khi launch, trong lúc các khớp enable tuần tự (`kp = 0`, `t_ff = 0`), trong suốt thời gian `gravity_ramp_s` tăng dần, và trước khi nhấn Ctrl-C/thoát (lệnh stop ngắt mô-men ngay lập tức).
- Giữ nút E-stop vật lý trong tầm tay.
- `max_tracking_error` bị tắt trong chế độ freedrive (driver vẫn ngắt lỗi khi vượt giới hạn hành trình hoặc vượt tốc độ `max_velocity` để chống runaway).
- **Kẹp (ID 7) phải luôn được cấp điện trên bus CAN** (chế độ chỉ đọc/tắt mô-men, không rút dây nguồn hoặc CAN). Nếu đẩy ngàm kẹp vượt `[0, 0.05]` m quá `0.42 mm/ngón` hoặc ID 7 phát cảnh báo/lỗi, toàn bộ 6 khớp tay sẽ bị dừng.
