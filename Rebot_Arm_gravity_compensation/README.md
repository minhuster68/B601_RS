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
