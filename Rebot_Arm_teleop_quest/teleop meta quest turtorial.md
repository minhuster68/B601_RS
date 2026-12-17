# Teleop Meta Quest Turtorial

Hướng dẫn chạy Meta Quest 3 với B601-RS trong MuJoCo, preview RViz và trên
robot thật. Package ROS 2: `rebot_arm_teleop_quest`, workspace: `~/B601_RS`.

## 1. Chuẩn bị chung

- Trên Quest đã cài app **B601 Teleop Passthrough**.
- Quest và Ubuntu cùng Wi-Fi, có thể truy cập nhau.
- Máy đã có ROS 2 Humble, dependency của workspace; MuJoCo cho mô phỏng,
  Pinocchio cho node phần cứng/preview.
- Chỉ chạy một phiên teleop tại một thời điểm. Dừng các phiên MoveIt,
  hardware launch, RViz display và endpoint cũ trước khi chuyển phương án.
- Khi đang điều khiển robot thật, thả grip và đỡ tay trước khi dừng launch:
  Ctrl+C hoặc lỗi driver có thể ngắt mô-men khiến tay rơi.

Build khi mới lấy source hoặc có thay đổi:

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to rebot_arm_teleop_quest
source install/setup.bash
```

Không cần build lại mỗi lần chạy.

Kiểm tra IP Wi-Fi Ubuntu:

```bash
ip -4 -brief address
```

Lấy địa chỉ ở interface Wi-Fi, ví dụ `wlo1`; không dùng `127.0.0.1`, địa chỉ
Docker hoặc `0.0.0.0`. IP có thể thay đổi giữa các phiên.

Trong kính, mở **App Library → Unknown Sources → B601 Teleop Passthrough**.
Nhập IP Wi-Fi Ubuntu, cổng **10000**. Nếu cần đổi IP đã lưu, dùng nút primary
tay trái để mở bàn phím (README app upstream gọi là “Left A”), rồi chọn Done.
USB chỉ cần để cài/debug APK, không cần cho teleop qua Wi-Fi.

## 2. Mô phỏng MuJoCo

Không cần cấp nguồn robot hoặc kết nối CAN.

### Terminal 1 — TCP endpoint

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch rebot_arm_teleop_quest quest_endpoint.launch.py
```

Giữ terminal này chạy, mở app Quest và kết nối tới IP Ubuntu.

### Terminal 2 — XYZ + xoay 3 trục

```bash
source /opt/ros/humble/setup.bash
source ~/B601_RS/install/setup.bash
ros2 run rebot_arm_teleop_quest quest_target.py --simulate
```

Nếu chỉ muốn XYZ, giữ nguyên hướng kẹp, chạy lệnh này thay thế:

```bash
ros2 run rebot_arm_teleop_quest quest_target.py --simulate --rotation fixed
```

Thử riêng từng trục, đóng phiên trước khi đổi lệnh:

```bash
ros2 run rebot_arm_teleop_quest quest_target.py --simulate --axis x --rotation fixed
# Đổi x thành y hoặc z.
```

Giữ grip để teleop; trigger giữ mở kẹp, thả đóng. Script MuJoCo chưa gán
nút A về home. Phản hồi và mô-men trong phiên này đều thuộc robot mô phỏng.

## 3. Thử trong RViz, chưa gửi lệnh motor

Launch preview tự chạy TCP endpoint, không cần terminal endpoint riêng.

### Mock — không dùng robot thật hoặc CAN

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py mode:=preview rotation:=rpy mock:=true
```

Cả mô hình actual và target trong lần thử này đều là mô phỏng.

### Encoder thật — chỉ đọc robot

Cấp nguồn robot, kết nối USB-CAN và bật `can0` như mục 4. Sau đó:

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py mode:=preview rotation:=rpy mock:=false
```

Preview không enable motor để giữ tay; đặt robot ổn định hoặc có cơ cấu đỡ.
Chờ log `Received real encoder feedback from 7 motors`.

Trong RViz:

- **Actual robot (encoder):** mô hình theo encoder thật.
- **Target robot (preview):** mô hình mờ theo đích sau IK/giới hạn tốc độ.
- **Accepted TCP target:** trục pose đích đã nhận.

Thả grip một lần, rồi giữ grip và thử dịch 1 cm hoặc xoay 3–5 độ từng hướng.
Trigger và A trong preview chỉ tác động mô hình đích, không chạy motor.
`rotation:=fixed` thay cho `rotation:=rpy` nếu chỉ muốn XYZ.

## 4. Teleop robot thật

### Chuẩn bị CAN

Cấp nguồn robot, nối USB-CAN. Chỉ thay cấu hình bus khi đã dừng các chương
trình đang điều khiển robot:

```bash
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up
ip -details -statistics link show can0
```

Đọc kiểm tra encoder trước khi enable:

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run rebot_arm_rs_hardware can_probe --interface can0 --host 253 --ids 1,2,3,4,5,6,7
```

Cần có phản hồi `mechPos_rad` và `mechVel_rad_s` từ đủ motor. Công cụ này
chỉ đọc, không enable hoặc đặt zero. Nếu `Missing replies`, giải quyết phản
hồi CAN trước khi chạy control. Interface UP chưa chứng minh motor trả lời.

### XYZ + xoay 3 trục

**Lệnh sau enable 7 motor thật.** Hoàn tất kiểm tra chiều trong preview,
xác nhận pose encoder khớp robot và chuẩn bị dừng khẩn trước khi thử.

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py mode:=control rotation:=rpy mock:=false
```

### Chỉ XYZ, giữ nguyên hướng kẹp

Chạy lệnh này thay cho lệnh 6D phía trên:

```bash
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py mode:=control rotation:=fixed mock:=false
```

Cả hai launch đều tự mở endpoint TCP và RViz. Nếu chủ động giữ endpoint riêng
đang chạy, thêm `endpoint:=false`; không chạy hai endpoint trên cổng 10000.

### Xác nhận controller — terminal khác

```bash
source /opt/ros/humble/setup.bash
source ~/B601_RS/install/setup.bash
ros2 control list_controllers
```

Cần cả hai `active`:

- `joint_state_broadcaster`
- `quest_joint_controller`

Xác nhận Actual robot đúng pose thật, kết nối app Quest, thả grip một lần
rồi giữ grip. Thử dịch 1 cm và xoay 3–5 độ theo từng hướng trước.
Không bật đồng thời MoveIt hoặc chương trình khác gửi lệnh tới cùng robot.

## 5. Nút điều khiển tay phải

| Thao tác | MuJoCo | RViz preview / phần cứng |
| --- | --- | --- |
| Giữ grip, nút bên hông dùng ngón giữa | Teleop theo chế độ đã chọn | Teleop theo chế độ đã chọn |
| Thả grip | Giữ vị trí tay | Giữ vị trí tay |
| Bóp grip lại | Chốt mốc mới từ TCP mô phỏng | Chốt mốc mới từ encoder/FK thực tế |
| Giữ trigger, cò ngón trỏ | Mở kẹp | Mở kẹp |
| Thả trigger | Đóng kẹp | Đóng kẹp |
| Thả grip rồi bấm A một lần | Chưa gán home | Sáu khớp tay về 0 rad và kẹp về mốc đóng 0 |
| B hoặc A/B cho kẹp | Không dùng | Không dùng; A dành cho home |

Home là zero URDF/RViz, không phải named state `home` cũ của MoveIt, không
đổi zero/calibration motor. Home chạy có giới hạn tốc độ/gia tốc; trigger bị
bỏ qua trong lúc home. Sau home, đổi trạng thái trigger để mở kẹp nếu cần.

- Khi `HOME_REACHED`, bóp giữ grip để teleop tiếp; không cần bấm A lần nữa.
- Nếu home chưa xong: bấm A lần nữa hoặc bóp grip để hủy và giữ vị trí.
  Sau khi hủy bằng grip, thả rồi bóp lại để teleop.
- Mất dữ liệu hủy home và không tự chạy lại. Cần yêu cầu A mới.
- Home không lập kế hoạch tránh va chạm; xem trước đường đi trong preview,
  dọn vùng chuyển động và không ép qua chặn cơ khí.

## 6. Ánh xạ và giới hạn

Với người đứng từ đế nhìn ra kẹp theo +X của `base_link`:

| Động tác tay cầm | Đích TCP |
| --- | --- |
| Đưa ra xa mặt | +X |
| Sang phải | −Y |
| Lên trên | +Z |

XYZ đổi `(-dx,-dy,+dz)`, tỷ lệ 1:1, cộng vào mốc TCP lúc bóp grip.
Xoay dùng quaternion tương đối, đổi frame theo cùng phép quay và tỷ lệ 1:1;
không cộng trực tiếp góc Euler. `rotation:=fixed` giữ hướng TCP lúc chốt mốc.

- Tần số node, timeout, margin và gia tốc: [teleop.yaml](config/teleop.yaml).
- Mapping/calibration, tốc độ và tracking motor: [motors.yaml](../Rebot_Arm_hardware/config/motors.yaml).
- Lệnh IK chừa biên mềm; home là đích zero riêng, có thể tới biên 0 của joint2/3.
- Đích không tới được có thể bị chặn/nhận một phần, không đảm bảo robot bám
  được mọi pose hoặc kịp mọi chuyển động nhanh của tay.
- Mất Quest: giữ tay và độ mở kẹp, yêu cầu thả/bóp grip khi kết nối lại.
- Chưa có tránh tự va chạm, bàn/vật hoặc điều khiển lực kẹp.
- Mất CAN/nguồn hoặc lỗi driver vẫn có thể ngắt mô-men. Giữ khi mất Wi-Fi
  chỉ hoạt động khi ROS, CAN và motor còn chạy bình thường.

## 7. Chẩn đoán nhanh

Terminal đã source ROS/workspace:

```bash
ros2 topic hz /right_controller_odom
ros2 topic echo /right_grip_button_state
ros2 topic echo /quest/teleop_status
```

| Log / triệu chứng | Cần kiểm tra |
| --- | --- |
| `WAIT_FEEDBACK`, `feedback=not_received` | Encoder chưa tới node; xem lỗi configure driver và can_probe. |
| `SocketCAN interface can0 is DOWN` | Dừng launch, bật/cấu hình can0 rồi launch lại. |
| `Timed out reading position/velocity...` | Chưa nhận đủ motor; kiểm tra nguồn, dừng khẩn, CAN và mapping ID. |
| `STALE_INPUT` | Xem log luồng pose/grip/trigger/feedback bị quá hạn; app có đang hoạt động không. |
| `RELEASE_GRIP_TO_ARM` | Thả grip rồi bóp lại khi đủ dữ liệu mới. |
| `SOFT_LIMIT_OR_IK` | Đích không giải được trong giới hạn; thử chiều ngược lại hoặc tư thế khác. |
| `TRACKING_GUARD` / `Hardware fault latched` | Giữ log chi tiết, dừng thử và xác định nguyên nhân trước khi chạy lại. |
| `Address already in use` | Endpoint khác đang chiếm cổng 10000. |
| Robot target không hiện nhưng topic có dữ liệu | RViz TF Prefix phải là `target`, không phải `target/`. |

Các lỗi `Not registered to publish topic` ngắn lúc kết nối có thể kết thúc
khi xuất hiện `RegisterPublisher(...) OK`. Nếu lỗi kéo dài hoặc không nhận
pose, đóng/mở app và kiểm tra lại IP, endpoint.

## 8. Kết thúc

Thả grip để giữ tay. Với robot thật, chuẩn bị đỡ tay trước khi Ctrl+C hoặc
ngắt nguồn vì launch shutdown/dừng khẩn có thể ngắt mô-men. Sau đó đóng app.

Chi tiết triển khai: [README teleop](README.md).
Kết nối Wi-Fi và APK: [CONNECT_QUEST_ROS.md](quest_unity/CONNECT_QUEST_ROS.md).
