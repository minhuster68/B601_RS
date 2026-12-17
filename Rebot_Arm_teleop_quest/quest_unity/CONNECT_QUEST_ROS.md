# Kết nối Quest 3 với ROS 2 Humble — B601-RS

**Bước 4 — preview IK từ encoder thật:** xem [README teleop](../README.md).
Package Quest đã chuyển sang `rebot_arm_teleop_quest`; các lệnh bên dưới đã cập nhật.

Hướng dẫn sử dụng app **B601 Teleop Passthrough** đã cài trên Quest 3 để gửi
pose và trạng thái nút về Ubuntu qua Wi-Fi, sau đó điều khiển B601-RS trong MuJoCo.

## 1. Chuẩn bị

- Ubuntu đã cài ROS 2 Humble và build workspace `~/B601_RS`.
- Quest đã cài **B601 Teleop Passthrough**, nhìn được môi trường thật trong app.
- Quest và Ubuntu kết nối cùng mạng Wi-Fi, có thể truy cập nhau.
- Python đang dùng có MuJoCo và các dependency ROS của workspace.

Kết nối khi sử dụng:

```text
Quest 3 / Unity app
       │ Wi-Fi TCP, cổng 10000
       ▼
ROS TCP Endpoint trên Ubuntu
       │ pose + trạng thái nút
       ▼
quest_target.py → IK → điều khiển mô-men → MuJoCo
```

USB chỉ cần khi cài/cập nhật APK hoặc debug; không cần cắm USB khi teleop qua Wi-Fi.
Hướng dẫn build app passthrough nằm trong [README.md](README.md).

## 2. Build workspace khi mới lấy source hoặc có thay đổi

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to rebot_arm_teleop_quest
```

Không cần build lại mỗi lần kết nối. Endpoint đã nằm trong workspace B601_RS,
không cần source `quest_unity_ws` cũ.

## 3. Lấy IP Wi-Fi Ubuntu

```bash
ip -4 -brief address
```

Tìm interface Wi-Fi, ví dụ:

```text
wlo1  UP  192.168.0.101/24
```

Trong ví dụ này, nhập **192.168.0.101** trên kính. IP có thể đổi sau khi kết nối
lại mạng; kiểm tra mỗi phiên. Không nhập địa chỉ `127.0.0.1`, Docker hoặc `0.0.0.0`.

## 4. Chạy TCP endpoint — terminal 1

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch rebot_arm_teleop_quest quest_endpoint.launch.py
```

Giữ terminal này chạy. Mặc định server lắng nghe `0.0.0.0:10000`.
`0.0.0.0` nghĩa là lắng nghe trên các interface; địa chỉ nhập trong app phải là
IP Wi-Fi thật của Ubuntu.

Chỉ chạy một endpoint trên cổng 10000; dừng endpoint trong workspace cũ trước.

## 5. Kết nối trong kính

1. Mở **App Library → Unknown Sources → B601 Teleop Passthrough**.
2. Mở bàn phím nhập IP bằng nút tay trái được app gán cho thao tác này
   (README upstream gọi là **Left A**, tức nút primary bên trái).
3. Nhập IP Wi-Fi Ubuntu ở bước 3, chọn **Done**. App dùng cổng **10000**.
4. Kiểm tra log endpoint có `RegisterPublisher(...) OK`.

App lưu IP cho lần sau. Khi IP Ubuntu thay đổi, nhập lại địa chỉ mới.

## 6. Xác nhận dữ liệu ROS — terminal 2

```bash
source /opt/ros/humble/setup.bash
source ~/B601_RS/install/setup.bash
ros2 topic hz /right_controller_odom
```

Di chuyển tay phải; phải nhận được dữ liệu liên tục. App upstream publish pose
và button state ở khoảng 60 Hz; tốc độ thực tế có thể thay đổi theo kết nối.
Nhấn Ctrl+C để kết thúc lệnh kiểm tra.

Xem một pose:

```bash
ros2 topic echo /right_controller_odom --once
```

Xem nút grip, bóp/thả và kiểm tra `data: true` / `data: false`:

```bash
ros2 topic echo /right_grip_button_state
```

Các topic sử dụng:

| Topic | Kiểu message | Mục đích |
| --- | --- | --- |
| `/right_controller_odom` | `nav_msgs/msg/Odometry` | Pose tay cầm phải trong frame `quest` |
| `/right_grip_button_state` | `std_msgs/msg/Bool` | Bật teleop khi giữ grip |
| `/right_trigger_button_state` | `std_msgs/msg/Bool` | Giữ để mở kẹp, thả để đóng |
| `/quest/target_pose` | `geometry_msgs/msg/PoseStamped` | Đích TCP do node mô phỏng publish trong `base_link` |

## 7. Chạy MuJoCo — terminal 2

Dừng lệnh kiểm tra topic bằng Ctrl+C, rồi chạy:

```bash
source /opt/ros/humble/setup.bash
source ~/B601_RS/install/setup.bash
ros2 run rebot_arm_teleop_quest quest_target.py --simulate
```

Robot khởi tạo với sáu góc tay `[0, 1.0, 1.2, 0, 0, 0]` rad.

### Điều khiển tay phải

| Thao tác | Kết quả |
| --- | --- |
| Giữ grip bên hông | Chốt mốc và điều khiển XYZ + hướng TCP |
| Thả grip | Giữ vị trí khớp tay hiện tại |
| Bóp grip lại | Lấy mốc mới tại pose TCP thực tế |
| Giữ trigger (ngón trỏ) | Mở kẹp |
| Thả trigger | Đóng kẹp |
| A/B | Không điều khiển kẹp |

Kẹp mặc định đóng. Trigger hoạt động độc lập với grip teleop.

Với tư thế đứng từ đế nhìn ra kẹp theo +X của `base_link`:

| Động tác tay cầm | Đích TCP |
| --- | --- |
| Đưa ra xa mặt | +X |
| Sang phải | −Y |
| Lên | +Z |

Ánh xạ dịch chuyển là `(-dx_quest, -dy_quest, +dz_quest)`, tỷ lệ 1:1:
tay đi 10 cm thì điểm đích đi 10 cm. Xoay dùng quaternion tương đối,
đổi frame theo cùng phép quay `A = diag(-1,-1,1)`, tỷ lệ góc 1:1.

Điểm cam là đích yêu cầu. Nếu IK không tìm được pose trong giới hạn khớp,
robot giữ bộ góc hợp lệ trước đó; điểm cam có thể nằm ngoài vùng với tới.
Đây là điều khiển MuJoCo trực tiếp, chưa dùng MoveIt Servo hoặc planner tránh va chạm.
Không cần mở hardware launch để chạy mô phỏng.

### Thử riêng từng trục

Chỉ chạy một phiên mô phỏng tại một thời điểm. Đóng phiên trước khi đổi lệnh.

```bash
# XYZ riêng, giữ hướng kẹp
ros2 run rebot_arm_teleop_quest quest_target.py --simulate --axis x --rotation fixed
# Đổi x thành y hoặc z để thử trục khác.

# Xoay riêng, khóa dịch chuyển
ros2 run rebot_arm_teleop_quest quest_target.py --simulate --axis none --rotation roll
# Đổi roll thành pitch hoặc yaw để thử góc khác.
```

Roll/pitch/yaw riêng là thành phần vector xoay tương đối theo trục `base_link`.
Thử dịch 2–3 cm hoặc xoay góc nhỏ trước khi chạy cả sáu bậc tự do.

Chỉ hiện điểm đích, chưa chạy vật lý:

```bash
ros2 run rebot_arm_teleop_quest quest_target.py  --simulate
```

### Khi mất dữ liệu

Mặc định timeout là 0.5 giây. Mất pose hoặc trạng thái grip thì tay dừng cập nhật
và chuyển sang giữ vị trí. Muốn tiếp tục phải thả rồi bóp grip lại.
Mất trạng thái trigger quá timeout thì giữ vị trí kẹp hiện tại; nhận lại dữ liệu sẽ tiếp tục theo trigger.

## 8. Kết thúc phiên

1. Thả grip, thả trigger (kẹp đóng).
2. Đóng MuJoCo hoặc Ctrl+C terminal mô phỏng.
3. Ctrl+C terminal endpoint.
4. Đóng app trên Quest.

## 9. Xử lý lỗi đã gặp

### App không kết nối hoặc không thấy topic

- Kiểm tra lại IP Wi-Fi Ubuntu và IP đã lưu trên kính.
- Kiểm tra endpoint đang chạy, cùng cổng 10000 và cùng mạng Wi-Fi.
- Nếu mạng khách bật client isolation, các thiết bị có thể không truy cập nhau.
- Nếu máy dùng firewall, kiểm tra có cho phép TCP 10000 từ Quest không.
- Các terminal ROS phải dùng cùng cấu hình DDS/`ROS_DOMAIN_ID`.

Nếu vừa khởi động lại endpoint mà app chưa đăng ký topic lại, đóng/mở app
và kết nối lại.

### `Address already in use`

Có endpoint khác đang chiếm cổng. Dừng phiên cũ, kể cả trong `quest_unity_ws`.
Có thể xem tiến trình đang lắng nghe:

```bash
ss -ltnp 'sport = :10000'
```

### Cảnh báo `Publisher already registered for provided node name`

Đây là cảnh báo publisher ghi log ROS. Riêng cảnh báo này không chứng minh
mất kết nối; kiểm tra pose bằng `ros2 topic hz`. Kiểm tra thêm có chạy trùng
endpoint hay không.

### ADB hiện `unauthorized` khi cài APK

Đeo kính, mở khóa, chấp nhận **Allow USB debugging**, tích
**Always allow from this computer**. Chạy lại:

```bash
adb devices
```

Cần trạng thái `device`. Nếu không thấy hộp thoại, rút/cắm cáp và kiểm tra
Developer Mode của kính đang bật.

### `INSTALL_FAILED_UPDATE_INCOMPATIBLE`

APK và app đã cài cùng package nhưng khác chữ ký. Bản B601 dùng package
`com.minh.b601.questteleop` để cài riêng với app gốc. Build bằng cùng key với
bản B601 đã cài nếu muốn cập nhật và giữ dữ liệu.

Lệnh cài/cập nhật APK:

```bash
adb install -r ~/Downloads/ROS-Teleop-Passthrough.apk
```

Cần kết quả `Success`, sau đó mở đúng app **B601 Teleop Passthrough**.

## 10. Giới hạn mềm teleop MuJoCo

IK teleop giữ khoảng cách **0.02 rad** với hai biên của sáu khớp tay trong
model MuJoCo. Nếu pose yêu cầu không giải được, node thử nhận một phần chuyển
động trên đường từ pose đích hợp lệ trước đó tới pose yêu cầu; nếu vẫn không
giải được thì giữ target khớp cũ. Không ngắt actuator chỉ vì đích không tới được.

Phần dịch chuyển tay không được chấp nhận sẽ bị bỏ: mốc tay cầm được cập nhật
cùng pose đích đã nhận, nên đảo chiều không cần kéo tay trở lại qua toàn bộ
vùng đích ngoài biên. Khi giới hạn, điểm cam thể hiện đích đã chấp nhận.
Cảnh báo `Teleop soft limit / unreachable pose` cũng có thể là do IK không
hội tụ, không chỉ vì biên khớp. Cơ chế này không phải kiểm tra va chạm hay
bảo đảm tránh chặn cơ khí, không thay đổi zero hoặc range vật lý của model.

Phạm vi mục này: `quest_target.py --simulate`. Teleop encoder/driver thật
được triển khai riêng trong [README teleop](../README.md), mặc định preview.
Driver thật vẫn giữ nguyên bảo vệ tracking, encoder vượt biên, watchdog và
lỗi CAN, có thể stop mô-men khi lỗi.

## Teleop 6D trên robot thật

Launch phần cứng với `mode:=control rotation:=rpy mock:=false` trong package
`rebot_arm_teleop_quest` bật XYZ + xoay tương đối (motor thật được enable).
`rotation:=fixed` mặc định vẫn giữ hướng. Xem điều kiện thử, giới hạn và
cách kết thúc phiên trong [README teleop](../README.md).

## Nút A về home trên node phần cứng/preview

Với `quest_hardware.launch.py`, thả grip rồi bấm A tay phải để về sáu góc
URDF 0 rad và đóng kẹp về mốc 0. Home xong bóp grip để teleop tiếp, không
cần bấm A lần nữa. Grip hoặc A lần nữa trong lúc đang home sẽ hủy home. Mất dữ liệu dừng
và không tự tiếp tục. Hướng dẫn chi tiết và giới hạn: [README teleop](../README.md).
Bảng A/B trong phần MuJoCo ở trên chỉ áp dụng cho script MuJoCo cũ.
