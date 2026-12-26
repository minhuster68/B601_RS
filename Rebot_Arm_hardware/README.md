# B601-RS SocketCAN hardware interface (ROS 2 Humble)

Package `rebot_arm_rs_hardware` dùng `can0` qua Linux SocketCAN. Ba lớp:

- `socket_can`: RX không chặn, TX có pacing/chờ ngắn có hạn, lọc host ID và báo lỗi bus/controller.
- `robstride_protocol`: codec protocol private CAN mở rộng của RobStride.
- `rs_system`: plugin `ros2_control`, đọc encoder, điều khiển MIT hoặc CSP và xử lý mimic.

Launch ứng dụng đã chuyển sang package `rebot_arm_moveit`; driver không phụ thuộc
MoveIt. Teleop Quest/preview encoder nằm trong `rebot_arm_teleop_quest`.

Các chế độ của launch MoveIt:

| Launch | Hoạt động |
| --- | --- |
| `mode:=monitor` (mặc định) | Chỉ đọc position/velocity; phát `/joint_states`, TF; MoveIt không được thực thi quỹ đạo |
| `mode:=control` | Kích hoạt motor theo `control_mode` trong `motors.yaml`, mặc định MIT |

## Build

Từ thư mục gốc repository:

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to rebot_arm_rs_hardware
source install/setup.bash
```

Driver cần `hardware_interface`, `pluginlib`, `rclcpp`. Các controller và
ứng dụng launch thuộc dependency của MoveIt hoặc teleop.
Để mở MoveIt, build `--packages-up-to rebot_arm_moveit`; để chạy Quest preview,
build `--packages-up-to rebot_arm_teleop_quest`. Xem README của hai package này.

## Cấu hình motor

**Mapping motor ID** là bảng nối tên khớp trong URDF với địa chỉ CAN của motor
ở vị trí đó. Chủ robot đã xác nhận mapping và đã điền vào `motors.yaml`:

| Khớp | CAN ID |
| --- | --- |
| `joint1`–`joint6` | `1`–`6`, tương ứng từ đế đến cổ tay |
| `gripper_joint1` | `7` |

Chủ robot đã đối chiếu chuyển động thực tế với RViz và đọc encoder bằng
`can_probe`: encoder tăng cùng chiều dương của khớp, nên cả 7 motor dùng
`direction: 1`.

Ngày 2026-11-03 đã đặt zero trong motor ID 1–6 tại tư thế URDF q=0 và đọc kiểm
tra sau khi chủ robot tắt/bật nguồn: cả sáu giữ zero. Vì vậy các khớp tay dùng
`motor_zero_rad: 0.0`, không lấy các góc quét cũ làm offset phần mềm.

Độ mở hết đã đo 100 mm, khớp URDF 50 mm/ngón; hệ số kẹp đã điền là
`119.2602 rad/m`. ID 7 đã đặt zero tại mốc đóng và kiểm tra giữ zero sau
tắt/bật nguồn, dùng `motor_zero_rad: 0.0` và startup flag unsigned.
Theo lựa chọn của chủ robot ngày 2026-11-03, giới hạn dòng trong YAML dùng
dòng pha peak tại tải định mức trong datasheet: **14.3 A cho RS06 (ID 1–3)**,
**4.7 A cho RS00 (ID 4–7)**. Đây là mức cấu hình theo datasheet, chưa được
kiểm chứng khi giữ/chạy tay thật. Chủ robot đã bật `calibration_confirmed`
để thử control; cờ này cho phép thử nghiệm, không thay thế xác nhận vận hành.
Xem [hướng dẫn calibration](CALIBRATION.md)
về công cụ zero một lần, đo hệ số kẹp và đọc/log dòng.

Sửa hoặc sao chép [`config/motors.yaml`](config/motors.yaml). Monitor chỉ đọc;
control từ chối khởi động trước khi mở CAN nếu `calibration_confirmed: false`
hoặc còn thiếu các tham số bắt buộc. Khi control được kích hoạt, driver ghi
và đọc kiểm tra `limit_cur` theo YAML trước khi enable từng motor.
Không giả định motor ID bằng số thứ tự joint nếu thay đổi robot hoặc dây.

| Trường | Ý nghĩa |
| --- | --- |
| `motor_id` | CAN ID thực tế của motor, khác host và không trùng motor khác |
| `direction` | `1` hoặc `-1`, xác minh theo trục khớp trong URDF |
| `motor_zero_rad` | Giá trị `mechPos` đọc được tại tư thế chuẩn đã biết |
| `joint_zero` | Giá trị khớp URDF tương ứng tư thế chuẩn đó |
| `motor_radians_per_joint_unit` | rad đầu ra motor trên 1 rad khớp tay hoặc 1 mét hành trình MỘT ngón |
| `max_velocity` | rad/s với tay, m/s với kẹp; cũng giới hạn tốc độ planner |
| `max_tracking_error` | Sai lệch tối đa giữa phản hồi khớp và target đã gửi |
| `current_limit_a` | Trần `limit_cur` (A) của motor; hiện chọn theo datasheet, bắt buộc dương khi control |
| `position_min`, `position_max` | Tùy chọn thu hẹp giới hạn URDF |

`model` là ghi chú theo BOM RS06/RS00 của B601-RS, cần kiểm tra với robot của
bạn. Codec đọc position/velocity dạng float nên không phụ thuộc thang đo
phản hồi đóng gói của từng model.

Công thức driver dùng:

```text
q = joint_zero + direction * (mechPos - motor_zero_rad) / motor_radians_per_joint_unit
mechPos_target = motor_zero_rad + direction * motor_radians_per_joint_unit * (q_target - joint_zero)
```

`mechPos` là góc phía tải/đầu ra motor, không phải góc rotor trước hộp số.
Không nhân/chia lại tỷ số hộp số bên trong motor. Nếu có truyền động ngoài,
đưa tỷ số đó vào hệ số quy đổi. Với kẹp, đo hành trình một ngón theo góc
motor để tính hệ số; driver tính `gripper_joint2` từ mimic của ngón chính,
không coi ngón phụ là một motor riêng.

Sau khi mapping, zero, chiều quay, quy đổi và giới hạn đã được xác minh,
đặt `calibration_confirmed: true` để cho phép chọn `mode:=control`.
Driver không tự đặt zero vào firmware hoặc lưu flash.

## Dung sai phản hồi sát giới hạn

`position_limit_tolerance_rad: 0.05` là mức encoder được phép vượt biên
vị trí, tính bằng rad **đầu ra motor**, áp dụng cả monitor và control.
Với các khớp tay tỷ lệ 1:1, tương đương 0.05 rad khớp (khoảng 2.86°).
Với kẹp, tương đương `0.05 / 119.2602 = 0.00041925 m` mỗi ngón.

Trong giới hạn, trạng thái giữ nguyên. Vượt biên trong dung sai (kể cả
đúng ngưỡng, có xét độ chính xác float32 của CAN), driver đưa trạng thái
ROS về biên và cảnh báo khi bắt đầu clamp; target giữ ban đầu cũng nằm
trong biên. Cảnh báo giới hạn tối đa một lần/5 giây mỗi motor để tránh
lặp log khi encoder dao động sát zero. Giá trị encoder gốc vẫn được giữ nội bộ và dùng để kiểm tra
sai lệch bám target. Có thể đọc encoder gốc bằng `can_probe`.

Vượt quá dung sai gây lỗi chốt; ở control, driver gửi stop các motor đã
enable bởi driver và không tự bật lại. Monitor chỉ báo lỗi, không phát
lệnh stop/enable. Dung sai không nới giới hạn URDF hoặc giới hạn lệnh,
không thay thế `max_tracking_error` và không tự unwrap góc 0/2pi.

## Chuẩn bị can0 và đọc encoder

`can0` phải được đưa UP bên ngoài driver, với bitrate khớp motor. Ví dụ cho
motor đang dùng private protocol ở 1 Mbit/s theo tài liệu hãng:

```bash
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up
ip -details -statistics link show can0
```

Các lệnh trên thay đổi cấu hình bus; không chạy đồng thời với chương trình
khác đang điều khiển robot. Driver không tự đổi bitrate/protocol hoặc bật bus.

Công cụ đọc giá trị encoder thô, ví dụ khi bạn muốn kiểm tra các ID 1–7
(đây là ví dụ, không phải mapping đã xác minh cho robot của bạn):

```bash
ros2 run rebot_arm_rs_hardware can_probe --interface can0 --host 253 --ids 1,2,3,4,5,6,7
```

Tool chỉ gửi yêu cầu đọc `mechPos`/`mechVel`; không enable, disable hay đặt zero.

Nếu chưa biết ID, có thể quét các địa chỉ 1–254, bỏ qua host ID:

```bash
ros2 run rebot_arm_rs_hardware can_probe --interface can0 --scan
```

Lệnh quét gửi từng cặp yêu cầu đọc cách nhau tối thiểu 10 ms và in các ID có
phản hồi. Nó không biết motor nào nằm ở khớp nào. Giữ output này để đối chiếu
mapping theo nhãn/cấu hình motor hoặc quy trình nhận diện của nhà sản xuất;
không tự chạy motor chỉ từ thứ tự ID tìm thấy. Sau đó mới xác định chiều
quay/offset theo URDF và hệ số hành trình kẹp. Khi chưa có các thông số này,
dùng `can_probe` đọc giá trị thô; launch mô hình phần cứng sẽ từ chối cấu hình
còn `null` và chưa cho phép `mode:=control`.

## Theo dõi phần cứng

Dừng launch demo mock trước để tránh nhiều nguồn joint states/controller manager.
Sau khi điền file motor:

```bash
ros2 launch rebot_arm_moveit hardware.launch.py mode:=monitor

# Chỉ kiểm tra encoder/RViz, chưa cần chạy MoveIt
ros2 launch rebot_arm_moveit hardware.launch.py mode:=monitor moveit:=false

# Dùng file cấu hình riêng
ros2 launch rebot_arm_moveit hardware.launch.py motors_file:=/absolute/path/motors.yaml
```

Chế độ monitor vẫn cần mapping/chiều quay/offset để hiển thị đúng; nó không
được lấy tư thế từ `initial_positions.yaml` của simulator.

## Điều khiển qua MoveIt

```bash
ros2 launch rebot_arm_moveit hardware.launch.py mode:=control motors_file:=/absolute/path/motors.yaml
```

Chế độ này thực sự enable motor và cho phép **Plan & Execute**. Trạng thái
ban đầu lấy từ encoder. Driver ghi và đọc kiểm tra mode, cấu hình tốc độ,
dòng và CAN watchdog trước khi enable. Khi lỗi, driver thử stop các
motor nó đã enable và không tự bật lại. Dừng torque có thể làm tay rơi nếu
không được đỡ; firmware watchdog và dừng khẩn phần cứng cần được kiểm tra
trên robot thực tế. Chi tiết wire format và lifecycle: [`PROTOCOL.md`](PROTOCOL.md).

Quest, leader–follower và MoveIt dùng chung driver và cấu hình
[`motors.yaml`](config/motors.yaml). Ở `control_mode: mit`, sáu khớp tay nhận
góc đích cùng `mit_kp`, `mit_kd` tham khảo từ [LeRobot B601-RS](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/rebot_b601_follower/motor_family.py).
Driver giới hạn thành phần mô-men do sai số góc dựa trên encoder mới nhất.
Kẹp giới hạn mô-men PD gửi từ máy tính ở 3,5 N·m khi đang chạy và 1,0 N·m khi
gần đứng yên. Firmware của kẹp áp dụng riêng hệ số damping `mit_motor_damping: 1.5`.
Với Quest, đích kẹp đi theo phản hồi encoder khi gặp vật cản để lực kẹp được
duy trì mà sai số vị trí kẹp không làm ngắt chuyển động của sáu khớp tay.
Đổi `control_mode` thành `csp` và chạy lại launch để dùng vòng vị trí CSP.

## Chỉnh gain MIT từng khớp

Mở phiên chỉnh gain riêng sau khi đã dừng Quest, leader–follower và MoveIt.
Launch mặc định dùng mô phỏng `ros2_control`. Thêm `hardware:=true` để dùng robot
thật. Khi đó launch bật mô-men và giữ tư thế encoder hiện tại. Đỡ tay robot
trước lần thử thật vì tay có thể tụt khi giảm gain hoặc khi mất mô-men.

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch rebot_arm_rs_hardware mit_tune.launch.py
```

Mở công cụ trong terminal khác đã source cùng workspace.

```bash
ros2 run rebot_arm_rs_hardware mit_tune.py
```

- `show` hiển thị gain, vị trí encoder và sai số bám của cả bảy khớp.
- `select 1` tới `select 6` chọn khớp tay, `select 7` chọn kẹp.
- `gain 12 2.5` đặt Kp và Kd cho khớp đã chọn. Driver thay đổi gain dần trên robot thật.
- `test 1` chạy một hành trình chậm, giữ đích một giây rồi quay về mốc ban đầu.
  Biên độ tính bằng độ cho tay và mm mỗi ngón cho kẹp, tối đa 2 đơn vị. Dùng
  `test -1` để thử chiều âm. Công cụ in sai số RMS, sai số đỉnh, độ vượt đích,
  sai số khi giữ đích và sai số khi về mốc.
- `save` lưu gain của khớp đang chọn vào `motors.yaml`. `restore` áp dụng lại
  gain đã lưu của khớp đó.
- `quit` đóng công cụ. Launch tiếp tục giữ robot. Dừng launch sẽ tắt mô-men.

Để dùng một file khác, truyền cùng đường dẫn cho `motors_file:=...` ở launch
và `--motors-file ...` ở công cụ. Lệnh thử chạy trong không gian khớp với giới
hạn của driver. Hãy chừa khoảng trống quanh tay trước khi chạy trên robot thật.

## Chẩn đoán khi khởi chạy

Nếu `ros2 control list_controllers` liên tục chờ dịch vụ, xem log của
`ros2_control_node` trước: phần cứng có thể đã thất bại khi configure/activate,
khiến controller manager chưa khởi tạo xong dù MoveIt/RViz vẫn mở.

Trên PCAN-USB thật, đã gặp `SocketCAN send: No buffer space available` khi
activation gửi dồn frame với `can0 txqueuelen=10`. Transport nay cách các
lần gửi thành công ít nhất 200 µs và chỉ thử lại frame chưa được kernel
chấp nhận khi gặp ENOBUFS/EAGAIN/EINTR, chờ tối đa 5 ms mỗi frame. Nếu hết
hạn hoặc lỗi bus thật, driver vẫn chốt lỗi và thử stop các motor đã bật;
không tự kích hoạt lại. Không cần tăng hàng đợi CAN để che lỗi này.

Vòng write đầu tiên kiểm tra thời gian thực kể từ lúc activation kết thúc.
Trong cửa sổ 50 ms đầu sau activation, period chứa thời gian handshake chỉ
được xử lý bằng gửi lại target giữ, không tăng target. Nếu vòng đầu đến
muộn hoặc period vượt ngưỡng ngoài cửa sổ khởi động này, driver vẫn báo lỗi.

Sau khi build bản sửa, dừng launch lỗi rồi mở lại trong điều kiện thử đã
chuẩn bị. Kiểm tra ba controller active trước khi gửi quỹ đạo. Bản sửa TX
được kiểm thử tự động; cần xác nhận lại activation trên PCAN-USB thật.

## Kiểm thử

```bash
colcon test --packages-select rebot_arm_rs_hardware --event-handlers console_direct+
colcon test-result --verbose
```

Test dùng transport/motor giả, không mở `can0` và không gửi frame tới robot.
Phải xác minh thêm với motor/firmware thật trước khi coi driver đã được kiểm
chứng trên phần cứng.

Kiểm thử tích hợp SocketCAN tùy chọn, cần Linux hỗ trợ user/network namespace,
`vcan`, và dependency MoveIt đã cài. Script tạo CAN ảo cùng 7 motor giả trong
namespace riêng, kiểm tra quét ID, chế độ monitor, rồi 4 mục tiêu MoveIt:

```bash
ROS_DOMAIN_ID=189 ROS_LOCALHOST_ONLY=1 unshare --user --map-root-user --net \
  python3 Rebot_Arm_hardware/test/socketcan_integration.py
```

Không chạy script trực tiếp trên bus thật. Script từ chối nếu vẫn nhìn thấy
`can0` của host. Nó kiểm tra đọc lại mode và watchdog, mimic, bốn mục tiêu
Plan & Execute và lệnh stop các motor giả khi tắt.

### Monitor: lỗi CAN và MoveIt khởi tạo (2026-11-20)

Nếu configure báo `SocketCAN TX did not recover within 5 ms: No buffer space
available`, driver chưa đọc đủ encoder; cảnh báo URDF từ controller manager
sau đó là hệ quả configure thất bại, không chứng minh file URDF sai.
Dừng launch và kiểm tra nguồn motor, dây CAN, mass, termination, bitrate và
bus có motor phản hồi. `ip -details -statistics link show can0` chỉ kiểm tra
trạng thái/counter; interface UP không đảm bảo motor đang trả lời.
Không tăng timeout hoặc hàng đợi chỉ để bỏ qua lỗi bus.

Monitor trước đây bỏ cả cấu hình MoveIt controller manager, khiến Humble có
thể crash trong `TrajectoryExecutionManager::initialize`. Launch nay vẫn nạp
plugin controller manager và mapping action, nhưng
`allow_trajectory_execution=false`, và chỉ spawn joint_state_broadcaster.
Bản sửa đã kiểm tra MoveIt khởi tạo trong domain riêng với tên interface giả,
không truy cập CAN thật. Nó không sửa lỗi kết nối bus vật lý.

### Log phân biệt tracking và vượt giới hạn

Lỗi tracking nay ghi `motor`, `joint`, `raw_joint`, `reported_joint`,
`last_sent`, `requested`, `error`, `max_tracking_error`, `lower`, `upper`
và `motor_radians_per_joint_unit`. `error = raw_joint - last_sent`; các vị trí
và sai lệch dùng rad khớp tay hoặc mét một ngón kẹp. `last_sent` là target đã
qua giới hạn tốc độ, còn `requested` là lệnh controller yêu cầu.

- `Joint tracking error exceeded`: sai lệch encoder thô so với target đã gửi.
- `Joint position limit exceeded`: trạng thái khớp ngoài khoảng cấu hình.
- `position exceeds limit tolerance`: encoder thô vượt biên quá dung sai.
- `Invalid/non-finite/out-of-range joint command`: lệnh không hợp lệ; ghi tên
  khớp, motor, giá trị yêu cầu và hai biên.

Các bảo vệ này vẫn chốt lỗi và stop motor như trước. Chạm giới hạn mềm của
teleop mô phỏng không phát lỗi phần cứng. Cầu nối Quest và giới hạn mềm lệnh nằm trong `rebot_arm_teleop_quest`;
MoveIt/driver vẫn không thay đổi cách xử lý khi người dùng đẩy lệch khớp
đang giữ điện. Chế độ control teleop mới chưa được xác minh trên motor thật.
