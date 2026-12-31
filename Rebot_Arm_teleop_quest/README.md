# B601-RS Quest teleop

Hướng dẫn lệnh chạy: [Teleop Meta Quest Turtorial](teleop%20meta%20quest%20turtorial.md).

Package `rebot_arm_teleop_quest` chứa kết nối Quest, các script MuJoCo, IK Pinocchio
cho URDF thật và controller stream vị trí. Launch mặc định là **preview chỉ
đọc encoder**, không enable motor và không có publisher lệnh tới controller.

## Bước 4: chỉ đọc robot thật và xem đích trong RViz

Dừng các phiên display, MoveIt, hardware monitor/control và MuJoCo trước để
tránh trùng `/joint_states`, TF, controller manager. Cấp nguồn robot và chuẩn
bị `can0` như hướng dẫn hardware. Giữ nguyên vị trí robot đã đối chiếu zero.

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to rebot_arm_teleop_quest
source install/setup.bash
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py
```

Launch tự chạy endpoint TCP 10000, monitor encoder, node teleop và RViz.
Nếu endpoint đã chạy riêng, thêm `endpoint:=false`. Không chạy hai endpoint.
Không dùng `mode:=control` ở bước này.

Trong kính mở **B601 Teleop Passthrough**, nhập IP Wi-Fi Ubuntu hiện tại.
Chờ log nhận đủ 7 encoder. Thả grip một lần rồi giữ grip và thử từng chiều
2–3 cm. Trục ánh xạ `(-dx,-dy,+dz)`, tỷ lệ 1:1. **Hướng TCP cố định** lúc
bóp grip. Trigger giữ để mở kẹp đích, thả để đóng; A/B không điều khiển kẹp.

RViz có robot thật lấy encoder và robot đích mờ với TF prefix `target/`.
Robot đích bắt đầu từ encoder thật, không lấy tư thế mock/MuJoCo. Preview
hiển thị góc lệnh đã giới hạn tốc độ, không phải bảo đảm đích tay nào cũng tới.

```bash
# Terminal khác
source /opt/ros/humble/setup.bash
source ~/B601_RS/install/setup.bash
ros2 topic echo /quest/teleop_status
ros2 topic echo /quest/target_joint_states --once
ros2 topic info /quest_joint_controller/commands
```

Trong preview, topic commands không có publisher của node teleop, controller
stream không được spawn và URDF ros2_control không có command interfaces.
Chỉ `joint_state_broadcaster` active. Robot thật không chuyển động do preview.

Thử: thả grip, bóp lại (không nhảy đích), ngắt app/Wi-Fi (đích dừng, giữ cả
độ mở kẹp), kết nối lại (phải thả/bóp grip mới teleop). Gửi log nếu thấy trạng
thái `SOFT_LIMIT_OR_IK` khi dịch nhỏ hoặc mô hình đích không đúng chiều.

Các ngưỡng teleop tập trung ở [config/teleop.yaml](config/teleop.yaml);
giới hạn motor vẫn ở YAML hardware. Không tăng tốc trước khi thử preview.

## Điều khiển thật — dành cho giai đoạn thử tiếp theo

```bash
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py mode:=control
```

Lệnh này **enable 7 motor thật** bằng CSP và spawn `quest_joint_controller`.
Không tự chạy lệnh này chỉ để xem đích. Chưa xác minh teleop mới trên phần
cứng; trước tiên hoàn tất preview. Có `mock:=true` để test hoàn toàn bằng
mock_components, không mở CAN (kể cả khi mode control).

- Mốc ban đầu và mỗi lần bóp grip lấy từ encoder mới, FK `gripper_end`.
- IK dùng Pinocchio, URDF thật, seed encoder. Giới hạn khớp/tốc độ lấy từ
  `Rebot_Arm_hardware/config/motors.yaml` và URDF (chọn khoảng hẹp hơn).
- Chừa biên mềm 0.02 rad; nếu encoder đang sát hard limit, cho giữ tại chỗ
  và đi vào trong, không tự nhảy vào margin khi bật.
- Đích không tới được thử một phần dịch chuyển, bỏ phần tích lũy ngoài biên.
- Giới hạn vận tốc như YAML; gia tốc shaping của node mặc định 4.0 rad/s² và
  0.3 m/s² cho kẹp, còn trần an toàn độc lập của controller là 15.0 rad/s² và
  0.8 m/s² (khớp với `leader_hardware.launch.py`) để tránh trễ phanh kép. Node
  teleop, controller và driver chạy 100 Hz; backend IK mặc định là `pinocchio`.
- Pose/grip/trigger timeout 0.5 s; feedback timeout theo YAML (0.15 s).
- Thả grip chốt giữ tay; mất luồng Quest giữ cả tay/kẹp, bắt buộc thả grip
  trước khi nhận lệnh lại. Trigger chỉ hoạt động sau khi input mới và grip
  đã được thả ít nhất một lần, tránh tự đóng/mở khi app mới kết nối.
- Node kiểm tra tracking sớm ở nửa ngưỡng YAML, chuyển sang giữ và chờ thả
  grip; driver vẫn giữ nguyên ngưỡng lỗi phần cứng và cơ chế stop hiện tại.
- Controller có watchdog độc lập 0.1 s: mất node/command stream hoặc lệnh
  sai/NaN/quá hạn thì chốt vị trí encoder hiện tại, giữ mô-men khi bus tốt.
- Giữ vị trí khi thả/mất kết nối là đổi target về encoder và reset tốc độ
  lệnh. Đó không phải bảo đảm dừng cơ khí tức thời; motor vẫn có quán tính.
- **Chưa có kiểm tra tự va chạm, tránh bàn/vật hoặc force control**. Giới hạn
  mềm không thay thế các chức năng này. Model camera gắn thêm chưa có trong
  IK mặc định. Mất CAN/nguồn hoặc lỗi driver vẫn có thể stop mô-men làm tay
  rơi; phần mềm giữ vị trí chỉ hoạt động khi driver/motor còn bình thường.

## Package layout và lệnh mới

- `Rebot_Arm_teleop_quest`: Quest/teleop, controller stream, MuJoCo, tài liệu Unity.
- `Rebot_Arm_moveit`: demo mock và launch phần cứng dùng MoveIt:
  `ros2 launch rebot_arm_moveit hardware.launch.py mode:=monitor`.
- `Rebot_Arm_hardware`: RSSystem, SocketCAN, protocol, config motor,
  calibration/probe và builder ros2_control; không chứa ứng dụng MoveIt/Quest.
- `Rebot_Arm_description`: URDF/mesh/MJCF và hiển thị RViz, không chứa node Quest.
- TCP endpoint upstream là package độc lập trong `third_party`, được teleop
  sử dụng như dependency; không nhúng package colcon bên trong package teleop.

Các lệnh Quest/MuJoCo cũ chuyển package:

```bash
ros2 launch rebot_arm_teleop_quest quest_endpoint.launch.py
ros2 run rebot_arm_teleop_quest quest_target.py --simulate
```

Pinocchio trong Python ROS là dependency bắt buộc cho `quest_hardware.py`.
Máy hiện tại đã có Pinocchio 4.0.0; MuJoCo chỉ cần cho script mô phỏng cũ.
Tài liệu Wi-Fi/app: [CONNECT_QUEST_ROS.md](quest_unity/CONNECT_QUEST_ROS.md).

## Kiểm thử đã chạy

- Build đủ description/hardware/MoveIt/teleop; CTest của ba package qua 78
  kiểm tra, thêm 7 kiểm tra MuJoCo cũ chạy riêng.
- ROS integration ở domain 194/195, `mock:=true`, không mở CAN thật: preview
  không có publisher lệnh; control mock bám XYZ, trigger, giữ khi mất input,
  yêu cầu re-arm; tắt node teleop kiểm tra watchdog độc lập; lệnh NaN/quá hạn
  và các cờ hold không được làm robot mock đi tiếp.
- Chưa enable hoặc gửi lệnh tới motor thật trong quá trình triển khai.

Chạy lại trong terminal đã source ROS/workspace:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 colcon test --packages-select rebot_arm_rs_hardware rebot_arm_moveit rebot_arm_teleop_quest
python3 Rebot_Arm_teleop_quest/test/ros_mock_integration.py
```

### RViz: phân biệt lỗi TF hiển thị với thiếu encoder

Trong display **Target robot (preview)**, `TF Prefix` phải là **`target`**
(không có dấu `/` cuối). RViz tự thêm `/` khi ghép tên link. Tham số
`frame_prefix` của robot_state_publisher vẫn là `target/`; hai trường có
cách dùng khác nhau. Bản cấu hình cũ dùng `target/` trong RViz nên tìm frame
`target//...` và không hiện robot đích, dù topic đích có dữ liệu.

Cả hai RobotModel cần `/joint_states` thật hoạt động để tạo pose ban đầu.
`WAIT_FEEDBACK` kèm `feedback=not_received` nghĩa là node chưa nhận đủ encoder,
không phải chỉ do RViz. Node nay cảnh báo mỗi 5 giây tên luồng thiếu/quá hạn:
`feedback`, `pose`, `grip`, `trigger`, kèm tuổi dữ liệu và timeout. Không tạo
pose encoder giả để che lỗi đọc CAN.

## Thử XYZ + xoay 3 trục trong RViz

Mặc định `rotation:=fixed` vẫn là XYZ giữ hướng. Thêm `rotation:=rpy` để
thử 6 bậc tự do trong mode preview, không gửi lệnh motor:

```bash
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py mode:=preview rotation:=rpy
# Không cần CAN/robot, pose ban đầu dùng mock:
# ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py mode:=preview rotation:=rpy mock:=true
```

Thả grip một lần rồi bóp giữ: chốt cả vị trí/quaternion tay cầm và pose TCP
đang đọc từ encoder. XYZ vẫn đổi `(-dx,-dy,+dz)` tỷ lệ 1:1. Xoay tương đối
`R_delta_base = A R_hand R_hand0^T A^T`, `A=diag(-1,-1,1)`, rồi
`R_target = R_delta_base R_TCP0`. Không cộng góc Euler; quaternion từ ROS có
thứ tự x,y,z,w, được chuẩn hóa. Giữ grip và thử dịch 1 cm, xoay 3–5 độ từng
hướng để quan sát robot mờ và trục TCP đích. Trạng thái hoạt động `TELEOP_6D`.

Thả grip/mất dữ liệu vẫn giữ đích, bóp lại lấy mốc pose TCP thực tế. Đích
không giải được thì thử một phần dịch/xoay, bỏ phần tích lũy bị chặn. Trigger
vẫn đóng/mở kẹp như trước; A/B không dùng. Giới hạn tốc độ, khớp và watchdog
được giữ nguyên. Gần biên khớp vẫn có thể không thực hiện đủ 6 hướng.

Thử XYZ + xoay trên phần cứng thật (enable motor):

```bash
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py mode:=control rotation:=rpy mock:=false
```

`rotation:=fixed` vẫn là mặc định cho control XYZ. Giới hạn khớp, vận tốc,
gia tốc, kiểm tra tracking, giữ khi mất input và watchdog controller áp dụng
cho cả hai chế độ. Mốc XYZ/hướng lấy từ encoder thật khi bóp grip. Giữ trigger
mở kẹp, thả đóng; A/B không điều khiển kẹp. Trong vòng triển khai này chỉ
kiểm thử control 6D bằng `mock:=true`, chưa enable/gửi lệnh motor thật.
Không có kiểm tra tự va chạm hay tránh bàn/vật; thử chuyển động nhỏ từng trục
và chiều xoay sau khi xác nhận preview. Khi dừng launch hoặc driver lỗi, mô-men
có thể bị ngắt làm tay rơi; thả grip để giữ vị trí trước và đỡ tay khi kết thúc.
Không cần sửa `teleop.yaml` hoặc cài lại APK để thử preview xoay.

## Thử backend FRAX cho Quest

`ik_backend:=frax` là tùy chọn (mặc định là `pinocchio`) chọn bộ giải QP của FRAX cho sáu khớp tay trong
`quest_hardware.launch.py`. Node ROS 2 Humble dùng Python hệ thống và gửi yêu
cầu đến tiến trình FRAX bằng Python riêng. FRAX chạy trên CPU và khởi động
trước khi node nhận teleop. Khi tiến trình lỗi hoặc quá thời gian, node báo
`IK_BACKEND_ERROR` và chốt giữ theo encoder. Nếu chọn `ik_backend:=frax` thủ
công, nên đặt `rate_hz: 50.0` trong `config/teleop.yaml` cho đến khi timeout 15 ms, latch `IK_BACKEND_ERROR`
và ngân sách fallback 5x của FRAX được xử lý riêng.

Nếu cần dựng lại môi trường FRAX, dùng Python 3.11 trở lên. Trên máy có
Miniforge với Python 3.12 của môi trường `lerobot`, dùng đường dẫn đầy đủ
`~/miniforge3/envs/lerobot/bin/python` ở lệnh đầu.

```bash
python3.12 -m venv ~/.local/share/b601_rs/frax-ik
~/.local/share/b601_rs/frax-ik/bin/python -m pip install \
  'frax[ik] @ git+https://github.com/StanfordASL/frax.git@a45d105ea30c69eee752cdddd900e6b912c9d72b' \
  'jax==0.9.1' 'elastiqp[jax]==0.2.1'
```

Chạy preview trên mô hình mock rồi kết nối Quest vào IP Ubuntu, cổng `10000`.
`frax_python:=<đường-dẫn>` chọn môi trường FRAX khác khi cần.

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch rebot_arm_teleop_quest quest_hardware.launch.py \
  mode:=preview mock:=true rotation:=rpy ik_backend:=frax
```

## Nút A: về home zero của URDF

Trong `quest_hardware.launch.py` (preview/control, XYZ/6D), bấm **A tay phải**
một lần để đưa `joint1..joint6` về `[0,0,0,0,0,0]` rad, đúng sáu góc 0 trong
mô hình RViz. Đây không phải named state `home` của MoveIt. Không ghi zero
motor, không đổi calibration. Đồng thời kẹp đóng về `gripper_joint1=0 m`
(mốc đóng đã hiệu chuẩn), có giới hạn tốc độ. Trigger bị bỏ qua trong lúc
home; sau home, thả/bóp trigger lại để mở nếu cần. Không ép thêm qua mốc 0.

- Thả grip trước khi bấm A. A khi grip đang giữ bị từ chối với
  `HOME_BLOCKED_RELEASE_GRIP`.
- Phải nhận trạng thái A thả trước một lần; A đã giữ sẵn khi kết nối không
  tự khởi động home. Cần encoder, pose, grip, trigger mới và trạng thái A
  tiếp tục publish (heartbeat) trong suốt chuyển động.
- `HOME_STARTED` → `HOME_MOVING` → `HOME_REACHED`. Preview hoàn tất khi góc
  đích tay và kẹp đều bằng 0; control còn đợi encoder từng khớp tay cách 0
  dưới 0.005 rad và kẹp cách mốc đóng dưới 0.5 mm mỗi ngón.
- Home xong chỉ cần bóp grip để teleop tiếp, không cần bấm A lần nữa.
- Bấm grip hoặc bấm A lần nữa khi đang chạy sẽ hủy home và chốt giữ tại
  encoder. Thả rồi bóp grip lại nếu muốn tiếp tục teleop.
- Mất dữ liệu hoặc lỗi tracking guard cũng hủy home, không tự chạy lại khi
  kết nối trở lại. Cần thả/bấm A lại để yêu cầu mới.
- Home đi theo lệnh góc khớp, dùng giới hạn vận tốc/gia tốc nhẹ riêng từ
  `config/teleop.yaml` (`home_velocity_rad_s`, `home_acceleration_rad_s2`,
  `home_gripper_velocity_m_s`, `home_gripper_acceleration_m_s2`) để nằm gọn
  trong tracking guard của chế độ MIT; không giữ nguyên XYZ/hướng TCP trên đường đi.
  Không có planner tránh va chạm. Dọn vùng chuyển động và thử đường đi bằng
  preview trước khi dùng control.
- Home zero là mục tiêu đặt tên riêng, được phép tới hard limit 0 của
  joint2/joint3 thay vì chừa margin 0.02 rad như IK teleop. Giới hạn cứng,
  kiểm tra encoder và tracking của driver không đổi. Nếu YAML thu hẹp biên
  khiến 0 của khớp tay hoặc kẹp nằm ngoài khoảng cho phép, yêu cầu home bị từ chối.

Lệnh launch không đổi; không cần build/cài APK mới vì app đã publish
`/right_a_button_state` (`std_msgs/msg/Bool`). B vẫn không gán chức năng.
Chức năng này thuộc node phần cứng/preview; script MuJoCo cũ chưa gán A home.

## Log chẩn đoán IK và tracking

Dòng `Teleop diagnostic:` và topic `/quest/teleop_diagnostics` (`std_msgs/String`,
JSON) nay tách chi tiết các tình huống. Topic `/quest/teleop_status` vẫn giữ
`SOFT_LIMIT_OR_IK` để tương thích với công cụ hiện tại; xem trường `reason`
trong diagnostic để phân biệt.

| `reason` | Ý nghĩa |
| --- | --- |
| `IK_BOUND_CLIPPED` | Đích không hội tụ trong 20 vòng, và có ít nhất một bước IK bị chặn bởi biên mềm. `clipped_joints` ghi các khớp, `bounds_rad` ghi hai biên. Không chứng minh robot thực tế đã chạm chặn cơ khí hoặc bài toán không có nghiệm. |
| `IK_NOT_CONVERGED` | Đích không hội tụ trong 20 vòng, không có bước IK nào bị clip biên. Có thể do conditioning hoặc mục tiêu khó; không tự kết luận kỳ dị hay vô nghiệm. |
| `TRACKING_GUARD` | Sai lệch node command so với encoder báo về vượt guard. Ghi riêng từng khớp vi phạm, đơn vị, encoder, command, signed error và threshold. |
| `LOOP_DELAY` | Chu kỳ node không hợp lệ hoặc vượt 0.05 s; ghi `period_s`, `limit_s`. |

Diagnostic IK còn ghi `position_residual_m`, `orientation_residual_rad`,
`weighted_jacobian_sigma_min`, `target_xyz_m`, `evaluated_iteration`.
Residual và sigma mô tả iterate cuối đã đánh giá, trước bước cập nhật cuối.
Sigma là singular value nhỏ nhất của Jacobian có trọng số hướng 0.3;
đây là số hỗ trợ chẩn đoán, không phải kết luận robot đang kỳ dị.
`accepted_fraction` là tỷ lệ đích fallback được chấp nhận (0 nếu không có);
`response` là nhận một phần hay giữ target trước đó. Chi tiết lỗi đích đầy
đủ được giữ ngay cả khi fallback sau đó thành công.

Tracking dùng `node_command` **trước limiter trong controller**, so với
`reported_encoder` (trạng thái ROS có thể đã clamp trong driver). Không coi
đây là lỗi bám encoder so với target CSP thực sự đã gửi. Log này giúp xác
định cần kiểm tra tầng giới hạn lệnh hay motor, không thay ngưỡng guard.
Sai số/threshold dùng rad với tay và mét mỗi ngón với kẹp.

```bash
ros2 topic echo /quest/teleop_diagnostics
```

Các cảnh báo IK lặp giới hạn tối đa 1 lần/giây; tracking/loop stop ghi ngay
khi xảy ra. Khi hết diagnostic, topic phát `reason: NONE`. Timeout input
vẫn dùng log tuổi pose/grip/trigger/feedback hiện có. Lần bổ sung log này
không thay solver, target, ngưỡng, cơ chế giữ hoặc điều kiện re-arm.
