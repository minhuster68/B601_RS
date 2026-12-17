## Quest 3: xem điểm đích trong MuJoCo

`quest_target.py` nhận `/right_controller_odom` (`nav_msgs/msg/Odometry`,
frame `quest`) và `/right_grip_button_state` (mặc định `std_msgs/msg/Bool`).
Cần Python MuJoCo trong cùng môi trường Python với ROS (`import mujoco`).

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select rebot_arm_rs_description
source install/setup.bash
ros2 run rebot_arm_teleop_quest quest_target.py
```

Giữ grip để chốt vị trí tay cầm và pose TCP hiện tại, sau đó cập nhật điểm
đích bằng `TCP_0 + (-dx, -dy, +dz)`, tỷ lệ 1 mét/mét. Hướng kẹp được giữ
ở thời điểm chốt mốc. Thả grip giữ nguyên điểm đích; bóp lại lấy TCP thực tế
làm mốc mới. Quả cầu cam là `ik_target`. Vật lý tạm dừng: robot chưa bám
đích, chưa có IK hoặc điều khiển mô-men trong công cụ này.

Cả pose và trạng thái grip phải được publish liên tục; quá 0.5 giây thiếu
một trong hai luồng sẽ khóa cập nhật, cần thả rồi bóp lại để tiếp tục.
Nếu app chỉ gửi sự kiện thay đổi nút, cần thêm heartbeat từ phía app.
Kiểm tra kiểu nút bằng `ros2 topic type /right_grip_button_state`; nếu dùng
message số có trường `data`, ví dụ Int32, truyền:

```bash
ros2 run rebot_arm_teleop_quest quest_target.py --ros-args -p grip_message_type:=std_msgs/msg/Int32
```

Điểm đích cũng được publish trên `/quest/target_pose` (`PoseStamped`, frame
`base_link`). Có thể chạy `display.launch.py` và thêm display **Pose** trong
RViz với topic này. `base_link` trong scene mặc định trùng world; scene tùy
chỉnh cần giữ quy ước đó. Dùng `--headless` khi chỉ cần ROS/RViz hoặc
`--scene /absolute/path/scene.xml` để chọn scene khác.

### Kết nối Quest qua Wi-Fi trong workspace B601_RS

Source ROS TCP Endpoint từ `quest_unity_ws` đã được gộp vào
`third_party/ROS-TCP-Endpoint`, kèm license và commit nguồn trong `UPSTREAM.md`.
Không cần source hoặc build workspace Quest riêng.

```bash
# Terminal mới, tại thư mục B601_RS
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to rebot_arm_rs_description
source install/setup.bash
ros2 launch rebot_arm_teleop_quest quest_endpoint.launch.py
```

Trên Quest 3, mở **Unknown Sources → ROS Teleop**, nhập IP Wi-Fi của Ubuntu
(đã dùng `192.168.0.127`) và cổng `10000`. Server mặc định lắng nghe
`0.0.0.0:10000`; `0.0.0.0` là địa chỉ bind, không phải IP nhập trên kính.
Có thể đổi bằng `bind_ip:=192.168.0.127 port:=10000`.
Dừng endpoint cũ trước khi chạy để tránh trùng cổng.

Kiểm tra sau khi app kết nối:

```bash
ros2 topic info /right_controller_odom
ros2 topic type /right_grip_button_state
ros2 topic echo /right_controller_odom --once
```

Mở terminal khác, source ROS Humble và `B601_RS/install/setup.bash`, rồi chạy
`ros2 run rebot_arm_teleop_quest quest_target.py` để xem điểm đích.

### Teleop XYZ trong MuJoCo bằng grip tay phải

Giữ endpoint chạy ở terminal riêng. Trong terminal mới:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
# Thử từng trục; đóng cửa sổ hoặc Ctrl+C trước khi đổi lệnh.
ros2 run rebot_arm_teleop_quest quest_target.py --simulate --axis x
# ros2 run rebot_arm_teleop_quest quest_target.py --simulate --axis y
# ros2 run rebot_arm_teleop_quest quest_target.py --simulate --axis z
# ros2 run rebot_arm_teleop_quest quest_target.py --simulate --axis xyz
```

Robot bắt đầu ở tư thế `[0, 1.0, 1.2, 0, 0, 0]` rad. Bóp **nút grip bên
hông tay phải** để chốt mốc và bắt đầu; nút này không đóng/mở ngón kẹp.
Với trục X: đưa ra xa mặt → robot đi +X. Với Y: đưa sang phải → robot đi -Y.
Với Z: đưa lên → robot đi +Z. Thử khoảng 2–3 cm mỗi lần trước. Hệ số XYZ là 1.
Khi thả hoặc timeout, controller chuyển sang giữ vị trí khớp hiện tại.
Bóp lại lấy mốc TCP thực tế mới. Điều kiện heartbeat/timeout giống phần trên.

IK giữ hướng TCP lúc bóp grip và chỉ điều khiển sáu khớp tay; vị trí ngón kẹp
được giữ. Bộ điều khiển dùng ma trận quán tính, bù bias/lực thụ động và PD,
xuất **mô-men** có giới hạn vào motor actuator. Đích không giải được trong
giới hạn khớp sẽ giữ bộ góc hợp lệ trước đó và cảnh báo. Điểm cam vẫn thể
hiện đích yêu cầu, có thể nằm ngoài vùng robot tới được.

Đây là vòng điều khiển MuJoCo trực tiếp, chưa dùng MoveIt Servo hay lập kế
hoạch tránh va chạm. Va chạm vật lý vẫn do scene MuJoCo xử lý. Không mở
hardware launch để thử công cụ mô phỏng này.

Kiểm thử tự động (cần ROS và MuJoCo trong Python):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q Rebot_Arm_teleop_quest/test/test_quest_sim.py
```

### Teleop hướng kẹp: roll, pitch, yaw

Mặc định hiện tại là **XYZ + xoay 3 trục** (`--rotation rpy`):

```bash
ros2 run rebot_arm_teleop_quest quest_target.py --simulate
```

Giữ grip chốt vị trí và quaternion của tay cầm cùng pose TCP thực tế.
Xoay tương đối được đổi frame bằng `R_delta_base = A R_delta_quest A^T`,
`A = diag(-1,-1,1)`, rồi `R_target = R_delta_base R_TCP_0`. Hệ số góc là 1.
Dùng quaternion để tránh cộng/trừ Euler và nhảy góc ở ±180°. Quaternion
Odometry được hiểu là orientation trong frame `quest`, theo quy ước ROS.
Phép đổi frame này vẫn cần đối chiếu chiều xoay trên kính thực tế.

Thử riêng từng góc với XYZ khóa tại vị trí khi bóp grip:

```bash
ros2 run rebot_arm_teleop_quest quest_target.py --simulate --axis none --rotation roll
# Đóng phiên trước khi chuyển chế độ:
# ros2 run rebot_arm_teleop_quest quest_target.py --simulate --axis none --rotation pitch
# ros2 run rebot_arm_teleop_quest quest_target.py --simulate --axis none --rotation yaw
```

Roll/pitch/yaw riêng là thành phần vector xoay tương đối theo X/Y/Z của
`base_link`, không phải góc Euler tuyệt đối hay trục cục bộ TCP. Trong chế
độ `rpy`, dùng toàn bộ quaternion tương đối, không tách Euler. Thả grip hoặc
mất dữ liệu vẫn dừng cập nhật; bóp lại chốt mốc thực tế mới cho cả XYZ và hướng.
Dùng `--rotation fixed` để trở lại chế độ XYZ giữ hướng kẹp như trước.

### Trigger tay phải: giữ để mở, thả để đóng kẹp

Kẹp mặc định đóng khi khởi động. Khi chạy `--simulate`, nhận
`/right_trigger_button_state` (`std_msgs/msg/Bool`): giữ trigger bằng ngón
trỏ để mở, thả trigger để đóng. A/B không còn điều khiển kẹp trong node ROS.
Grip bên hông vẫn bật teleop XYZ/hướng, độc lập với trigger.

Mục tiêu mỗi ngón là 0 m khi đóng, 0.04 m khi mở (khoảng 80 mm hai ngón).
Mục tiêu chạy với giới hạn 0.02 m/s mỗi ngón và xuất mô-men vào actuator.
Nếu luồng trigger đã nhận bị ngắt quá `--timeout`, giữ vị trí kẹp hiện tại;
nhận lại dữ liệu thì tiếp tục theo trạng thái trigger. App cần publish liên tục.
Chế độ xem điểm đích không có `--simulate` không chạy kẹp.
