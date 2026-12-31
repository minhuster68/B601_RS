# Teleop leader–follower B601-RS

Leader dùng sáu khớp và một kẹp, nối Ubuntu qua FE-URT-1. Kiểu teleop dự kiến
là truyền góc từng khớp. Góc khớp và độ mở kẹp được hiệu chuẩn trước khi xem
trên RViz và đưa vào bộ điều khiển vị trí của B601-RS. Thao tác bắt đầu bám
sẽ thực hiện bằng phần mềm theo cấu hình leader hiện tại.

## ID đề xuất

| Vị trí | Servo leader | ID đề xuất bên leader | ID RobStride bên follower |
| --- | --- | ---: | ---: |
| `joint1` | STS3250 | 1 | 1 |
| `joint2` | STS3250 | 2 | 2 |
| `joint3` | STS3215 | 3 | 3 |
| `joint4` | STS3215 | 4 | 4 |
| `joint5` | STS3215 | 5 | 5 |
| `joint6` | STS3215 | 6 | 6 |
| `gripper_joint1` | STS3215 | 7 | 7 |

Khi gán ID, nối từng servo riêng với FE-URT-1. Trong công cụ Feetech FD,
chọn cổng, tìm servo, vào **Programming → ID** và lưu ID theo bảng. Kiểm tra
ID đã lưu trước khi sang servo tiếp theo. Sau khi bảy ID đều riêng biệt, nối
chung và kiểm tra phản hồi. [Hướng dẫn FE-URT-1 của Feetech](https://www.feetech.cn/Data/feetechrc/upload/file/20201127/start%20%20tutorial201015.pdf#page=2)

## Đọc encoder trên Ubuntu

`leader_probe.py` gửi lệnh ping và đọc vị trí qua serial. Kết quả giữ nguyên
đơn vị tick của encoder. Công cụ chưa có đường xuất lệnh chuyển động sang follower.

```bash
cd ~/B601_RS
source /opt/ros/humble/setup.bash
python3 -m pip install --user 'feetech-servo-sdk==1.0.0' pyserial
colcon build --symlink-install --packages-select rebot_arm_teleop_leader_follower
source install/setup.bash
python3 -m serial.tools.list_ports -v
```

Thay `/dev/ttyUSB0` bằng cổng FE-URT-1. Lệnh mặc định đọc bảy ID ở 1 Mbps.
Khi kiểm tra một servo riêng, thêm `--ids` và ID hiện tại của servo đó.

```bash
ros2 run rebot_arm_teleop_leader_follower leader_probe.py --port /dev/ttyUSB0
ros2 run rebot_arm_teleop_leader_follower leader_probe.py --port /dev/ttyUSB0 --watch
```

Dùng `--watch` để kiểm tra từng khớp làm thay đổi encoder đúng ID. Khi cả bảy
ID đã xác nhận, ghi mốc tick tại dáng zero, dấu tăng của sáu khớp theo URDF và
hai mốc kẹp đóng/mở để dùng cho bước hiệu chuẩn.

## Hiệu chuẩn và xem trên RViz

Mở mô hình có thanh trượt nếu cần đối chiếu dáng zero và chiều dương từng
khớp. Tại dáng zero, cả sáu góc trên thanh trượt bằng 0 rad. Tăng nhẹ từng
thanh trượt để xem chiều chuyển động tương ứng trên mô hình.

```bash
ros2 launch rebot_arm_rs_description display.launch.py
```

Sau khi đóng `feetech monitor` hoặc `leader_probe.py`, chạy lệnh hiệu chuẩn. Chương trình lấy một
mốc chung khi sáu khớp ở dáng zero và kẹp đóng. Sau đó chương trình yêu cầu
xoay nhẹ từng khớp theo chiều dương trên mô hình, rồi lấy mốc kẹp mở. Điều
chỉnh tay leader bằng tay và nhấn Enter khi đang giữ từng tư thế.

```bash
ros2 run rebot_arm_teleop_leader_follower leader_joint_states.py calibrate \
  --port /dev/ttyUSB0 --calibration ~/.config/b601_rs/leader_calibration.json
```

Mở RViz từ file mốc vừa tạo. Node công bố pose lên `/leader_preview/joint_states`
và đọc các giới hạn từ URDF B601-RS. Sáu khớp đang dùng tỉ số góc 1:1 giữa
trục ra servo và khớp leader, cách mốc zero dưới nửa vòng servo. Kẹp nội suy
từ đóng đến mở giữa hai mốc hiệu chuẩn, với hành trình servo dưới nửa vòng.
Launch này chỉ chạy bộ đọc encoder và mô hình RViz.

```bash
ros2 launch rebot_arm_teleop_leader_follower leader_preview.launch.py \
  port:=/dev/ttyUSB0 calibration:=$HOME/.config/b601_rs/leader_calibration.json
```

## Chạy với follower B601-RS

`config/leader_calibration.json` lưu bộ mốc đã đo, với chiều `joint1` và
`joint6` đã chỉnh. Cả hai launch dùng file này mặc định. Truyền
`calibration:=<đường-dẫn>` khi cần dùng bộ mốc khác.

Tắt preview leader nếu preview đang dùng cổng serial. Chuẩn bị USB-CAN và
đưa `can0` lên ở 1 Mbps theo cấu hình motor. Kiểm tra encoder follower ở chế
độ monitor trước. RViz hiển thị mô hình follower theo vị trí đo.

```bash
ros2 launch rebot_arm_teleop_leader_follower leader_hardware.launch.py mode:=monitor
```

Sau khi encoder đã đúng và tay follower được đỡ khi mất mô-men, dừng monitor
và mở control. Lúc khởi động controller giữ tư thế đo từ encoder. Tốc độ tối đa
lấy theo `motors.yaml`. Có thể đặt mức thấp hơn bằng `arm_speed` (rad/s) và
`gripper_speed` (m/s). Follower theo lượng xoay của leader trong phạm vi
tốc độ và gia tốc của bộ điều khiển.

```bash
ros2 launch rebot_arm_teleop_leader_follower leader_hardware.launch.py mode:=control
```

Cầm leader ở tư thế thoải mái rồi nhấn **Enter trong terminal đang chạy launch**
để bật bám. Nhấn **Enter** lần nữa để dừng bám và giữ vị trí. Follower lấy
mốc ở góc khớp và độ mở kẹp đo được lúc bật. Tại biên, đích bỏ phần dịch vượt
giới hạn để nhận ngay bước dịch quay vào. Khi mất dữ liệu leader, bộ điều
khiển giữ vị trí encoder và hủy bám. Sau khi encoder có dữ liệu lại, nhấn
**Enter** một lần để bật bám từ dáng hiện tại.

Launch chạy với `terminal_enter:=false` hoặc từ môi trường không có terminal
vẫn có thể dùng service `enable_following` và `go_home`.

```bash
ros2 service call /leader_follower/enable_following std_srvs/srv/SetBool '{data: true}'
ros2 service call /leader_follower/enable_following std_srvs/srv/SetBool '{data: false}'
ros2 service call /leader_follower/go_home std_srvs/srv/Trigger '{}'
```

Để đưa follower về vị trí home URDF zero `(0, 0, 0, 0, 0, 0, 0)` (tay về zero,
kẹp đóng) với tốc độ/gia tốc nhẹ, gõ **`h`** hoặc **`home`** rồi nhấn Enter
trong terminal đang chạy launch (hoặc gọi service `/leader_follower/go_home`).
Nếu đang bám, bám sẽ tự ngắt trước khi về home; khi về home xong bám vẫn ở
trạng thái tắt. Trong lúc đang về home, nhấn **Enter** (hoặc gõ lại `h` /
`home`) để hủy ngay và giữ nguyên vị trí đo được — nhấn Enter khi đang home sẽ
không bật lại bám.

Lệnh `false` dừng bám và giữ vị trí khi phần cứng còn phản hồi. Driver có thể
nhả mô-men nếu tắt launch hoặc xảy ra lỗi CAN, nên đỡ tay trước khi dừng launch.
