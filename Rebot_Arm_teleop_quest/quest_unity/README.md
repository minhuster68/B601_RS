# Quest ROS Teleop: passthrough cho B601

Hướng dẫn kết nối và sử dụng hằng ngày: [CONNECT_QUEST_ROS.md](CONNECT_QUEST_ROS.md).

Source app: https://github.com/PickNikRobotics/meta_quest_teleoperation
Đã kiểm tra commit `bbaef0762fdb0b429b8ea12a4ca65040748b41dd`.
Các file bổ sung trong thư mục này là phần tích hợp B601; source PickNik có
license BSD-3-Clause trong checkout gốc. TCP endpoint ROS phía Ubuntu nằm ở
`third_party/ROS-TCP-Endpoint`, không quyết định nền hiển thị trên kính.

Checkout trên máy: `/home/minh/meta_quest_teleoperation/UnityProject`.
Đã áp dụng `apply_passthrough.py` vào checkout này. Với checkout mới, tải đủ asset binary bằng Git LFS trước khi mở project.
App đã được người dùng build/cài thành công dưới tên B601 Teleop Passthrough,
package `com.minh.b601.questteleop`; passthrough đã được xác nhận trên kính.

## Chuẩn bị và build

1. Hoàn tất asset trong checkout (cần Git LFS):
   ```bash
   git -C /home/minh/meta_quest_teleoperation lfs pull
   ```
2. Cài Unity Hub và **Unity 6000.1.6f1**, kèm Android Build Support,
   Android SDK/NDK Tools và OpenJDK. Add project `UnityProject` ở đường dẫn trên.
3. Chờ Package Manager resolve: thêm Unity OpenXR Meta **2.1.0** và AR
   Foundation **6.1.1**, giữ XR Interaction Toolkit và ROS TCP Connector gốc.
4. Chuyển Build Profile sang **Android**. Trong Project Settings → XR Plug-in
   Management, bật **OpenXR** cho Android. Giữ Meta Quest Support và profile
   tay cầm đang dùng. Không bật đồng thời Oculus loader.
5. Chạy menu **B601 → Configure Quest Passthrough**: bật AR session, Camera
   (Passthrough), Vulkan và chọn đúng `Assets/Scenes/SampleScene.unity`
   (scene chứa `RosPublishers`; `teleop.unity` không phải scene app hiện tại).
6. Trong OpenXR → Project Validation, xử lý lỗi bắt buộc, kiểm tra URP giữ
   alpha. Build APK rồi cài qua USB debugging:
   ```bash
   adb devices
   adb install -r /path/to/ROS-Teleop-Passthrough.apk
   ```
   Cài đè yêu cầu cùng signing key với app đã cài. Nếu khác key, giữ app cũ
   và build bản mới bằng application identifier riêng trong Player Settings.

Runtime `QuestPassthrough.cs` gắn ARCameraManager vào MainCamera, tạo ARSession,
đặt camera Solid Color với alpha 0. Passthrough hiện sau UI nhập IP. Không
thay đổi topic, nút hay phép đổi pose; app vẫn gửi dữ liệu cho B601 như cũ.

## Áp dụng lại vào checkout khác

```bash
python3 Rebot_Arm_teleop_quest/quest_unity/apply_passthrough.py /path/to/meta_quest_teleoperation/UnityProject
```

Script có thể chạy lại, chỉ thêm package dependencies và chép
`Assets/B601Passthrough`. Package lock sẽ do Unity Package Manager cập nhật.
Không dùng đồng thời cấu hình này với OVRPassthroughLayer của Meta XR Core.

Tài liệu Unity đúng phiên bản:
https://docs.unity.cn/Packages/com.unity.xr.meta-openxr@2.1/manual/features/camera.html
