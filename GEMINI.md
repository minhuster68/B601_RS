---
description: Quy ước Git, cô lập môi trường ROS/LeRobot và ràng buộc Colab notebook của B601-RS
---

# Quy ước dự án B601-RS

- **Tự động commit & push sau khi sửa xong:** sau mỗi thay đổi code/notebook/tài liệu đã kiểm thử đạt, mặc định `git commit` và `git push origin main`.
  - **Không bao giờ** stage hoặc đụng tới `.vscode/browse.vc.db*`, datasets, checkpoints, hoặc file `.tar`/`.zip`.
- **Cô lập môi trường Python:**
  - Giữ tách biệt giữa ROS Python (`numpy 1.x`, dùng `PYTHONNOUSERSITE=1` và `ik_backend:=pinocchio` khi cần cho Quest) và conda env `~/miniforge3/envs/lerobot` (`torch` CUDA, `lerobot 0.7.1`).
  - Chạy test `Rebot_Arm_vla/test/` bằng `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/python3 -m pytest`.
  - Chạy dry-run CLI parse của LeRobot `0.7.1` bằng `~/miniforge3/envs/lerobot/bin/python`.
- **Ràng buộc `Rebot_Arm_vla/notebooks/train_colab.ipynb`:**
  - Giữ `nbformat 4.5`, đúng 9 cells, ID duy nhất; không dùng cờ `--wandb`; giữ `--trackio.enable=false` và `--policy.push_to_hub=false`.
  - Giữ Cell 1, 4, 5, 7 không import `torch`/`numpy`/`lerobot` trong kernel (và Cell 5 không import `matplotlib`) — chạy các bước này qua tiến trình con sạch (`subprocess.run`) và in lại `stdout/stderr` qua Python `print()` để Colab `Run all` không cần `Restart session`.
  - Khi kiểm tra checkpoint hoàn chỉnh (`_validate_processor_files`), giữ hỗ trợ cả file thường lẫn **thư mục artifact** (như `tokenizer/`), đồng thời chặn symlink ở mọi cấp thư mục và bắt `OSError`/`ValueError`.
- **Tương thích phần cứng & inference (`policy_worker.py`):**
  - Với `xvla` trên B601-RS 7-DoF, chỉ dùng `action_mode="auto"` (không dùng `joint` 14-D hay `ee6d` 20-D).
  - Với `diffusion` và `multi_task_dit`, giới hạn trên `n_action_steps <= horizon - n_obs_steps + 1`.
