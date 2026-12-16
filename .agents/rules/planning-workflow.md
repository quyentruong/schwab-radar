# Planning Workflow & Artifact Output Rules

Khi người dùng sử dụng `/plan` hoặc yêu cầu lập kế hoạch/thiết kế giải pháp trước khi triển khai, luôn tuân thủ các quy tắc bắt buộc sau:

---

## 1. Xuất File Artifact Kế Hoạch (`implementation_plan.md`)
* **Không chỉ trả lời trong khung chat**: Luôn ghi toàn bộ kế hoạch chi tiết vào file `implementation_plan.md` nằm trong thư mục artifact của cuộc hội thoại (`<appDataDir>/brain/<conversation-id>/implementation_plan.md`) bằng `write_file` hoặc `edit_file`.
* **Cấu trúc rõ ràng**: Kế hoạch trong file cần trình bày mạch lạc (mục tiêu, các file bị ảnh hưởng, chi tiết thay đổi theo từng bước, phương án kiểm thử/verification, và các điểm cần lưu ý hoặc giả định).

---

## 2. Cấu Hình `ArtifactMetadata` Để Hỗ Trợ Review & Nút Proceed
Khi tạo hoặc cập nhật `implementation_plan.md`, **bắt buộc** truyền đầy đủ `ArtifactMetadata` để giao diện hiển thị file trên màn hình rộng, cho phép người dùng thêm comment trực tiếp và hiển thị nút **Proceed**:
* `UserFacing: true`
* `RequestFeedback: true`
* `Summary`: Mô tả ngắn gọn mục tiêu, phạm vi và các thay đổi chính của bản kế hoạch.

---

## 3. Tóm Tắt Ngắn Gọn Trong Khung Chat
* Sau khi tạo hoặc cập nhật `implementation_plan.md`, **không** chép lại toàn bộ nội dung kế hoạch vào tin nhắn chat.
* Chỉ cung cấp link tới file artifact kèm tóm tắt ngắn gọn và nêu các câu hỏi hoặc quyết định mở (nếu có) để người dùng tiện review.

---

## 4. Xử Lý Khi Đang Ở Plan Mode (`write_file` Bị Chặn)
* Trong mô hình 2 pha (`Planning` / `Execution`), `write_file` và `edit_file` có thể bị từ chối ở pha `Planning`. Tuyệt đối **không** lấy lý do đó để bỏ qua bước xuất file và in toàn bộ kế hoạch vào khung chat.
* Thay vào đó, hãy gọi `exit_plan_mode` với nội dung hand-off **chỉ giao đúng 1 nhiệm vụ** cho pha `Execution`:
  1. Gọi `write_file` (hoặc `edit_file`) để ghi toàn bộ kế hoạch vào `<appDataDir>/brain/<conversation-id>/implementation_plan.md` kèm `ArtifactMetadata: { UserFacing: true, RequestFeedback: true, Summary: "..." }`.
  2. Gửi tóm tắt ngắn gọn kèm link tới file artifact trong khung chat và **DỪNG LẠI** — tuyệt đối **không** sửa bất kỳ file mã nguồn nào trong workspace hay chạy lệnh làm thay đổi dữ liệu trước khi người dùng bấm **Proceed** hoặc phản hồi.

---

## 5. Chờ Xác Nhận Trước Khi Thực Thi
* Sau khi xuất `implementation_plan.md` với `RequestFeedback: true`, **dừng lại** và chờ người dùng bấm **Proceed** hoặc gửi comment/phản hồi trước khi chỉnh sửa mã nguồn hay chạy lệnh thay đổi workspace.
* Nếu người dùng góp ý hoặc chỉnh sửa yêu cầu, cập nhật lại chính file `implementation_plan.md` đó (vẫn giữ `UserFacing: true` và `RequestFeedback: true`) cho đến khi người dùng đồng ý thực thi.
