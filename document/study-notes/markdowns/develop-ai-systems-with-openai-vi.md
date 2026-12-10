# Phát Triển Hệ Thống AI với OpenAI

## Giới Thiệu

OpenAI để lộ các mô hình của nó thông qua một REST API. SDK Python chính thức bọc API đó.

Hướng dẫn này bao gồm ba điều cơ bản:

- Kết nối và xác thực.
- Gửi các prompt và quản lý các cuộc trò chuyện.
- Gọi các hàm của bạn (công cụ) từ mô hình.

Tất cả các ví dụ sử dụng **API Hoàn Thành Trò Chuyện**. **API Phản Hồi** mới của OpenAI cung cấp các tính năng tương tự. Tên mô hình (chẳng hạn như `gpt-4o-mini`) thay đổi theo thời gian, nên kiểm tra danh sách mô hình.

Tham khảo:

- Tham chiếu API: <https://platform.openai.com/docs/api-reference>
- Hướng dẫn: <https://platform.openai.com/docs/guides>

---

## 1. Kết Nối với OpenAI

**Khái Niệm Chính**

- **Điểm Cuối**: URL HTTPS mà SDK gọi. Mặc định là `https://api.openai.com/v1`.
- **Client**: đối tượng SDK giữ thông tin xác thực của bạn và gửi yêu cầu.
- **Mô Hình**: tên mô hình bạn chuyển với mỗi yêu cầu.

Tài liệu: [API reference – Introduction](https://platform.openai.com/docs/api-reference/introduction)

```python
from openai import OpenAI

client = OpenAI()  # đọc OPENAI_API_KEY từ môi trường
```

Các bước trong phần này:

1. Cài đặt SDK.
2. Thiết lập xác thực và khóa API.

### 1.1 Cài Đặt SDK

```bash
pip install openai
```

### 1.2 Xác Thực và Khóa API

**Khái Niệm Chính**

- **Khóa API**: một chuỗi bí mật xác định dự án của bạn. Tạo một trong bảng điều khiển OpenAI.
- **Mã Thông Báo Người Mang**: SDK gửi khóa trong tiêu đề `Authorization: Bearer <key>` HTTP.
- **Các ID Tổ Chức / Dự Án**: tùy chọn. Chúng định tuyến mức sử dụng và hóa đơn đến một tổ chức hoặc dự án cụ thể.
- **Hóa Đơn**: mức sử dụng API được tính lệ phí riêng biệt từ các đăng ký ChatGPT.

Tài liệu: [API reference – Authentication](https://platform.openai.com/docs/api-reference/authentication)

**Thực Hành Tốt Nhất**

- Không bao giờ mã hóa cứng khóa hoặc commit chúng lên git.
- Tải khóa từ các biến môi trường hoặc trình quản lý bí mật.
- Không bao giờ để lộ khóa trong mã trình duyệt hoặc di động.
- Xoay khóa ngay lập tức nếu nó bị rò rỉ.

Đặt khóa trong shell của bạn:

```bash
# macOS / Linux
export OPENAI_API_KEY="sk-..."

# Windows PowerShell
$env:OPENAI_API_KEY = "sk-..."
```

Hoặc chuyển nó rõ ràng:

```python
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    # organization="org_...",  # tùy chọn
    # project="proj_...",      # tùy chọn
)
```

[Các ví dụ hoàn chỉnh cung cấp trong tài liệu...]

---

## 3. Gọi Hàm

**Khái Niệm Chính**

- **Gọi Hàm (công cụ)**: cho phép mô hình yêu cầu mã của bạn chạy một hàm.
- **Định Nghĩa Công Cụ**: một JSON Schema mô tả tên, mục đích, và các tham số của hàm.
- **Lệnh Gọi Công Cụ**: yêu cầu của mô hình chạy một hàm với các đối số cụ thể. Mô hình **không** chạy hàm.
- **Kết Quả Công Cụ**: đầu ra bạn gửi lại nên mô hình có thể viết câu trả lời cuối cùng.
- `tool_choice` kiểm soát xem mô hình có thể, phải, hay không được phép gọi một công cụ.

Tài liệu: [Function calling guide](https://platform.openai.com/docs/guides/function-calling) · [Chat Completions – tools](https://platform.openai.com/docs/api-reference/chat/create#chat-create-tools)

[Chi tiết hoàn chỉnh về gọi hàm cung cấp trong tài liệu...]

---

## Tóm Tắt

| Nhiệm Vụ | Lệnh Gọi API |
|---|---|
| Cài Đặt | `pip install openai` |
| Xác Thực | `OpenAI()` với `OPENAI_API_KEY` |
| Prompt Duy Nhất | `client.chat.completions.create(messages=[...])` |
| Đặt Hành Động | tin nhắn vai trò `system` |
| Tiếp Tục Trò Chuyện | Thêm tin nhắn `assistant` và `user`, gửi lại lịch sử |
| Nhiều Yêu Cầu | `asyncio.gather` hoặc Batch API |
| Giới Hạn Token | `max_completion_tokens`, cắt lịch sử, đếm `tiktoken` |
| Gọi Mã Của Bạn | `tools=[...]` và tin nhắn vai trò `tool` |
