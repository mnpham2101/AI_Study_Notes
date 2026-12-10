# Làm Việc với Llama 3

## Giới Thiệu

Llama 3 là một mô hình ngôn ngữ lớn có trọng số mở. Bạn có thể tải xuống nó và chạy nó trên máy của mình.

Tại sao chạy nó cục bộ:

- **Quyền riêng tư và bảo mật**: các prompt và dữ liệu không bao giờ rời máy của bạn.
- **Chi phí**: không có phí API trên mỗi token.
- **Tùy chỉnh**: bạn kiểm soát mô hình, cài đặt của nó, và phiên bản của nó.

Hướng dẫn này sử dụng thư viện `llama-cpp-python` để chạy Llama 3 trong Python. Nó bao gồm:

- Tải xuống và cài đặt.
- Nhập mô hình và gửi một prompt cơ bản.
- Các trường hợp sử dụng: điều chỉnh các tham số, các prompt zero/one/multi-shot, đầu ra JSON, và các cuộc trò chuyện.

"Llama 3" là họ mô hình. Meta cũng phát hành các phiên bản sau (3.1, 3.2, 3.3). Mã ở đây hoạt động với bất kỳ mô hình chat nào ở định dạng GGUF.

Tham khảo:

- Meta Llama: <https://www.llama.com/>
- Thông báo Llama 3: <https://ai.meta.com/blog/meta-llama-3/>
- Tài liệu `llama-cpp-python`: <https://llama-cpp-python.readthedocs.io/>

---

## Tín Dụng

| Dự Án | Nhà Phát Triển | Vai Trò |
|---|---|---|
| **Llama 3** (mô hình) | **Meta AI** (Meta Platforms, Inc.) | Huấn luyện và phát hành các trọng số mô hình (tháng 4 năm 2024). Các kích thước bao gồm các tham số 8B và 70B. |
| **llama.cpp** | **Georgi Gerganov** và những người đóng góp mã nguồn mở | Công cụ C/C++ chạy LLMs hiệu quả trên CPU và GPU. Tạo định dạng GGUF. |
| **llama-cpp-python** | **Andrei Betlen** và những người đóng góp | Ràng buộc Python cho llama.cpp. |
| **Chuyển đổi GGUF** | Những nhà xuất bản cộng đồng trên Hugging Face (ví dụ Unsloth, bartowski, QuantFactory) | Chuyển đổi và lượng tử hóa các trọng số Llama 3 thành các tệp GGUF. |
| **Hugging Face** | Hugging Face, Inc. | Lưu trữ các tệp mô hình. |

Cấp phép:

- Llama 3 được phát hành dưới **Meta Llama 3 Community License**. Nó cho phép sử dụng thương mại với các điều kiện (ví dụ ghi công và chính sách sử dụng chấp nhận được).
- Đọc giấy phép trước khi bạn sử dụng hoặc phân phối lại mô hình.
- Văn bản giấy phép: <https://www.llama.com/llama3/license/>

---

## 1. Tải Xuống và Cài Đặt

**Khái Niệm Chính**

- **Trọng Số**: các tham số đã được huấn luyện của mô hình. Chúng là các tệp lớn.
- **GGUF**: một định dạng mô hình đơn tệp được sử dụng bởi llama.cpp. Nó lưu trữ các trọng số và siêu dữ liệu.
- **Lượng Tử Hóa**: lưu trữ các trọng số với ít bit hơn để tiết kiệm bộ nhớ. Ví dụ, `Q4_K_M` sử dụng khoảng 4 bit cho mỗi trọng số. Nó nhỏ hơn và nhanh hơn, với mất chất lượng nhỏ.
- **Mô Hình Instruct**: một biến thể Llama 3 được tinh chỉnh để theo hướng dẫn và trò chuyện. Sử dụng nó cho các ví dụ dưới đây.

Tài liệu: [llama-cpp-python – installation](https://llama-cpp-python.readthedocs.io/en/latest/#installation)

Các bước trong phần này:

1. Kiểm tra các yêu cầu.
2. Cài đặt thư viện.
3. Tải xuống mô hình.

### 1.1 Yêu Cầu

- Python 3.8 hoặc mới hơn.
- Trình biên dịch C/C++ và CMake, nếu pip phải xây dựng thư viện (Windows: Visual Studio Build Tools).
- Bộ nhớ: mô hình 8B ở `Q4_K_M` cần khoảng 5–6 GB RAM. GPU là tùy chọn.
- Không gian đĩa: khoảng 5 GB cho mô hình 8B ở `Q4_K_M`.

### 1.2 Cài Đặt Thư Viện

```bash
pip install llama-cpp-python
```

Nếu xây dựng không thành công, cài đặt một bánh xe CPU được xây dựng sẵn:

```bash
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Để hỗ trợ GPU, xem trang cài đặt cho CUDA, Metal, và các backend khác.

### 1.3 Tải Xuống Mô Hình

Tải xuống tệp GGUF từ Hugging Face.

```bash
pip install huggingface_hub
```

```python
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="bartowski/Meta-Llama-3-8B-Instruct-GGUF",
    filename="Meta-Llama-3-8B-Instruct-Q4_K_M.gguf",
)
print(model_path)  # đường dẫn cục bộ đến tệp .gguf
```

Ghi chú:

- Tên kho lưu trữ và tệp thay đổi. Kiểm tra danh sách tệp của kho lưu trữ cho tên chính xác.
- Các kho lưu trữ của chính Meta bị "cấm". Bạn phải chấp nhận giấy phép trên Hugging Face và đăng nhập bằng mã thông báo. Các kho lưu trữ GGUF cộng đồng thường không bị cấm.
- Ngoài ra, tải xuống tệp `.gguf` trong trình duyệt của bạn và giữ lại đường dẫn.

---

## 2. Nhập Mô Hình và Các Prompt Cơ Bản

**Khái Niệm Chính**

- `Llama` là lớp chính. Nó tải một mô hình GGUF vào bộ nhớ.
- `model_path` trỏ đến tệp `.gguf`.
- Gọi đối tượng, `llm(prompt)`, chạy một **hoàn thành văn bản**. Mô hình tiếp tục văn bản bạn cung cấp.
- Kết quả là từ điển Python.

Tài liệu: [llama-cpp-python – high-level API](https://llama-cpp-python.readthedocs.io/en/latest/api-reference/)

[Chi tiết hoàn chỉnh cung cấp trong tài liệu...]

---

## Tóm Tắt

| Nhiệm Vụ | Cách |
|---|---|
| Cài Đặt | `pip install llama-cpp-python` |
| Lấy Một Mô Hình | Tải xuống tệp `.gguf` từ Hugging Face |
| Tải | `Llama(model_path="...", n_ctx=2048)` |
| Prompt Cơ Bản | `llm("prompt")` sau đó `output["choices"][0]["text"]` |
| Điều Chỉnh Đầu Ra | `temperature`, `top_k`, `top_p`, `max_tokens` |
| Ít Shot | Đặt các ví dụ trong prompt |
| JSON | `create_chat_completion(..., response_format={"type": "json_object"})` |
| Cuộc Trò Chuyện | Gửi lại `system`, `user`, và `assistant` tin nhắn mỗi lượt |
