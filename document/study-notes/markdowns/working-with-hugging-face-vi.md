# Làm Việc với Hugging Face

## Giới Thiệu

Hugging Face là "nhà của cộng đồng AI". Nó là một nền tảng và một bộ thư viện mã nguồn mở để tìm, chia sẻ, và chạy các mô hình học máy và bộ dữ liệu.

Hướng dẫn này bao gồm:

- Những gì Hugging Face Hub cung cấp: các mô hình, bộ dữ liệu, và các khái niệm liên quan.
- Tải xuống một bộ dữ liệu và chạy một pipeline đầu tiên.
- Sử dụng các pipeline cho sinh thế hệ văn bản, tóm tắt, và phân loại văn bản.
- Sử dụng các lớp Auto để có nhiều điều khiển hơn, với ví dụ Q&A tài liệu.

Các tên mô hình và đầu ra được hiển thị bên dưới là minh họa. Các mô hình trên Hub thay đổi hoặc biến mất, và các điểm số thay đổi theo phiên bản thư viện, nên kiểm tra thẻ mô hình.

Tham khảo:

- Tài liệu Hub: <https://huggingface.co/docs/hub/index>
- Transformers: <https://github.com/huggingface/transformers>
- Bộ Dữ Liệu: <https://huggingface.co/docs/datasets>
- Nhà Cung Cấp Suy Luận: <https://huggingface.co/docs/inference-providers/en/index>

---

## 1. Khái Niệm và Tính Năng

Các bước trong phần này:

1. Cài đặt các thư viện.
2. Khám phá Hub, các mô hình, và các thẻ mô hình.
3. Tải các bộ dữ liệu.
4. Sử dụng thư viện Transformers, các pipeline, và các lớp Auto.
5. Chạy suy luận cục bộ hoặc với các nhà cung cấp.

### 1.1 Cài Đặt Các Thư Viện

```bash
pip install transformers datasets huggingface_hub pypdf torch
```

### 1.2 Hub, Các Mô Hình, và Thẻ Mô Hình

**Khái Niệm Chính**

- **Hub**: trang web <https://huggingface.co> lưu trữ các mô hình, bộ dữ liệu, và các ứng dụng demo (Spaces). Mỗi mục sống trong một kho lưu trữ dựa trên git.
- **Mô Hình**: một bộ trọng số đã được huấn luyện cộng với cấu hình, được xây dựng cho một nhiệm vụ như sinh thế hệ văn bản hoặc phân loại. Các mô hình được đặt tên `owner/name`, ví dụ `openai-community/gpt2`.
- **Thẻ Mô Hình**: README của kho mô hình. Nó nêu ra nhiệm vụ dự định, dữ liệu huấn luyện, giới hạn, và mã ví dụ. Đọc nó trước khi bạn sử dụng một mô hình.
- **Nhiệm Vụ**: loại công việc mà một mô hình làm, chẳng hạn như `text-generation`, `summarization`, `text-classification`, hoặc `question-answering`. Bạn có thể lọc các mô hình theo nhiệm vụ trên Hub.
- **Mô Hình Được Đào Tạo Trước**: một mô hình đã được ai đó huấn luyện. Bạn tải xuống và sử dụng nó, hoặc tinh chỉnh nó cho dữ liệu của bạn.

Tài liệu: [Hub documentation](https://huggingface.co/docs/hub/index) · [Models](https://huggingface.co/models)

### 1.3 Bộ Dữ Liệu

**Khái Niệm Chính**

- **Bộ Dữ Liệu**: một tập hợp các ví dụ (hàng) với các tính năng được đặt tên (cột), được lưu trữ trên Hub. Các ví dụ là văn bản, âm thanh, hình ảnh, hoặc bảng.
- **Thư viện `datasets`**: tải xuống một bộ dữ liệu, lưu vào bộ nhớ cache, và cho phép bạn lọc và cắt nó.
- **Chia Tách**: một phần được đặt tên của một bộ dữ liệu, thường là `train`, `validation`, và `test`.
- **Apache Arrow**: định dạng bộ nhớ theo cột thư viện sử dụng. Nó nhanh và được ánh xạ bộ nhớ, nên một bộ dữ liệu lớn không phải vừa trong RAM.
- Thư viện cũng hoạt động với các định dạng dữ liệu thông thường như CSV, JSON, và Parquet.

Tài liệu: [Datasets on the Hub](https://huggingface.co/datasets) · [Loading a dataset](https://huggingface.co/docs/datasets/loading) · [Apache Arrow](https://arrow.apache.org/overview/)

[Chi tiết hoàn chỉnh cung cấp trong tài liệu...]

---

## Tóm Tắt

| Nhiệm Vụ | Mã |
|---|---|
| Cài Đặt | `pip install transformers datasets huggingface_hub pypdf torch` |
| Tải một Bộ Dữ Liệu | `load_dataset("owner/name", split="train")` |
| Lọc / Cắt một Bộ Dữ Liệu | `data.filter(fn)`, `data.select(range(n))` |
| Chạy một Mô Hình Cục Bộ | `pipeline(task=..., model=...)` |
| Chạy một Mô Hình Được Lưu Trữ | `InferenceClient(provider=..., api_key=...)` |
| Sinh Thế Hệ Văn Bản | `task="text-generation"`, `max_new_tokens`, `num_return_sequences` |
| Tóm Tắt | `task="summarization"`, `min_new_tokens`, `max_new_tokens` |
| Phân Loại Văn Bản | `task="text-classification"` |
| Phân Loại với Nhãn Của Bạn | `task="zero-shot-classification"`, `classifier(text, categories)` |
| Trả Lời Từ Tài Liệu | `task="question-answering"`, `question=`, `context=` |
| Điều Khiển Toàn Phần | `AutoModelFor<Task>`, `AutoTokenizer`, `.from_pretrained()` |
