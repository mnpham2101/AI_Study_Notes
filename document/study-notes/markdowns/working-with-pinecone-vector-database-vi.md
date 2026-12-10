# Làm Việc với Pinecone (Cơ Sở Dữ Liệu Vector Được Quản Lý)

## Giới Thiệu

**Pinecone** là một **cơ sở dữ liệu vector được quản lý (đám mây)**. Bạn không cài đặt hoặc chạy máy chủ cơ sở dữ liệu. Bạn tạo một tài khoản, nhận khóa API, và gọi Pinecone qua mạng bằng ứng dụng khách Python. Hướng dẫn này sử dụng nó với các mô hình embedding OpenAI từ [working-with-openai-embeddings.md](working-with-openai-embeddings.md) và theo cùng cấu trúc như [working-with-chroma-vector-database.md](working-with-chroma-vector-database.md). Các ý tưởng chung (tại sao cơ sở dữ liệu vector, siêu dữ liệu, tìm kiếm ANN) được giải thích ở đó và không được lặp lại ở đây.

Nó bao gồm:

- Các khái niệm riêng của Pinecone: tổ chức, dự án, chỉ mục, không gian tên, bản ghi.
- Các chỉ mục dựa trên Pod và không máy chủ.
- Cài đặt, kết nối, tạo chỉ mục, thêm, cập nhật, xóa, truy vấn, tìm nạp, lọc, và kiểm tra.
- So sánh với Chroma.

Tham khảo:

- Tài liệu Pinecone: <https://docs.pinecone.io/>
- Python SDK: <https://github.com/pinecone-io/pinecone-python-client>

---

### Các Khái Niệm Do Pinecone Giới Thiệu

| Khái Niệm | Nó là gì | Ý tưởng Chroma Gần Nhất |
|---|---|---|
| **Tổ Chức** | Tài khoản cấp cao nhất. Sở hữu tính lên hóa đơn, thành viên, và dự án. | không (Chroma không có tài khoản khi chạy cục bộ) |
| **Dự Án** | Nhóm chỉ mục và khóa API bên trong tổ chức. Thường là một cho mỗi ứng dụng hoặc môi trường (dev, prod). | không |
| **Chỉ Mục** | Đơn vị lưu trữ chính. Nó giữ các vector và phục vụ các truy vấn. Cố định `dimension` và `metric`. | collection |
| **Không Gian Tên** | Phân vùng **bên trong** một chỉ mục. Các truy vấn chạy với một không gian tên tại một thời điểm. | không (sử dụng các bộ sưu tập riêng biệt hoặc bộ lọc siêu dữ liệu) |
| **Bản Ghi** | Một mục được lưu trữ: `id`, `values` (vector), và `metadata` tùy chọn. | item |

#### Hệ Thống Phân Cấp

```
Tổ Chức
└── Dự Án                      (Khóa API thuộc một dự án)
    └── Chỉ Mục                    (kích thước + số liệu + spec, cố định khi tạo)
        ├── Không Gian Tên "books"
        │   ├── Bản Ghi  id="b1"  values=[...]  metadata={...}
        │   └── Bản Ghi  id="b2"  ...
        └── Không Gian Tên "movies"
            └── Bản Ghi  id="m1"  ...
```

Cách nó được sử dụng:

1. **Tổ Chức**: bạn đăng ký một lần. Đây là nơi bạn quản lý hóa đơn và mời mọi người.
2. **Dự Án**: tạo một cho mỗi ứng dụng hoặc môi trường. Một **khóa API được gắn với một dự án** và chỉ có thể thấy các chỉ mục của dự án đó.
3. **Chỉ Mục**: tạo một cho mỗi loại vector. Tất cả các bản ghi trong một chỉ mục phải có **cùng kích thước** (1536 cho `text-embedding-3-small`) và được so sánh với cùng một **số liệu**.
4. **Không Gian Tên**: chia một chỉ mục thành các nhóm, ví dụ một cho mỗi khách hàng, mỗi ngôn ngữ, hoặc mỗi loại tài liệu. Một truy vấn tìm kiếm **một không gian tên duy nhất**, nên dữ liệu trong các không gian tên khác không bao giờ bị chạm. Các không gian tên được tạo tự động trên upsert đầu tiên. Nếu bạn không cung cấp một cái, bản ghi đi vào không gian tên mặc định (`""`).
5. **Bản Ghi**: vector và siêu dữ liệu của nó. ID bản ghi là duy nhất **bên trong một không gian tên**.

#### Chỉ Mục so với Không Gian Tên

| | Chỉ Mục | Không Gian Tên |
|---|---|---|
| Được tạo bằng | `create_index()` (mất vài giây đến vài phút) | Tự động, bằng cách upsert vào nó |
| Kích thước và số liệu | Đặt khi tạo. Không thể thay đổi. | Di thừa từ chỉ mục |
| Chi phí | Mỗi chỉ mục là một đơn vị có thể tính hóa đơn và kế hoạch giới hạn bao nhiêu bạn có thể có. | Miễn phí để thêm nhiều cái |
| Tốt nhất cho | Các mô hình embedding hoặc kích thước khác nhau | Phân tách dữ liệu chia sẻ một mô hình: đối tượng, ngôn ngữ, môi trường |

Mẹo: cho một ứng dụng đa người dùng, sử dụng **một chỉ mục có một không gian tên cho mỗi người dùng**. Nó cách ly dữ liệu và tránh tạo nhiều chỉ mục.

#### Không Máy Chủ so với Dựa Trên Pod

Một chỉ mục chạy trên một trong hai kiến ​​trúc. Bạn chọn nó với đối số `spec` khi bạn tạo chỉ mục.

| | Không Máy Chủ | Dựa Trên Pod |
|---|---|---|
| Dung Lượng | Mở rộng tự động. Không có kích thước. | Bạn chọn loại pod (`p1`, `p2`, `s1`), kích thước, số lượng pod và bản sao. |
| Hóa Đơn | Trả tiền cho lưu trữ và cho các hoạt động đọc/ghi được sử dụng. | Trả tiền cho các pod chạy, cho dù được sử dụng hay không. |
| Thiết Lập | `ServerlessSpec(cloud, region)` | `PodSpec(environment, pod_type, pods, replicas)` |
| Không Gian Tên | Được hỗ trợ | Được hỗ trợ |
| Tính Nhất Quán | Cuối cùng nhất quán: một bản ghi có thể mất một lúc để hiển thị trong truy vấn và tìm nạp. | Cũng cuối cùng nhất quán. |
| Kế Hoạch Miễn Phí | Có sẵn | Không có sẵn |
| Tình Trạng | **Khuyến Nghị mặc định.** Nhận tính năng mới trước tiên. | Tùy chọn cũ hơn. Chỉ sử dụng nếu bạn cần dung lượng cố định và có thể dự đoán. |

Hướng dẫn này sử dụng **không máy chủ**. Chi tiết về kế hoạch, khu vực, và giới hạn thay đổi theo thời gian. Kiểm tra trang giá cả và giới hạn hiện tại trước khi dựa vào chúng.

---

## 1. Làm Việc với Pinecone

**Khái niệm chính**

- **`Pinecone`**: đối tượng khách. Nó quản lý các chỉ mục (tạo, liệt kê, mô tả, xóa).
- **`Index`**: xử lý một chỉ mục. Nó quản lý các bản ghi (upsert, truy vấn, tìm nạp, cập nhật, xóa).
- **Bản Ghi**: `id`, `values`, `metadata`.
- **Bạn cung cấp các vector.** Một chỉ mục Pinecone đơn giản không gọi mô hình embedding cho bạn. Tạo các embeddings trước (ví dụ với OpenAI) và gửi các số. (Pinecone cũng cung cấp các chỉ mục có các mô hình embedding được lưu trữ. Xem ghi chú trong 1.3.)

Tài liệu: [Pinecone – Quickstart](https://docs.pinecone.io/guides/get-started/quickstart)

Các bước trong phần này:

1. Cài đặt SDK và nhận khóa API.
2. Kết nối với cơ sở dữ liệu.
3. Tạo một chỉ mục.
4. Xóa chỉ mục.
5. Kiểm tra các bản ghi.
6. Thêm dữ liệu.
7. Cập nhật và xóa.
8. Truy vấn và tìm nạp.
9. Lọc với siêu dữ liệu.
10. Chạy tìm kiếm semantic từ đầu đến cuối (OpenAI + Pinecone).

### 1.1 Cài Đặt và Nhận Khóa API

Yêu cầu: Python 3 gần đây (kiểm tra trang SDK cho mức tối thiểu hiện tại).

```bash
pip install pinecone openai
```

Kiểm tra cài đặt:

```python
import pinecone

print(pinecone.__version__)
```

**Nhận Khóa API**

1. Đăng ký tại <https://app.pinecone.io/>. Điều này tạo tổ chức của bạn và một dự án đầu tiên.
2. Trong bảng điều khiển, mở dự án của bạn và đi tới **API Keys**.
3. Tạo một khóa (hoặc sao chép khóa mặc định) và lưu trữ nó một cách an toàn.

Đặt khóa trong môi trường, không bao giờ trong mã hoặc git:

```bash
# macOS / Linux
export PINECONE_API_KEY="pcsk_..."
export OPENAI_API_KEY="sk-..."

# Windows PowerShell
$env:PINECONE_API_KEY = "pcsk_..."
$env:OPENAI_API_KEY = "sk-..."
```

Ghi chú:

- Khóa thuộc về **một dự án**. Một dự án khác cần khóa riêng của nó.
- Một khóa bạn mất không thể được đọc lại. Tạo một cái mới.
- Pinecone không có chế độ cục bộ. Mọi cuộc gọi đi tới đám mây, nên bạn cần truy cập Internet và một tài khoản.

### 1.2 Kết Nối với Cơ Sở Dữ Liệu

**Khái niệm chính**

- `Pinecone(api_key=...)` tạo ứng dụng khách. Nếu bạn bỏ qua `api_key`, nó đọc `PINECONE_API_KEY`.
- Ứng dụng khách hoạt động ở **mức dự án**. Để làm việc với các bản ghi, lấy xử lý `Index` từ nó.

Tài liệu: [Pinecone – Python SDK](https://docs.pinecone.io/reference/python-sdk)

```python
import os
from pinecone import Pinecone

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])   # hoặc Pinecone() để sử dụng env var

print(pc.list_indexes().names())       # tên các chỉ mục hiện có; [] nếu không có
```

So sánh với Chroma:

- Không có `heartbeat()`. Lệnh gọi `list_indexes()` thành công cho thấy khóa hoạt động.
- Khóa sai tăng lỗi xác thực trên lệnh gọi đầu tiên, không phải khi bạn tạo ứng dụng khách.

---

Tóm tắt hoàn chỉnh cho phần 1 được cung cấp trong phần tóm tắt cuối cùng...

