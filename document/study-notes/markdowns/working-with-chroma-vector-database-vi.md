# Làm Việc với Chroma (Cơ Sở Dữ Liệu Embedding)

## Giới Thiệu

**Cơ sở dữ liệu embedding**, còn được gọi là **cơ sở dữ liệu vector**, lưu trữ các vector embedding và tìm những cái gần nhất với một vector truy vấn. **Chroma** là một cơ sở dữ liệu vector mã nguồn mở với ứng dụng khách Python. Hướng dẫn này sử dụng nó cùng với các mô hình embedding OpenAI từ [working-with-openai-embeddings.md](working-with-openai-embeddings.md).

Nó bao gồm:

- Tại sao cơ sở dữ liệu embedding là cần thiết.
- Siêu dữ liệu và cách nó khác với các vector và văn bản.
- Cơ sở dữ liệu NoSQL và SQL, và tại sao NoSQL phù hợp với embeddings.
- Cài đặt Chroma.
- Kết nối, tạo bộ sưu tập, thêm dữ liệu, truy vấn, lọc, cập nhật, và xóa.

Tham khảo:

- Tài liệu Chroma: <https://docs.trychroma.com/>
- Nguồn Chroma: <https://github.com/chroma-core/chroma>

---

### Tại sao cơ sở dữ liệu embedding là cần thiết

#### Quy trình embeddings cơ bản (không có cơ sở dữ liệu)

Đây là quy trình từ ghi chú embeddings OpenAI.

![Quy trình embeddings cơ bản: tài liệu và truy vấn đi qua mô hình embeddings, các embeddings được so sánh bằng độ tương tự, và kết quả được trả về](../images/basic-embeddings-flow.svg)

1. **Tài liệu** được gửi tới **mô hình embeddings**, trả về một vector cho mỗi văn bản.
2. **Truy vấn** đi qua cùng một mô hình và trở thành một vector.
3. **Độ tương tự** so sánh vector truy vấn với mỗi vector tài liệu. Trong ghi chú này là `find_n_closest()`: nó tính toán cosine distance cho mỗi mục và sắp xếp chúng.
4. **Kết quả** là các mục gần nhất.

Điều này hoạt động cho một số ít văn bản. Nó có giới hạn:

| Giới hạn | Hiệu ứng |
|---|---|
| Các vector sống trong một biến Python | Chúng bị mất khi chương trình kết thúc. Bạn trả tiền để nhúng các văn bản giống nhau lại. |
| Mỗi tìm kiếm so sánh truy vấn với **tất cả** các vector | Thời gian tìm kiếm tăng lên với số lượng mục. Điều này quá chậm cho hàng ngàn hoặc hàng triệu mục. |
| Các vector, văn bản, và các trường bổ sung là các danh sách riêng biệt | Bạn phải giữ chúng đồng bộ theo chỉ mục tự mình. |
| Không lọc | Bạn không thể nói "chỉ các sản phẩm dưới 50 USD" bên trong tìm kiếm. |
| Không cập nhật hoặc xóa | Để thay đổi một mục, bạn xây dựng lại các danh sách. |

#### Quy trình với cơ sở dữ liệu embedding

Cơ sở dữ liệu vector sửa các giới hạn này. Bạn nhúng các tài liệu **một lần**, lưu trữ chúng, và sau đó chạy nhiều truy vấn với dữ liệu được lưu trữ.

![Quy trình với cơ sở dữ liệu vector: các tài liệu được nhúng và lưu trữ trong cơ sở dữ liệu vector, ứng dụng gửi một truy vấn, và cơ sở dữ liệu trả về các mục gần nhất](../images/vector-database-flow.svg)

Cơ sở dữ liệu thêm:

- **Lưu trữ**: các vector, văn bản ban đầu, và siêu dữ liệu được lưu cùng nhau và có thể được lưu giữ trên đĩa.
- **Lập chỉ mục**: một chỉ mục (Chroma sử dụng HNSW) tìm **xấp xỉ** các vector gần nhất mà không cần so sánh với mọi cái. Điều này được gọi là tìm kiếm hàng xóm gần nhất xấp xỉ (ANN).
- **Lọc**: kết hợp tìm kiếm độ tương tự với các điều kiện trên siêu dữ liệu.
- **Quản lý**: thêm, cập nhật, và xóa mục mà không cần xây dựng lại mọi thứ.
- **Embedding khi bay**: nếu bạn cung cấp cho bộ sưu tập một hàm embedding, bạn chuyển văn bản thuần túy và nó tạo các vector cho bạn.

---

### Siêu dữ liệu và không phải siêu dữ liệu

Mỗi mục trong bộ sưu tập có thể giữ tối đa bốn thứ:

| Phần | Nó là gì | Ví dụ |
|---|---|---|
| `id` | Một chuỗi duy nhất xác định mục. | `"p1"` |
| `document` | Văn bản ban đầu. | `"Lightweight laptop with 16 GB RAM"` |
| `embedding` | Vector được tạo từ tài liệu. | `[0.012, -0.045, ...]` |
| `metadata` | Một từ điển các sự thật bổ sung về mục. | `{"category": "computers", "price": 899}` |

**Không phải siêu dữ liệu** (vector và văn bản) mô tả **ý nghĩa** của mục. Đó là những gì tìm kiếm độ tương tự sử dụng.

**Siêu dữ liệu** mô tả **sự thật** về mục: danh mục, giá cả, ngày, tác giả, nguồn. Nó không được sử dụng để tính toán độ tương tự. Nó được sử dụng để **lọc**, và để hiển thị thông tin bổ sung bên cạnh kết quả.

| | Không có siêu dữ liệu | Với siêu dữ liệu |
|---|---|---|
| Tìm kiếm | Các mục gần nhất chỉ theo ý nghĩa. | Các mục gần nhất theo ý nghĩa **và** phù hợp các điều kiện (ví dụ `category == "computers"`). |
| Lọc | Truy vấn trước, sau đó lọc các kết quả trong Python. Bạn có thể mất các kết quả tốt và nhận ít hơn `n` kết quả. | Cơ sở dữ liệu lọc trong quá trình tìm kiếm. Bạn nhận `n` kết quả đều phù hợp. |
| Hiển thị kết quả | Chỉ văn bản. | Văn bản cộng với giá, danh mục, liên kết, v.v. |
| Cập nhật | Thay đổi tài liệu để thay đổi bất cứ điều gì. | Thay đổi một trường mà không cần tái embedding. |

Ghi chú:

- Các giá trị siêu dữ liệu phải là các loại đơn giản: chuỗi, số nguyên, số thực, hoặc boolean.
- Siêu dữ liệu **không được nhúng**. Nếu một sự thật phải ảnh hưởng đến độ tương tự, hãy bao gồm nó trong văn bản tài liệu.

---

### Cơ sở dữ liệu NoSQL và SQL

| | SQL (quan hệ) | NoSQL |
|---|---|---|
| Mô hình dữ liệu | Bảng có cột cố định và hàng. | Linh hoạt: tài liệu, khóa-giá trị, đồ thị, hoặc vector. |
| Lược đồ | Được xác định trước. Các thay đổi cần một phép di chuyển. | Linh hoạt hoặc không. Mỗi mục có thể có các trường khác nhau. |
| Truy vấn điển hình | Các điều kiện chính xác: `WHERE price < 50`, nối bảng. | Phụ thuộc vào loại: tìm kiếm theo khóa, tìm kiếm tài liệu, hoặc hàng xóm gần nhất. |
| Mở rộng | Thường là dọc (máy lớn hơn). | Thường là ngang (nhiều máy hơn). |
| Ví dụ | PostgreSQL, MySQL, SQLite. | MongoDB, Redis, Neo4j, Chroma. |

**Tại sao NoSQL được sử dụng cho cơ sở dữ liệu embedding**

- **Loại truy vấn khác.** SQL trả lời "những hàng nào bằng giá trị này?" Cơ sở dữ liệu embedding trả lời "những mục nào **gần nhất** với vector này?" Không có kết quả chính xác. Nó cần một chỉ mục vector (chẳng hạn như HNSW), không phải chỉ mục B-tree được sử dụng để tìm kiếm chính xác.
- **Loại dữ liệu khác.** Embedding là một mảng hàng trăm hoặc hàng ngàn số float (1536 cho `text-embedding-3-small`). Nó không phù hợp một cách tự nhiên trong một cột quan hệ, và so sánh mảng không phải là một hoạt động SQL bình thường.
- **Siêu dữ liệu linh hoạt.** Các mục trong một bộ sưu tập có thể mang các trường siêu dữ liệu khác nhau. Không cần thiết kế lại bảng.
- **Dễ hơn để mở rộng.** Các bộ sưu tập hàng triệu vector có thể được chia thành các máy.

Cảnh báo:

- "NoSQL" mô tả mô hình dữ liệu, không phải công cụ lưu trữ. Chính Chroma giữ siêu dữ liệu của nó trong tệp SQLite khi bạn lưu giữ nó trên đĩa.
- Cơ sở dữ liệu SQL cũng có thể thực hiện tìm kiếm vector thông qua các tiện ích (ví dụ `pgvector` cho PostgreSQL). Chroma là một cơ sở dữ liệu vector chuyên dụng và đơn giản hơn cho các dự án nhỏ.

---

## 1. Làm Việc với Chroma

**Khái niệm chính**

- **Client**: đối tượng kết nối với cơ sở dữ liệu Chroma.
- **Bộ sưu tập**: một nhóm các mục được đặt tên, tương tự như một bảng. Tất cả các mục trong một bộ sưu tập nên được nhúng với **cùng một mô hình**.
- **Mục**: một `id`, một `document`, một `embedding`, và `metadata` tùy chọn.
- **Hàm embedding**: mã biến văn bản thành vector. Bộ sưu tập gọi nó cho bạn khi bạn chuyển văn bản.

Tài liệu: [Chroma – Bắt đầu](https://docs.trychroma.com/docs/overview/getting-started)

Các bước trong phần này:

1. Cài đặt Chroma.
2. Kết nối với cơ sở dữ liệu.
3. Tạo bộ sưu tập.
4. Lưu giữ, quản lý, và xóa các bộ sưu tập.
5. Kiểm tra và truy xuất.
6. Thêm dữ liệu.
7. Cập nhật và xóa.
8. Truy vấn.
9. Lọc với siêu dữ liệu.

### 1.1 Cài đặt Chroma

Yêu cầu: Python 3.9 trở lên.

```bash
pip install chromadb
```

Kiểm tra cài đặt:

```python
import chromadb

print(chromadb.__version__)
```

Hàm embedding OpenAI được sử dụng trong hướng dẫn này cần gói `openai` và khóa API của bạn trong môi trường:

```bash
pip install openai
```

```bash
# macOS / Linux
export OPENAI_API_KEY="sk-..."

# Windows PowerShell
$env:OPENAI_API_KEY = "sk-..."
```

Ghi chú:

- Nếu `pip` không thành công khi xây dựng các bánh xe (ví dụ cho `chroma-hnswlib` hoặc `grpcio`), một bánh xe được xây dựng sẵn không có sẵn cho phiên bản Python của bạn. Sử dụng phiên bản Python có bánh xe, hoặc cài đặt công cụ xây dựng C++ (Windows: Visual Studio Build Tools).
- Không có hàm embedding, Chroma sử dụng một mô hình nhỏ mặc định (`all-MiniLM-L6-v2`) và tải xuống nó khi sử dụng lần đầu. Hướng dẫn này sử dụng OpenAI thay thế, nên các vector khớp với các ghi chú khác.

### 1.2 Kết nối với cơ sở dữ liệu

**Khái niệm chính**

- **Client trong bộ nhớ**: dữ liệu sống trong RAM và biến mất khi chương trình kết thúc. Tốt cho các thử nghiệm.
- **Client bền vững**: dữ liệu được lưu trong một thư mục trên đĩa và được tải lại lần sau.
- **Client HTTP**: kết nối với máy chủ Chroma chạy ở nơi khác.

Tài liệu: [Chroma – Clients](https://docs.trychroma.com/docs/run-chroma/clients)

```python
import chromadb

# Trong bộ nhớ: dữ liệu bị mất khi chương trình kết thúc
client = chromadb.EphemeralClient()

# Bền vững: dữ liệu được lưu trong thư mục "./chroma_db"
client = chromadb.PersistentClient(path="./chroma_db")

# Máy chủ: kết nối với máy chủ Chroma chạy
client = chromadb.HttpClient(host="localhost", port=8000)
```

Bắt đầu máy chủ cục bộ trong một terminal nếu bạn sử dụng `HttpClient`:

```bash
chroma run --path ./chroma_db
```

Kiểm tra kết nối:

```python
print(client.heartbeat())   # một số nếu cơ sở dữ liệu phản hồi
```

Mẹo:

- Sử dụng `PersistentClient` cho hầu hết các ghi chú và các dự án nhỏ. Phần còn lại của hướng dẫn này sử dụng nó.
- Không commit thư mục `chroma_db` vào git.

### 1.3 Tạo bộ sưu tập

**Khái niệm chính**

- `create_collection()` tạo một bộ sưu tập mới. Nó không thành công nếu tên đã tồn tại.
- `get_or_create_collection()` trả về bộ sưu tập nếu nó tồn tại, nếu không thì tạo nó. Sử dụng nó trong các kịch bản bạn chạy nhiều hơn một lần.
- **Hàm embedding** quyết định cách văn bản trở thành vector.
- **Số liệu khoảng cách** quyết định cách đo độ gần gũi. Mặc định là `l2` (khoảng cách Euclidean bình phương). Sử dụng `cosine` để khớp với ghi chú về embeddings OpenAI.

Tài liệu: [Chroma – Collections](https://docs.trychroma.com/docs/collections/create-get-delete) · [Configure a collection](https://docs.trychroma.com/docs/collections/configure)

```python
import chromadb.utils.embedding_functions as embedding_functions

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key_env_var="OPENAI_API_KEY",       # tên biến môi trường
    model_name="text-embedding-3-small",
)

collection = client.get_or_create_collection(
    name="products",
    embedding_function=openai_ef,
    configuration={"hnsw": {"space": "cosine"}},   # sử dụng cosine distance
)
```

| Đối số | Nó làm gì |
|---|---|
| `name` | Tên bộ sưu tập. Nó phải là duy nhất trong cơ sở dữ liệu. |
| `embedding_function` | Biến văn bản thành vector, cho `add()` và `query()`. |
| `configuration={"hnsw": {"space": ...}}` | Số liệu khoảng cách: `"l2"` (mặc định), `"ip"` (sản phẩm bên trong), hoặc `"cosine"`. |

Ghi chú:

- Số liệu khoảng cách được khóa khi bộ sưu tập được tạo. Tạo một bộ sưu tập mới để thay đổi nó.
- Các phiên bản Chroma cũ đặt số liệu với `metadata={"hnsw:space": "cosine"}`; kiểm tra tài liệu cho phiên bản của bạn.
- Cosine distance là `1 - cosine similarity`: nhỏ hơn có nghĩa là gần hơn, như trong ghi chú embeddings OpenAI.

### 1.4 Lưu giữ và quản lý các bộ sưu tập

**Khái niệm chính**

- Với `PersistentClient`, dữ liệu được lưu trên đĩa tự động. Mở cùng `path` sau để đọc nó lại.
- Quản lý các bộ sưu tập với ứng dụng khách.
- Các cuộc gọi cấp bộ sưu tập đến trước trong hướng dẫn này. Các ví dụ dữ liệu trong 1.5 đến 1.9 sử dụng bộ sưu tập `products` từ 1.3, nên chạy `delete_collection()` **cuối cùng**, khi bạn kết thúc.

```python
# Sau đó, trong một chương trình mới
client = chromadb.PersistentClient(path="./chroma_db")

# Liệt kê các bộ sưu tập (tên có trong kết quả)
print(client.list_collections())

# Mở một bộ sưu tập hiện có. Cung cấp cùng hàm embedding.
collection = client.get_collection(name="products", embedding_function=openai_ef)
print(collection.count())

# Xóa toàn bộ bộ sưu tập
client.delete_collection(name="products")
```

Mẹo:

- Hàm embedding **không được lưu** với dữ liệu. Chuyển cùng một hàm và mô hình lại khi bạn mở bộ sưu tập. Một mô hình khác nhau cung cấp các vector không thể so sánh được.
- Để bắt đầu lại trong một kịch bản, gọi `delete_collection()` trước hoặc sử dụng một thư mục mới.

### 1.5 Kiểm tra và truy xuất

**Khái niệm chính**

- Các ví dụ giả định năm sản phẩm từ 1.6 đã có trong bộ sưu tập. Trên một bộ sưu tập trống `count()` là 0 và `get()` trả về danh sách trống.
- `get()` đọc các mục **không có** tìm kiếm độ tương tự: theo id, theo bộ lọc, hoặc tất cả mục.
- `count()` trả về số lượng mục được lưu trữ.
- `peek()` hiển thị các mục đầu tiên.
- Không giống `query()`, `get()` trả về danh sách phẳng, không phải danh sách các danh sách.

```python
print(collection.count())            # số lượng mục được lưu trữ

print(collection.peek(2))            # 2 mục đầu tiên

# Lấy theo id
item = collection.get(ids=["p3"], include=["documents", "metadatas"])
print(item["documents"][0])          # danh sách phẳng: chỉ mục 0 là mục

# Lấy theo bộ lọc siêu dữ liệu
cheap = collection.get(where={"price": {"$lt": 100}})
print(cheap["ids"])                  # ['p4', 'p5'] cho năm sản phẩm từ 1.6

# Bao gồm vector được lưu trữ
with_vector = collection.get(ids=["p1"], include=["embeddings"])
print(len(with_vector["embeddings"][0]))   # 1536
```

**`get()` so với `query()`**

(`query()` được đề cập trong 1.8; nó được hiển thị ở đây để so sánh.)

`query()` trả lời "những mục nào **gần nhất về ý nghĩa** so với văn bản này?" `get()` trả lời "cung cấp cho tôi các mục khớp với các ids hoặc điều kiện này". `get()` không bao giờ so sánh các vector.

Cùng một bộ lọc hoạt động khác nhau trong mỗi lệnh gọi:

```python
# get(): TẤT CẢ các mục dưới 100, không có thứ tự xếp hạng, không có khoảng cách
collection.get(where={"price": {"$lt": 100}})

# query(): 2 mục dưới 100 gần nhất với văn bản, xếp hạng, với khoảng cách
collection.query(
    query_texts=["small audio device"],
    n_results=2,
    where={"price": {"$lt": 100}},
)
```

### 1.6 Thêm dữ liệu

**Khái niệm chính**

- `collection.add()` lưu trữ các mục.
- Nó mất các danh sách song song: `ids`, `documents`, và tùy chọn `metadatas`. Mục `i` được mô tả bởi phần tử `i` của mỗi danh sách.
- Với hàm embedding, Chroma tạo embeddings cho bạn.
- Ids phải là **các chuỗi duy nhất**. Thêm một id đã tồn tại không thay thế nó. Sử dụng `upsert()` cho cái đó (xem 1.7).

Tài liệu: [Chroma – Add data](https://docs.trychroma.com/docs/collections/add-data)

```python
products = [
    {"id": "p1", "text": "Lightweight laptop with 16 GB RAM and a long battery life",
     "category": "computers", "price": 899, "in_stock": True},
    {"id": "p2", "text": "Gaming desktop with a fast graphics card",
     "category": "computers", "price": 1499, "in_stock": False},
    {"id": "p3", "text": "Wireless noise-cancelling headphones",
     "category": "audio", "price": 199, "in_stock": True},
    {"id": "p4", "text": "Bluetooth speaker with deep bass",
     "category": "audio", "price": 59, "in_stock": True},
    {"id": "p5", "text": "Non-stick frying pan for everyday cooking",
     "category": "kitchen", "price": 25, "in_stock": True},
]

collection.add(
    ids=[p["id"] for p in products],                  # id duy nhất cho mỗi mục
    documents=[p["text"] for p in products],          # văn bản để nhúng và lưu trữ
    metadatas=[                                       # sự thật, không được nhúng
        {"category": p["category"], "price": p["price"], "in_stock": p["in_stock"]}
        for p in products
    ],
)
```

Điều gì xảy ra:

1. Chroma gửi `documents` tới hàm embedding (OpenAI API).
2. Nó lưu trữ mỗi id, tài liệu, embedding, và siêu dữ liệu cùng nhau.

Nếu bạn đã có vector (ví dụ từ `client.embeddings.create()` trong ghi chú embeddings OpenAI), hãy chuyển chúng:

```python
collection.add(
    ids=["p6"],
    documents=["Electric kettle with auto shut-off"],
    embeddings=[vector],          # danh sách các float, cùng mô hình như phần còn lại của bộ sưu tập
    metadatas=[{"category": "kitchen", "price": 35, "in_stock": True}],
)
```

Mẹo:

- `documents` là tùy chọn, nhưng không có nó bạn không thể hiển thị văn bản ban đầu hoặc sử dụng `where_document`.
- Thêm trong các loạt cho dữ liệu lớn. Không thêm một mục trên mỗi lệnh gọi.
- Mỗi vector trong một bộ sưu tập phải có cùng độ dài.

### 1.7 Cập nhật và xóa

**Khái niệm chính**

- `update()` thay đổi các mục hiện có. Các ids phải tồn tại.
- `upsert()` cập nhật một mục nếu id tồn tại, nếu không thì thêm nó.
- `delete()` xóa các mục theo id hoặc theo bộ lọc.
- Nếu bạn thay đổi một tài liệu, Chroma tạo một embedding mới cho nó.

```python
# Chỉ thay đổi siêu dữ liệu (không tái embedding)
collection.update(
    ids=["p2"],
    metadatas=[{"category": "computers", "price": 1399, "in_stock": True}],
)

# Thay đổi văn bản (embedding được tính toán lại)
collection.update(
    ids=["p5"],
    documents=["Ceramic non-stick frying pan, 28 cm"],
)

# Cập nhật nếu id tồn tại, thêm nếu không
collection.upsert(
    ids=["p7"],
    documents=["Mechanical keyboard with quiet switches"],
    metadatas=[{"category": "computers", "price": 89, "in_stock": True}],
)

# Xóa theo id (mục được thêm bởi upsert)
collection.delete(ids=["p7"])

# Xóa theo bộ lọc: xóa mỗi mục khớp
# (ghi chú được bình luận nên các sản phẩm từ 1.6 ở lại cho ví dụ tiếp theo)
# collection.delete(where={"in_stock": False})
```

Ghi chú:

- `delete()` không có `ids` và không có `where` không được phép. Điều này bảo vệ bạn khỏi xóa mọi thứ vô tình.

**`add()` so với `upsert()`**

| | `add()` | `upsert()` |
|---|---|---|
| Id là mới | Thêm mục. | Thêm mục. |
| Id đã tồn tại | **Không** thay thế mục. Mục hiện có được giữ và dữ liệu mới bị bỏ qua (Chroma ghi nhật ký cảnh báo). | **Thay thế** tài liệu, siêu dữ liệu, và embedding được lưu trữ với dữ liệu mới. |
| Sử dụng cho | Tải lần đầu tiên dữ liệu mà bạn biết là mới. | Tải dữ liệu có thể đã có ở đó, hoặc chạy lại một kịch bản. |

```python
collection.add(ids=["p1"], documents=["Old text"])
collection.add(ids=["p1"], documents=["New text"])      # bỏ qua: p1 vẫn có "Old text"

collection.upsert(ids=["p1"], documents=["New text"])   # p1 bây giờ có "New text" (tái embedding)
```

### 1.8 Truy vấn

**Khái niệm chính**

- `collection.query()` tìm các mục gần nhất với truy vấn.
- `query_texts` là danh sách các chuỗi tìm kiếm. Chroma nhúng chúng với hàm embedding của bộ sưu tập.
- `query_embeddings` là một lựa chọn thay thế: chuyển các vector bạn đã tạo.
- `n_results` là bao nhiêu mục để trả về cho mỗi truy vấn.
- Điều này thay thế mã `create_embeddings()` + `find_n_closest()` từ ghi chú bằng một lệnh gọi.

Tài liệu: [Chroma – Query and get](https://docs.trychroma.com/docs/querying-collections/query-and-get)

```python
results = collection.query(
    query_texts=["a computer for work"],   # danh sách, ngay cả cho một truy vấn
    n_results=3,
)

print(results)
```

Kết quả là một từ điển. **Mỗi giá trị là danh sách các danh sách**: một danh sách bên trong cho mỗi văn bản truy vấn.

```python
{
    "ids":       [["p1", "p2", "p3"]],
    "documents": [["Lightweight laptop ...", "Gaming desktop ...", "Wireless noise-cancelling ..."]],
    "metadatas": [[{"category": "computers", ...}, {...}, {...}]],
    "distances": [[0.31, 0.38, 0.61]],      # số minh họa
    "embeddings": None,                     # không được trả về trừ khi được yêu cầu
    ...
}
```

Đọc kết quả cho truy vấn đầu tiên (và duy nhất) với `[0]`:

```python
for id_, doc, meta, dist in zip(
    results["ids"][0],
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0],
):
    print(f"{dist:.3f} | {id_} | {doc} | {meta['price']} USD")
```

| Khóa | Ý nghĩa |
|---|---|
| `ids` | Ids của các mục gần nhất, gần nhất trước. |
| `documents` | Các văn bản được lưu trữ. |
| `metadatas` | Siêu dữ liệu được lưu trữ. |
| `distances` | Khoảng cách đến mỗi mục. Nhỏ hơn là gần hơn. Các mục đã được sắp xếp. |

Chọn những gì trở lại với `include`:

```python
results = collection.query(
    query_texts=["a computer for work"],
    n_results=3,
    include=["documents", "distances"],     # cũng: "metadatas", "embeddings"
)
```

So sánh với ghi chú embeddings OpenAI:

- `find_n_closest()` trả về `{"distance", "index"}` và bạn ánh xạ chỉ mục quay lại mục. Ở đây kết quả đã chứa id, văn bản, và siêu dữ liệu.
- Nhiều truy vấn trong một lệnh gọi, chẳng hạn như `query_texts=["laptop", "speaker"]`, trả về một danh sách bên trong cho mỗi truy vấn.

### 1.9 Lọc với siêu dữ liệu

**Khái niệm chính**

- `where` lọc trên **siêu dữ liệu**. `where_document` lọc trên **văn bản tài liệu**.
- Bộ lọc được áp dụng **cùng với** tìm kiếm độ tương tự.
- Bộ lọc sử dụng các toán tử được viết dưới dạng khóa từ điển.

Tài liệu: [Chroma – Metadata filtering](https://docs.trychroma.com/docs/querying-collections/metadata-filtering)

| Toán tử | Ý nghĩa |
|---|---|
| `$eq`, `$ne` | Bằng, không bằng. |
| `$gt`, `$gte`, `$lt`, `$lte` | Lớn hơn, lớn hơn hoặc bằng, nhỏ hơn, nhỏ hơn hoặc bằng (số). |
| `$in`, `$nin` | Giá trị nằm trong, hoặc không nằm trong, danh sách. |
| `$and`, `$or` | Kết hợp điều kiện. |
| `$contains` (trong `where_document`) | Văn bản tài liệu chứa một chuỗi. |

```python
# Một điều kiện (giống như {"category": {"$eq": "audio"}})
results = collection.query(
    query_texts=["something to listen to music"],
    n_results=2,
    where={"category": "audio"},
)

# Nhiều điều kiện
results = collection.query(
    query_texts=["something to listen to music"],
    n_results=2,
    where={"$and": [
        {"category": "audio"},
        {"price": {"$lt": 100}},
        {"in_stock": True},
    ]},
)

# Lọc trên văn bản tài liệu
results = collection.query(
    query_texts=["something to listen to music"],
    n_results=2,
    where_document={"$contains": "Bluetooth"},
)
```

Ghi chú:

- Chỉ những mục khớp bộ lọc được xem xét. Bạn vẫn nhận `n_results` của chúng.
- Khóa không tồn tại trong siêu dữ liệu của mục không khớp.
- Sử dụng chính xác các loại giá trị giống như bạn được lưu trữ. `"899"` (chuỗi) không khớp với `899` (số nguyên).

---

## 2. Chroma So Sánh với Qdrant

Qdrant là một cơ sở dữ liệu vector mã nguồn mở khác. Cả hai lưu trữ vector và tìm những cái gần nhất. Chúng khác nhau về bao nhiêu họ làm cho bạn và bao xa họ có thể mở rộng.

### 2.1 Các Điều Khoản

| Ý tưởng | Chroma | Qdrant |
|---|---|---|
| Nhóm các mục | collection | collection |
| Một mục | item (`id`, `document`, `metadata`, embedding) | point (`id`, vector, `payload`) |
| Sự thật được sử dụng để lọc | `metadatas` | `payload` |
| Văn bản ban đầu | được lưu trữ như `documents` | không phải là trường riêng. Đặt nó trong payload. |
| Loại Id | chuỗi | số nguyên hoặc UUID không được ký |

### 2.2 Các Nhiệm Vụ Tương Tự Trong Mã

```python
# Chroma: kết nối, tạo, thêm, tìm tương tự
import chromadb
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("products", embedding_function=ef)
collection.add(ids=["p1"], documents=["wireless headphones"], metadatas=[{"category": "audio"}])
results = collection.query(query_texts=["music"], n_results=3, where={"category": "audio"})
```

```python
# Qdrant: kết nối, tạo, thêm, tìm tương tự
from qdrant_client import QdrantClient, models

client = QdrantClient(path="./qdrant_db")  # hoặc ":memory:" hoặc url="http://localhost:6333"
client.create_collection(
    "products",
    vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE),
)
# Bạn tính toán các vector tự mình (ví dụ với cuộc gọi embedding OpenAI)
client.upsert("products", points=[
    models.PointStruct(id=1, vector=vec, payload={"text": "wireless headphones", "category": "audio"}),
])
results = client.query_points(
    "products",
    query=query_vec,
    limit=3,
    query_filter=models.Filter(must=[
        models.FieldCondition(key="category", match=models.MatchValue(value="audio")),
    ]),
)
```

### 2.3 Sự Khác Biệt

| Chủ đề | Chroma | Qdrant |
|---|---|---|
| Embeddings | Có thể nhúng văn bản cho bạn thông qua hàm embedding | Bạn chuyển các vector. Tiện ích bổ sung FastEmbed có thể nhúng cục bộ. |
| Kích thước Vector | Được đặt bởi hàm embedding | Phải được cung cấp khi bộ sưu tập được tạo |
| Thêm mục | `add()` (bỏ qua các ids hiện có), `upsert()` | `upsert()` (thêm hoặc ghi đè) |
| Đầu vào Truy Vấn | Văn bản hoặc vector | Vector (hoặc văn bản với FastEmbed) |
| Cú Pháp Lọc | Từ điển: `{"category": "audio"}`, `$and`, `$or` | Đối tượng: `Filter`, `FieldCondition`, `MatchValue` (`must`, `should`, `must_not`) |
| Tốc độ Lọc | Tốt cho dữ liệu nhỏ | Chỉ mục Payload làm cho lọc nhanh trên dữ liệu lớn |
| Loại Tìm Kiếm | Vector dày đặc, cộng với bộ lọc văn bản | Dày đặc, thưa thớt, kết hợp, nhiều vector trên mỗi điểm |
| Mở Rộng | Tốt nhất cho một máy hoặc máy chủ nhỏ | Sharding và replication cho các cụm lớn |
| Sử Dụng Bộ Nhớ | Vector được giữ trong chỉ mục HNSW | Thêm lượng tử hóa và lưu trữ trên đĩa để giảm bộ nhớ |
| Được Viết Bằng | Python / Rust core | Rust |
| Các Chế Độ Chạy | Trong bộ nhớ, thư mục cục bộ, máy chủ, đám mây | Trong bộ nhớ, thư mục cục bộ, máy chủ Docker, đám mây |
| Đường Cong Học Tập | Thấp. Ít khái niệm. | Cao hơn. Nhiều cài đặt và loại. |

### 2.4 Khi Chọn Cái Nào

- **Chroma:** các mẫu, sổ tay, các ứng dụng nhỏ, tìm hiểu RAG. Văn bản đi vào, văn bản tương tự xuất hiện, với ít thiết lập.
- **Qdrant:** các dịch vụ sản xuất cần hoạt động cơ sở dữ liệu, dữ liệu lớn (hàng triệu vector trở lên), lọc nặng, tìm kiếm kết hợp, hoặc khi bạn cần sharding và kiểm soát bộ nhớ chặt chẽ.

Mẹo:

- Ý tưởng cốt lõi là giống nhau ở cả hai: nhúng, lưu trữ với các sự thật có thể lọc, tìm các vector gần nhất. Di chuyển giữa chúng chủ yếu có nghĩa là viết lại mã kết nối, lọc, và embedding.
- Với Qdrant, giữ mô hình embedding bên cạnh bộ sưu tập. Như Chroma, nó không nhớ mô hình nào tạo ra các vector.

---

## Tóm Tắt

| Nhiệm vụ | Cách |
|---|---|
| Cài đặt | `pip install chromadb` |
| Kết nối (bộ nhớ) | `chromadb.EphemeralClient()` |
| Kết nối (đĩa) | `chromadb.PersistentClient(path="./chroma_db")` |
| Kết nối (máy chủ) | `chromadb.HttpClient(host="localhost", port=8000)` |
| Hàm Embedding | `embedding_functions.OpenAIEmbeddingFunction(api_key_env_var=..., model_name=...)` |
| Tạo bộ sưu tập | `client.get_or_create_collection(name, embedding_function=ef, configuration={"hnsw": {"space": "cosine"}})` |
| Thêm mục | `collection.add(ids=..., documents=..., metadatas=...)`, `collection.upsert(...)` (thêm mới, ghi đè hiện có) |
| Tìm các mục tương tự (vector gần) | `collection.query(query_texts=[...], n_results=n)` |
| Đọc kết quả truy vấn | `results["documents"][0]` (danh sách các danh sách: `[0]` là truy vấn đầu tiên) |
| Lọc siêu dữ liệu | `where={"category": "audio"}`, `$and`, `$or`, `$lt`, `$in` |
| Lọc văn bản | `where_document={"$contains": "..."}` |
| Lấy các mục cụ thể | `collection.get(ids=...)`, `collection.get(where=...)`, `collection.peek()` |
| Đếm mục | `collection.count()` |
| Thay đổi mục | `collection.update(...)` (chỉ hiện có), `collection.upsert(...)` |
| Xóa mục | `collection.delete(ids=...)`, `collection.delete(where=...)` |
| Liệt kê các bộ sưu tập | `client.list_collections()` |
| Mở sau | `client.get_collection(name, embedding_function=ef)` |
| Xóa bộ sưu tập | `client.delete_collection(name)` |
| Siêu dữ liệu | Sự thật được sử dụng để lọc. Không được nhúng, không được sử dụng cho sự tương tự. |
