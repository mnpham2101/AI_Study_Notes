# Làm Việc với OpenAI Embeddings

## Giới Thiệu

**Embedding vector** là một danh sách các con số đại diện cho một đoạn văn bản. Hướng dẫn này sử dụng OpenAI API để tạo embeddings và sau đó sử dụng chúng cho trực quan hóa, tìm kiếm, khuyến nghị và phân loại. Để lưu trữ embeddings trong cơ sở dữ liệu vector, xem [working-with-chroma-vector-database.md](working-with-chroma-vector-database.md) và [working-with-pinecone-vector-database.md](working-with-pinecone-vector-database.md).

Nó bao gồm:

- Embedding vector là gì, kích thước của nó, và các trường hợp sử dụng.
- Cài đặt, kết nối, tạo embeddings, và đọc phản hồi.
- Trực quan hóa nhiều embeddings với t-SNE và Matplotlib `plt.scatter()`.
- Semantic search: tìm các văn bản gần nhất về ý nghĩa với một truy vấn.
- Hệ thống khuyến nghị: gợi ý các mục dựa trên lịch sử của người dùng.
- Phân loại: gán nhãn bằng cách so sánh các mục với embeddings của lớp.

Tên mô hình thay đổi theo thời gian, vì vậy kiểm tra danh sách mô hình.

Tham khảo:

- Hướng dẫn Embeddings: <https://platform.openai.com/docs/guides/embeddings>
- Tham khảo API: <https://platform.openai.com/docs/api-reference/embeddings>

---

### Embedding vector là gì

Mô hình embedding chuyển đổi văn bản thành vector sao cho các từ và câu có ý nghĩa và bối cảnh tương tự sẽ nằm gần nhau trong không gian vector.

- "king" và "queen" nằm gần nhau. "king" và "banana" nằm cách xa nhau.
- Sự gần gũi được đo bằng điểm khoảng cách hoặc tương tự, ví dụ cosine similarity.
- Mô hình nắm bắt ý nghĩa, không phải chính tả chính xác. "cheap flights" và "low-cost airfare" có các vector gần nhau.

---

### Kích thước

- Các sơ đồ thường hiển thị embeddings dưới dạng các điểm trong không gian 2D hoặc 3D, bởi vì chúng ta chỉ có thể vẽ nhiều trục như vậy.
- Các embeddings thực tế có nhiều kích thước hơn. `text-embedding-3-small` của OpenAI trả về **1536** số cho mỗi văn bản. `text-embedding-3-large` trả về **3072**.

---

### Các trường hợp sử dụng

- **Công cụ tìm kiếm**: khớp một truy vấn với tài liệu theo ý nghĩa, không chỉ bằng từ khóa.
- **Hệ thống khuyến nghị**: gợi ý các mục có vector gần với các mục mà người dùng thích.
- **Cảm xúc văn bản**: sử dụng embeddings làm tính năng đầu vào để phân loại văn bản tích cực hoặc tiêu cực.
- **Phân loại sản phẩm**: nhóm hoặc gán nhãn sản phẩm theo sự tương tự của các mô tả của chúng.

---

## 1. Làm Việc với OpenAI Embeddings

**Khái niệm chính**

- **Client**: đối tượng `OpenAI()` kết nối với API.
- `client.embeddings.create()` gửi văn bản và trả về embedding của nó.
- `model` chọn mô hình embedding, ví dụ `text-embedding-3-small`.
- `input` là văn bản để nhúng: một chuỗi, hoặc danh sách các chuỗi.
- Phản hồi chứa các vector, mức sử dụng token, và siêu dữ liệu.

Tài liệu: [Tham khảo API – Tạo embeddings](https://platform.openai.com/docs/api-reference/embeddings/create)

Các bước trong phần này:

1. Cài đặt các gói.
2. Kết nối với API.
3. Tạo một embedding.
4. Kiểm tra phản hồi.
5. Truy cập các khóa lồng nhau.
6. Nhúng nhiều văn bản.

### 1.1 Cài đặt các gói

Cài đặt các gói được sử dụng trong hướng dẫn này:

```bash
pip install openai scikit-learn matplotlib numpy scipy
```

| Gói | Được sử dụng cho |
|---|---|
| `openai` | Gọi OpenAI API |
| `scikit-learn` | t-SNE (`sklearn.manifold.TSNE`) |
| `matplotlib` | Vẽ biểu đồ (`plt.scatter`) |
| `numpy` | Chuyển đổi danh sách vector thành mảng |
| `scipy` | Cosine distance (`scipy.spatial.distance.cosine`) cho semantic search |

Đặt khóa API của bạn làm biến môi trường. Không bao giờ mã hóa cứng hoặc commit nó lên git.

```bash
# macOS / Linux
export OPENAI_API_KEY="sk-..."

# Windows PowerShell
$env:OPENAI_API_KEY = "sk-..."
```

### 1.2 Kết nối với API

Tạo client. Nó đọc `OPENAI_API_KEY` từ môi trường.

```python
from openai import OpenAI

client = OpenAI()
```

### 1.3 Tạo một embedding

```python
response = client.embeddings.create(
    model="text-embedding-3-small",
    input="Embeddings place similar meanings close together.",
)
```

### 1.4 Kiểm tra phản hồi

SDK trả về một đối tượng phản hồi. Chuyển đổi nó thành từ điển thuần túy với `model_dump()`.

```python
response_dict = response.model_dump()
print(response_dict)
# {'data': [{'embedding': [0.0123, -0.0456, ...], 'index': 0, 'object': 'embedding'}],
#  'model': 'text-embedding-3-small',
#  'object': 'list',
#  'usage': {'prompt_tokens': 8, 'total_tokens': 8}}
```

| Khóa | Ý nghĩa |
|---|---|
| `data` | Danh sách có một mục cho mỗi chuỗi đầu vào. |
| `data[i]['embedding']` | Vector: danh sách các số thực (1536 con số cho `text-embedding-3-small`). |
| `data[i]['index']` | Vị trí của chuỗi đầu vào khớp. |
| `model` | Mô hình đã tạo ra embedding. |
| `usage` | Số lượng token, được sử dụng để tính hóa đơn. Chứa `prompt_tokens` và `total_tokens`. |

### 1.5 Truy cập các khóa lồng nhau

Phản hồi là từ điển với các khóa **lồng nhau**. Xâu chuỗi các khóa, một cặp dấu ngoặc vuông trên mỗi cấp.

```python
# Mức sử dụng token: 'usage' là từ điển
total_tokens = response_dict['usage']['total_tokens']

# Vector: 'data' là danh sách, nên lấy mục 0 trước
embedding = response_dict['data'][0]['embedding']

print(total_tokens)     # 8
print(len(embedding))   # 1536
```

Ghi chú:

- `usage` là từ điển, nên xâu chuỗi khóa: `['usage']['total_tokens']`.
- Vector nằm dưới `data`, là **danh sách**, nên lập chỉ mục nó trước: `['data'][0]['embedding']`. Nó không nằm dưới `usage`.
- Không chuyển đổi, sử dụng truy cập thuộc tính: `response.usage.total_tokens` và `response.data[0].embedding`.

### 1.6 Nhúng nhiều văn bản

Để nhúng nhiều chuỗi trong một lệnh gọi, hãy chuyển danh sách tới `input`. Sau đó `data` có một mục cho mỗi chuỗi, theo thứ tự đầu vào.

```python
texts = ["I love this phone", "Great battery life", "The soup was cold"]

response = client.embeddings.create(model="text-embedding-3-small", input=texts)
embeddings = [item.embedding for item in response.data]
print(len(embeddings))  # 3
```

---

## 2. Trực Quan Hóa Embeddings: Giảm Kích Thước và Vẽ Biểu Đồ

Embedding có quá nhiều kích thước để vẽ. Phần này có hai phần:

- **2.1** giảm vector xuống 2 kích thước với t-SNE.
- **2.2** vẽ các điểm 2D với `plt.scatter()`.

### 2.1 Giảm kích thước với t-SNE

**Khái niệm chính**

- Vector 1536 số không thể vẽ trực tiếp. Để vẽ nó, giảm nó xuống 2 kích thước.
- **t-SNE** (t-distributed Stochastic Neighbor Embedding) là một phương pháp giảm kích thước. Nó đặt các vector tương tự gần nhau trong 2D, để các cụm trở nên có thể nhìn thấy.
- Đầu vào: mảng có hình dạng `(n_samples, 1536)`. Đầu ra: mảng có hình dạng `(n_samples, 2)`.

Tài liệu: [scikit-learn – `TSNE`](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)

Các bước:

1. Chuẩn bị dữ liệu đầu vào mẫu (phản hồi `model_dump()`).
2. Trích xuất các danh mục.
3. Trích xuất các embeddings.
4. Chuyển đổi embeddings thành mảng NumPy.
5. Tạo đối tượng t-SNE với các tham số.
6. Chạy `fit_transform()`.

#### 2.1.1 Dữ liệu đầu vào mẫu

Đầu vào là từ điển được trả về bởi `model_dump()` (xem phần 1.4), cộng với một danh mục cho mỗi văn bản. Gửi nhiều văn bản trong một lệnh gọi, nên `data` chứa một mục cho mỗi văn bản.

```python
# --- Bước 1: dữ liệu đầu vào mẫu --------
# Mỗi sản phẩm có một văn bản để nhúng và một nhãn danh mục.
products = [
    {"text": "Wireless noise-cancelling headphones", "category": "electronics"},
    {"text": "Bluetooth speaker with deep bass",     "category": "electronics"},
    {"text": "4K smart TV with HDR",                 "category": "electronics"},
    {"text": "Lightweight running shoes",            "category": "clothing"},
    {"text": "Waterproof hiking jacket",             "category": "clothing"},
    {"text": "Cotton crew-neck t-shirt",             "category": "clothing"},
    {"text": "Non-stick frying pan",                 "category": "kitchen"},
    {"text": "Stainless steel kitchen knife set",    "category": "kitchen"},
    {"text": "Electric kettle with auto shut-off",   "category": "kitchen"},
]

texts = [p["text"] for p in products]

response = client.embeddings.create(model="text-embedding-3-small", input=texts)

# Chuyển đổi đối tượng phản hồi thành từ điển thuần túy
response_dict = response.model_dump()
```

`response_dict` có hình dạng này. Các vector được rút ngắn ở đây; mỗi vector thực tế có 1536 số.

```python
{
    "object": "list",
    "model": "text-embedding-3-small",
    "data": [
        {"object": "embedding", "index": 0, "embedding": [0.0123, -0.0456, ...]},  # headphones
        {"object": "embedding", "index": 1, "embedding": [0.0098, -0.0391, ...]},  # speaker
        # ... một mục cho mỗi văn bản đầu vào, 9 total
    ],
    "usage": {"prompt_tokens": 40, "total_tokens": 40},
}
```

#### 2.1.2 Trích xuất các danh mục

Các danh mục không có trong phản hồi API. Chúng đến từ dữ liệu của bạn. Giữ chúng theo thứ tự giống như `texts`, nên danh mục `i` khớp với embedding `i`.

```python
# --- Bước 2: trích xuất các danh mục ------
categories = [p["category"] for p in products]
print(categories)  # ['electronics', 'electronics', 'electronics', 'clothing', ...]
```

#### 2.1.3 Trích xuất các embeddings

Đọc mỗi vector từ `data`, sau đó `embedding`. Sử dụng truy cập khóa lồng nhau từ phần 1.5.

```python
# --- Bước 3: trích xuất các embeddings ------
embeddings = [item["embedding"] for item in response_dict["data"]]

print(len(embeddings))      # 9 vectors
print(len(embeddings[0]))   # 1536 numbers per vector
```

#### 2.1.4 Chuyển đổi thành mảng NumPy

t-SNE cần một mảng 2D, không phải danh sách các danh sách.

```python
# --- Bước 4: chuyển đổi thành mảng NumPy ------
import numpy as np

embeddings_array = np.array(embeddings)
print(embeddings_array.shape)  # (9, 1536) = (n_samples, n_dimensions)
```

#### 2.1.5 Tạo đối tượng t-SNE

```python
# --- Bước 5: tạo t-SNE với các tham số ------
from sklearn.manifold import TSNE

tsne = TSNE(
    n_components=2,     # giảm xuống 2 kích thước cho một biểu đồ phẳng
    perplexity=3,       # phải nhỏ hơn n_samples (9)
    init="pca",         # bắt đầu từ bố cục PCA, ổn định hơn random
    learning_rate="auto",
    max_iter=1000,      # số bước tối ưu hóa
    random_state=42,    # hạt seed cố định, kết quả có thể lặp lại
)
```

| Tham số | Nó làm gì |
|---|---|
| `n_components` | Số kích thước đầu ra. Sử dụng `2` cho một biểu đồ phẳng (`3` cho một biểu đồ 3D). |
| `perplexity` | Xấp xỉ bao nhiêu hàng xóm mà mỗi điểm cân nhắc. Các giá trị nhỏ tập trung vào chi tiết cục bộ. Các giá trị lớn hiển thị cấu trúc rộng hơn. Nó phải **nhỏ hơn** số lượng mẫu. Phạm vi điển hình là 5 đến 50 cho các bộ dữ liệu lớn hơn; sử dụng giá trị nhỏ cho một mẫu nhỏ. |
| `init` | Vị trí bắt đầu. `"pca"` ổn định hơn `"random"` và giữ bố cục toàn cầu nhất quán hơn. |
| `learning_rate` | Kích thước bước của tối ưu hóa. `"auto"` chọn giá trị hợp lý từ kích thước mẫu. |
| `max_iter` | Số bước tối ưu hóa. Các phiên bản scikit-learn cũ gọi cái này là `n_iter`. |
| `random_state` | Khóa hạt random để bố cục có thể lặp lại. Không có nó, mỗi lần chạy cho một bức tranh khác. |

#### 2.1.6 Chạy fit và transform

```python
# --- Bước 6: fit và transform ------
embeddings_2d = tsne.fit_transform(embeddings_array)

print(embeddings_2d.shape)  # (9, 2) = (n_samples, 2)
print(embeddings_2d[0])     # vị trí x, y của văn bản đầu tiên
```

- `fit_transform()` học bố cục 2D từ dữ liệu (fit) và trả về tọa độ mới (transform) trong một lệnh gọi.
- t-SNE **không có `transform()` riêng** cho dữ liệu mới. Nếu bạn thêm văn bản mới, chạy lại `fit_transform()` trên toàn bộ bộ dữ liệu. Bố cục mới sẽ khác với bố cục cũ.
- Các hàng đầu ra giữ cùng thứ tự như đầu vào, nên `embeddings_2d[i]` thuộc về `texts[i]` và `categories[i]`.

**Rủi ro: mất thông tin** (áp dụng cho mọi thứ trong 2.1 và biểu đồ trong 2.2)

- Nén 1536 kích thước thành 2 loại bỏ thông tin. Biểu đồ là một bức tranh đơn giản hóa, không phải hình học thực tế.
- Các điểm trông gần nhau trong 2D có thể không gần nhau trong không gian ban đầu, và điều ngược lại cũng có thể xảy ra.
- Khoảng cách **giữa** các cụm và kích thước của các cụm không đáng tin cậy. Chỉ các vùng lân cận cục bộ là có ý nghĩa.
- Bố cục thay đổi với `perplexity` và `random_state`. Hãy thử một số giá trị trước khi bạn tin tưởng một mẫu.
- Sử dụng t-SNE để khám phá và xây dựng trực giác. Làm công việc thực tế (tìm kiếm, xếp hạng, phân loại) trên các vector ban đầu.

### 2.2 Vẽ biểu đồ với Matplotlib `plt.scatter()`

**Khái niệm chính**

- `plt.scatter(x, y)` vẽ một điểm cho mỗi cặp `(x, y)`.
- Hai cột t-SNE trở thành giá trị x và y.
- Gắn nhãn mỗi điểm với `plt.annotate()` để bạn có thể thấy văn bản mà nó đại diện.

Tài liệu: [Matplotlib – `scatter`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.scatter.html)

```python
import matplotlib.pyplot as plt

plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1])

for i, text in enumerate(texts):
    plt.annotate(text, (embeddings_2d[i, 0], embeddings_2d[i, 1]))

plt.title("Text embeddings reduced with t-SNE")
plt.xlabel("t-SNE dimension 1")
plt.ylabel("t-SNE dimension 2")
plt.show()
```

Cách đọc biểu đồ:

- `embeddings_2d[:, 0]` là giá trị x của mọi điểm. `embeddings_2d[:, 1]` là giá trị y.
- Các văn bản của cùng một danh mục (ví dụ ba mục nhà bếp) sẽ nằm gần nhau hơn các văn bản của các danh mục khác.
- Các trục không có đơn vị. Chỉ vị trí tương đối quan trọng.

Mẹo:

- Màu các điểm theo danh mục: ánh xạ mỗi danh mục tới một số, sau đó chuyển nó với `c=`, ví dụ `c=[sorted(set(categories)).index(cat) for cat in categories]`.
- Sử dụng nhiều hơn một số ít văn bản. Với rất ít điểm, t-SNE hiển thị ít cấu trúc.

---

## 3. Semantic Search với Embeddings

**Khái niệm chính**

- **Semantic search** tìm các văn bản theo ý nghĩa, không phải bằng cách khớp các từ chính xác. Một truy vấn cho "football tournament" có thể trả về một bài viết về World Cup.
- Ý tưởng: nhúng mỗi tài liệu một lần, nhúng truy vấn, sau đó trả về các tài liệu có vector gần nhất với vector truy vấn.
- **Cosine distance** đo khoảng cách giữa hai vector bằng góc giữa chúng. Nó là `1 - cosine similarity`.
  - `0`: cùng hướng (ý nghĩa rất tương tự).
  - Giá trị lớn hơn: ít tương tự.
  - **Khoảng cách nhỏ hơn** có nghĩa là **kết quả khớp tốt hơn**.
- Bởi vì các vector giữ thứ tự của danh sách đầu vào, **chỉ mục** liên kết embedding quay lại văn bản ban đầu của nó.

Tài liệu: [SciPy – `distance.cosine`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cosine.html)

Các bước:

1. Tạo văn bản đầu vào.
2. Tạo các embeddings với một hàm có thể tái sử dụng.
3. Tìm các kết quả gần nhất.

![Quy trình tìm kiếm semantic: tạo văn bản đầu vào, tạo embeddings, tìm các kết quả gần nhất](../images/semantic-search-flow.svg)

### 3.1 Tạo văn bản đầu vào

Đầu vào tới mô hình embedding là danh sách các chuỗi. Mỗi chuỗi có thể là một câu thuần túy, hoặc một **chuỗi được định dạng** kết hợp một số trường của bản ghi. Đặt thêm bối cảnh vào văn bản (tiêu đề, chủ đề, từ khóa) cho các embedding phong phú hơn, bởi vì vector sau đó phản ánh tất cả các trường đó.

```python
# --- Bước 1: tạo văn bản đầu vào ------
articles = [
    {"headline": "1.5 Billion Tune-in to the World Cup",
     "topic": "Sport",
     "keywords": ["soccer", "world cup", "tv"]},
    {"headline": "Central Bank Raises Interest Rates Again",
     "topic": "Economy",
     "keywords": ["inflation", "interest rates", "bank"]},
    {"headline": "New Electric Car Doubles Battery Range",
     "topic": "Technology",
     "keywords": ["electric vehicle", "battery", "car"]},
    {"headline": "Marathon Champion Breaks Course Record",
     "topic": "Sport",
     "keywords": ["running", "marathon", "record"]},
    {"headline": "Chip Makers Race to Build Faster AI Hardware",
     "topic": "Technology",
     "keywords": ["ai", "chips", "hardware"]},
]


def create_article_text(article):
    """Định dạng một từ điển bài viết thành một chuỗi duy nhất."""
    return f"""Headline: {article['headline']}
Topic: {article['topic']}
Keywords: {', '.join(article['keywords'])}"""


article_texts = [create_article_text(article) for article in articles]
print(article_texts[0])
# Headline: 1.5 Billion Tune-in to the World Cup
# Topic: Sport
# Keywords: soccer, world cup, tv
```

Ghi chú:

- `article_texts` là danh sách các chuỗi được định dạng, một cho mỗi bài viết.
- Thứ tự quan trọng. `article_texts[i]` phải giữ khớp với `articles[i]`.
- `', '.join(...)` chuyển danh sách từ khóa thành một chuỗi có thể đọc được.

### 3.2 Tạo các embeddings

Xác định một hàm gửi danh sách các chuỗi tới API và trả về phản hồi dưới dạng từ điển. Một lệnh gọi nhúng mỗi chuỗi trong danh sách.

```python
# --- Bước 2: tạo các embeddings ------
def create_embeddings(texts):
    """Nhúng danh sách các chuỗi. Trả về phản hồi dưới dạng từ điển."""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return response.model_dump()


response_dict = create_embeddings(article_texts)

print(len(response_dict["data"]))                    # 5 embeddings, một cho mỗi bài viết
print(len(response_dict["data"][0]["embedding"]))    # 1536 numbers per embedding
```

- `response_dict["data"]` là danh sách. Mục `i` là embedding của `article_texts[i]`.
- Mỗi mục cũng có một khóa `index` chứa `i`.
- Để lấy chỉ các vector, sử dụng `[item["embedding"] for item in response_dict["data"]]`. Đây là những gì bạn đã làm trong phần 2.1.3.
- Nhúng các tài liệu **một lần** và tái sử dụng `response_dict`. Chỉ truy vấn được nhúng lại cho mỗi tìm kiếm.

### 3.3 Tìm các kết quả gần nhất

Xác định một hàm so sánh vector truy vấn với mọi vector tài liệu và trả về `n` cái gần nhất.

```python
# --- Bước 3: tìm các kết quả gần nhất ------
from scipy.spatial import distance


def find_n_closest(query_vector, response_dict, n=3):
    """Trả về n tài liệu gần nhất với query_vector."""
    distances = []

    # 3a. So sánh truy vấn với mỗi embedding tài liệu
    for item in response_dict["data"]:
        dist = distance.cosine(query_vector, item["embedding"])
        distances.append({"distance": dist, "index": item["index"]})   # giữ chỉ mục

    # 3b. Sắp xếp: khoảng cách nhỏ nhất trước (kết quả khớp gần nhất trước)
    distances_sorted = sorted(distances, key=lambda d: d["distance"])

    # 3c. Giữ n kết quả đầu tiên
    return distances_sorted[:n]
```

Nó hoạt động như thế nào:

- **Vòng lặp qua `response_dict["data"]`**: mỗi `item` chứa một vector tài liệu (`item["embedding"]`) và vị trí của nó (`item["index"]`).
- **`distance.cosine(a, b)`**: trả về cosine distance giữa hai vector. Cả hai vector phải có cùng độ dài.
- **Lưu trữ chỉ mục với khoảng cách**: sau khi sắp xếp, vị trí trong danh sách không còn khớp với thứ tự ban đầu. `index` được lưu là cách bạn tìm thấy văn bản ban đầu.
- **Sắp xếp theo khoảng cách**: `sorted(..., key=lambda d: d["distance"])` sắp xếp tăng dần. Mục gần nhất đến trước.
- **Lát `[:n]`**: giữ `n` kết quả tốt nhất.
- Bạn cũng có thể lặp lại với `enumerate()` trên danh sách vector thuần túy. Khi đó `index` là vị trí trong danh sách đó.

Sử dụng nó: nhúng văn bản tìm kiếm với cùng hàm và mô hình, sau đó lấy vector của nó.

```python
# Nhúng văn bản tìm kiếm (danh sách có một chuỗi)
query = "football tournament"
query_response = create_embeddings([query])
query_vector = query_response["data"][0]["embedding"]

# Tìm 2 bài viết gần nhất
closest = find_n_closest(query_vector, response_dict, n=2)

for result in closest:
    print(round(result["distance"], 3), "|", articles[result["index"]]["headline"])
# 0.52 | 1.5 Billion Tune-in to the World Cup
# 0.78 | Marathon Champion Breaks Course Record
```

Các khoảng cách ở trên là minh họa. Các số của bạn sẽ khác nhau.

- `result["index"]` cung cấp vị trí của bài viết, nên `articles[result["index"]]` trả về bản ghi ban đầu.
- Bài viết World Cup xếp hạng đầu tiên mặc dù truy vấn không chứa bất kỳ từ nào trong đó. Đó là lợi ích của semantic search.

Mẹo:

- Sử dụng **cùng một mô hình** cho tài liệu và truy vấn. Các vector từ các mô hình khác nhau không thể so sánh được.
- Định dạng truy vấn giống như tài liệu khi bạn có thể (ví dụ `Headline: ...`). Truy vấn văn bản thuần túy hoạt động, nhưng định dạng khớp thường xếp hạng tốt hơn.
- Vòng lặp này tốt cho danh sách nhỏ. Đối với hàng ngàn tài liệu, hãy sử dụng NumPy để tính toán tất cả các khoảng cách cùng một lúc, hoặc một cơ sở dữ liệu vector.
- Các embeddings OpenAI được chuẩn hóa thành độ dài 1, vì vậy xếp hạng theo cosine distance cung cấp cùng thứ tự như xếp hạng theo dot product hoặc Euclidean distance.

---

## 4. Hệ Thống Khuyến Nghị với Embeddings

**Khái niệm chính**

- Hệ thống khuyến nghị gợi ý các mục mà người dùng có khả năng muốn. Với embeddings, "có khả năng muốn" có nghĩa là "gần với những gì người dùng đã đọc, mua, hoặc thích".
- Nó tái sử dụng mã tìm kiếm semantic từ phần 3: `create_article_text()`, `create_embeddings()`, và `find_n_closest()`.
- Khác biệt là **truy vấn**. Trong tìm kiếm semantic, truy vấn là văn bản mà người dùng gõ. Ở đây, truy vấn được xây dựng từ **lịch sử** của người dùng.

**Cái gì được thêm so với phần 3**

| Phần 3: semantic search | Phần 4: khuyến nghị |
|---|---|
| Truy vấn là một văn bản tìm kiếm | Truy vấn đến từ lịch sử người dùng: một hoặc nhiều mục |
| Một vector truy vấn | Nhiều vector lịch sử, **kết hợp thành một** |
| Mọi tài liệu có thể được trả về | Các mục đã có trong lịch sử phải **loại trừ** |
| Một bước embedding cho tài liệu | Hai bước embedding: lịch sử và các mục ứng cử |

Các bước:

1. Tạo văn bản đầu vào cho lịch sử và cho các mục ứng cử (không có các mục đã thấy).
2. Tạo các embeddings cho cả hai danh sách.
3. Kết hợp các vector lịch sử thành một vector duy nhất với giá trị trung bình.
4. Tìm các ứng cử viên gần nhất.

![Quy trình hệ thống khuyến nghị: tạo văn bản đầu vào, tạo embeddings, kết hợp lịch sử thành một vector, tìm các kết quả gần nhất](../images/recommendation-flow.svg)

### 4.1 Tạo văn bản đầu vào với lịch sử người dùng

Lịch sử là danh sách các mục mà người dùng đã tương tác. Các ứng cử viên là tất cả các mục khác.

```python
# --- Bước 1: tạo văn bản đầu vào ------
# Danh mục mẫu (xác định lại ở đây để các mục lịch sử là một phần của nó)
articles = [
    {"headline": "1.5 Billion Tune-in to the World Cup",
     "topic": "Sport", "keywords": ["soccer", "world cup", "tv"]},
    {"headline": "How NVIDIA GPUs Could Decide Who Wins the AI Race",
     "topic": "Tech", "keywords": ["ai", "business", "computers"]},
    {"headline": "Tech Giant Buys 49% Stake in AI Startup",
     "topic": "Tech", "keywords": ["business", "ai"]},
    {"headline": "Tech Company Launches Innovative Product to Improve Online Accessibility",
     "topic": "Tech", "keywords": ["technology", "accessibility", "web"]},
    {"headline": "Scientists Make Breakthrough Discovery in Renewable Energy",
     "topic": "Science", "keywords": ["energy", "science", "climate"]},
    {"headline": "Central Bank Raises Interest Rates Again",
     "topic": "Economy", "keywords": ["inflation", "interest rates", "bank"]},
]

# Các bài viết mà người dùng đã đọc
user_history = [articles[1], articles[2]]

# Ứng cử viên: tất cả những gì người dùng CHƯA đọc
articles_filtered = [a for a in articles if a not in user_history]

history_texts = [create_article_text(a) for a in user_history]
article_texts = [create_article_text(a) for a in articles_filtered]
```

- `create_article_text()` là hàm từ phần 3.1.
- **Lọc ra lịch sử.** Nếu không, các mục gần nhất với lịch sử của người dùng là các mục lịch sử (khoảng cách gần 0).
- Giữ `articles_filtered` theo thứ tự giống như `article_texts`. Bạn cần nó để ánh xạ chỉ mục quay lại bài viết.

### 4.2 Tạo các embeddings

Gọi `create_embeddings()` từ phần 3.2 hai lần: một lần cho lịch sử, một lần cho các ứng cử viên.

```python
# --- Bước 2: tạo các embeddings ------
history_response_dict = create_embeddings(history_texts)
article_response_dict = create_embeddings(article_texts)
```

### 4.3 Kết hợp lịch sử thành một vector

`find_n_closest()` so sánh **một** vector truy vấn với các tài liệu. Lịch sử có nhiều vector, vì vậy hợp nhất chúng thành một bằng cách lấy **giá trị trung bình**.

```python
# --- Bước 3: kết hợp các vector lịch sử ------
import numpy as np

history_vectors = [item["embedding"] for item in history_response_dict["data"]]

mean_history_vector = np.mean(history_vectors, axis=0)
print(mean_history_vector.shape)  # (1536,) = một vector
```

- `history_vectors` là danh sách 2 vector, mỗi cái có 1536 số.
- `axis=0` lấy giá trị trung bình **xuống các cột**, nên mỗi 1536 vị trí được lấy giá trị trung bình trong các mục lịch sử. Kết quả là một vector duy nhất có 1536 số.
- Vector trung bình nằm "giữa" các mục lịch sử. Nó đại diện cho sở thích chung của người dùng.
- Lịch sử với một mục không cần giá trị trung bình. Sử dụng vector của mục đó.

### 4.4 Tìm các kết quả gần nhất

Tái sử dụng `find_n_closest()` từ phần 3.3. Vector trung bình là `query_vector`. Các embeddings ứng cử viên là `response_dict`.

```python
# --- Bước 4: tìm các kết quả gần nhất ------
hits = find_n_closest(mean_history_vector, article_response_dict, n=3)

for hit in hits:
    article = articles_filtered[hit["index"]]     # chỉ mục tham chiếu articles_filtered, không phải articles
    print(round(hit["distance"], 3), "|", article["headline"])
```

- Ánh xạ `hit["index"]` với `articles_filtered`, bởi vì các embeddings ứng cử viên được xây dựng từ danh sách đó.
- Kết quả ví dụ là minh họa: bài viết công nghệ và khả năng tiếp cận mới sẽ được xếp hạng đầu tiên, bởi vì lịch sử là về AI và công nghệ.

Mẹo:

- Giá trị trung bình coi mỗi mục lịch sử như nhau. Để ưu tiên các mục gần đây, hãy sử dụng giá trị trung bình có trọng số: `np.average(history_vectors, axis=0, weights=[...])`.
- Lịch sử có sở thích hỗn hợp (thể thao và tài chính) cho giá trị trung bình mờ nhạt khớp với cái nào. Hãy xem xét một khuyến nghị cho mỗi sở thích.
- Người dùng không có lịch sử (lạnh lùng) không có truy vấn. Quay lại các mục phổ biến hoặc được biên tập viên chọn.

---

## 5. Phân Loại với Embeddings

**Khái niệm chính**

- **Phân loại** gán một nhãn cho một mục. Ví dụ: một tiêu đề vào một chủ đề, một bài đánh giá vào tích cực hoặc tiêu cực.
- Với embeddings, bạn có thể phân loại **không có dữ liệu huấn luyện được gắn nhãn**. Điều này được gọi là **zero-shot classification**.
- Ý tưởng: nhúng các nhãn (lớp) quá. Một mục nhận được nhãn của lớp có embedding gần nhất với embedding của mục.
- Embeddings nắm bắt ý nghĩa, nên mục "How NVIDIA GPUs Could Decide Who Wins the AI Race" gần với nhãn "Tech" ngay cả khi nó không bao giờ chứa từ đó.

**Cái gì được thêm so với phần 3 và 4**

| Phần 3 và 4 | Phần 5: phân loại |
|---|---|
| Một bộ embeddings (tài liệu) | **Hai** bộ: **embeddings lớp** và **embeddings mục** |
| Truy vấn là văn bản tìm kiếm hoặc lịch sử | Truy vấn là mỗi **mục để phân loại** |
| Tìm `n` tài liệu gần nhất | Tìm **lớp duy nhất gần nhất** (`n = 1`) |
| Một tìm kiếm cho mỗi truy vấn | Tìm kiếm khoảng cách chạy **một lần cho mỗi mục** |
| Kết quả là danh sách tài liệu | Chỉ mục phải được ánh xạ tới **nhãn** |

Các bước:

1. Tạo văn bản đầu vào: mô tả lớp và các mục để phân loại.
2. Tạo các embeddings cho cả hai.
3. Tìm lớp gần nhất cho mỗi mục.
4. Ánh xạ chỉ mục thành nhãn.

![Quy trình phân loại: tạo văn bản đầu vào, tạo embeddings, tìm lớp gần nhất cho mỗi mục, ánh xạ chỉ mục thành nhãn](../images/classification-flow.svg)

### 5.1 Tạo văn bản đầu vào

Có hai danh sách văn bản: mô tả lớp và các mục.

```python
# --- Bước 1: tạo văn bản đầu vào ------
# Lớp: các nhãn mà mô hình có thể chọn
topics = [
    {"label": "Tech"},
    {"label": "Science"},
    {"label": "Sport"},
    {"label": "Business"},
]
class_descriptions = [topic["label"] for topic in topics]   # ["Tech", "Science", ...]

# Các mục để phân loại: không có chủ đề, bởi vì chủ đề là những gì chúng ta muốn dự đoán
items = [
    {"headline": "How NVIDIA GPUs Could Decide Who Wins the AI Race",
     "keywords": ["ai", "business", "computers"]},
    {"headline": "1.5 Billion Tune-in to the World Cup",
     "keywords": ["soccer", "world cup", "tv"]},
    {"headline": "Scientists Make Breakthrough Discovery in Renewable Energy",
     "keywords": ["energy", "science", "climate"]},
]


def create_item_text(article):
    """Giống create_article_text, nhưng không có chủ đề."""
    return f"""Headline: {article['headline']}
Keywords: {', '.join(article['keywords'])}"""


article_texts = [create_item_text(item) for item in items]
```

- `topics` là danh sách các từ điển, nên chỉ mục của lớp trong `class_descriptions` khớp với chỉ mục trong `topics`.
- Không bao gồm câu trả lời trong văn bản mục. Ở đây trường `topic` bị bỏ qua.

### 5.2 Tạo các embeddings

Cả hai danh sách cần embeddings, và cả hai phải đến từ **cùng một mô hình**.

```python
# --- Bước 2: tạo các embeddings ------
class_response_dict = create_embeddings(class_descriptions)   # một vector cho mỗi lớp
article_response_dict = create_embeddings(article_texts)       # một vector cho mỗi mục

item_vectors = [item["embedding"] for item in article_response_dict["data"]]
```

- `class_response_dict` được tạo một lần và tái sử dụng cho mỗi mục.
- `item_vectors` giữ một vector cho mỗi mục để phân loại.

### 5.3 Tìm lớp gần nhất cho mỗi mục

Phân loại chỉ cần kết quả **tốt nhất**, không phải danh sách. Bước này có hai phần:

- **(a)** xác định hàm `find_closest()`.
- **(b)** gọi nó một lần cho mỗi mục, với dữ liệu phù hợp được chuyển vào.

Sơ đồ cho thấy cách các đối tượng dữ liệu từ bước 1 và 2 được chuyển đổi và nơi chúng kết thúc như các đầu vào của `find_closest()`.

![Dòng dữ liệu bước 3: class_descriptions và article_texts được chuyển đổi thành embeddings bởi cùng một mô hình embedding, và class_response_dict và item_vectors trở thành đầu vào của find_closest](../images/classification-step3-dataflow.svg)

Cách đọc sơ đồ:

- Các hình chữ nhật là các đối tượng dữ liệu. Mỗi cái có một tên và một mô tả ngắn.
- Các mũi tên cho thấy một chuyển đổi (ví dụ `create_embeddings()`) hoặc một đối tượng trở thành đầu vào của hàm khác.
- Màu xanh lam là con đường lớp. Xanh lục là con đường mục. Cả hai con đường gặp nhau ở `find_closest()`.
- Hộp đứt nét là mô hình embedding. Cùng một mô hình nhúng cả `class_descriptions` và `article_texts`, nên các vector của chúng có thể so sánh được.

#### a) Xác định hàm `find_closest()`

Hàm có hai đầu vào:

| Tham số | Ý nghĩa |
|---|---|
| `query_vector` | **Vector duy nhất** bạn muốn phân loại: một danh sách số duy nhất (1536 cho `text-embedding-3-small`). |
| `response_dict` | **Các ứng cử viên để so sánh với**: từ điển được trả về bởi `create_embeddings()`. Hàm đọc từng vector từ `response_dict["data"][i]["embedding"]`. |

```python
# --- Bước 3a: xác định find_closest ------
from scipy.spatial import distance


def find_closest(query_vector, response_dict):
    """Trả về {distance, index} của lớp gần nhất với query_vector."""
    # Tạo danh sách trống để thu thập một kết quả cho mỗi ứng cử viên
    distances = []

    # Vòng lặp qua mỗi embedding ứng cử viên (một cho mỗi lớp)
    for item in response_dict["data"]:
        # Tính toán cosine distance giữa vector truy vấn và embedding
        dist = distance.cosine(query_vector, item["embedding"])
        # Thêm khoảng cách và chỉ mục vào distances
        distances.append({"distance": dist, "index": item["index"]})

    # Trả về từ điển với khoảng cách nhỏ nhất (lớp gần nhất)
    return min(distances, key=lambda d: d["distance"])
```

- `min()` trả về một từ điển, không phải danh sách. `find_n_closest(..., n=1)[0]` cho cùng kết quả.
- Nó là `find_n_closest()` từ phần 3.3 với `n = 1`, được viết với `min()`.

#### b) Gọi hàm cho mỗi mục

```python
# --- Bước 3b: gọi find_closest một lần cho mỗi mục ------
for article, item_vector in zip(items, item_vectors):
    closest = find_closest(item_vector, class_response_dict)
    ...
```

Cái gì được chuyển vào:

| Tham số | Giá trị được chuyển | Tại sao |
|---|---|---|
| `response_dict` | `class_response_dict` | Các lớp là ứng cử viên. Mục tiêu là chọn **một lớp**, nên mỗi mục được so sánh với các embeddings lớp. Nó là **toàn bộ từ điển**, bởi vì hàm đọc `response_dict["data"]`. Nó giống nhau cho mỗi mục, nên nó không thay đổi bên trong vòng lặp. |
| `query_vector` | `item_vector` (một phần tử của `item_vectors`) | Mỗi bài viết được phân loại trên chính nó, nên mỗi vector bài viết có lượt là truy vấn. `item_vectors` là danh sách được xây dựng trong 5.2 từ `article_response_dict`: mỗi mục là giá trị dưới khóa `"embedding"` của một mục trong `["data"]`. Vòng lặp lấy **một vector** từ danh sách đó lần lượt. |

- `zip(items, item_vectors)` ghép đôi mỗi bài viết với vector của nó, theo thứ tự.
- Mỗi lần chuyển trả về `closest`, chẳng hạn như `{"distance": 0.31, "index": 0}`. `index` là vị trí của lớp chiến thắng trong `class_response_dict["data"]`, đó là vị trí trong `topics`.

Sai lầm phổ biến:

- Chuyển toàn bộ danh sách `item_vectors` như `query_vector`. Hàm cần **một** vector, không phải danh sách vector.
- Chuyển `article_response_dict` như `response_dict`. Điều đó so sánh mục với **các bài viết khác**, không phải **các lớp**.
- Hoán đổi hai đối số, hoặc nhúng các lớp và mục với các mô hình khác nhau.

### 5.4 Ánh xạ chỉ mục thành nhãn

`closest["index"]` là vị trí của lớp chiến thắng. Sử dụng nó để đọc nhãn từ `topics`.

```python
    # --- Bước 4: ánh xạ chỉ mục thành nhãn ------
    label = topics[closest["index"]]["label"]
    print(label, "|", article["headline"])
# Tech     | How NVIDIA GPUs Could Decide Who Wins the AI Race
# Sport    | 1.5 Billion Tune-in to the World Cup
# Science  | Scientists Make Breakthrough Discovery in Renewable Energy
```

Kết quả ở trên là kết quả dự kiến, không phải kết quả được đo lường.

Giới hạn và cải thiện:

- Các nhãn ngắn như "Business" mang ít ý nghĩa. Một mục về công ty AI có thể nằm trên "Business" thay vì "Tech".
- Làm cho mô tả lớp phong phú hơn, sau đó giữ `label` riêng cho đầu ra.

```python
topics = [
    {"label": "Tech",     "description": "Tech: technology, computers, software, AI, gadgets"},
    {"label": "Science",  "description": "Science: research, discoveries, space, energy, climate"},
    {"label": "Sport",    "description": "Sport: soccer, tennis, tournaments, athletes, matches"},
    {"label": "Business", "description": "Business: companies, markets, finance, economy, trade"},
]
class_descriptions = [topic["description"] for topic in topics]   # nhúng mô tả
# nhãn in ra cuối cùng vẫn đến từ topic["label"]
```

- Zero-shot classification không cần dữ liệu huấn luyện, nhưng độ chính xác phụ thuộc vào cách tốt như thế nào những mô tả lớp tách các lớp.
- Đối với tình cảm, hãy sử dụng các mô tả như "một bài đánh giá tích cực" và "một bài đánh giá tiêu cực".

---

## Tóm Tắt

| Nhiệm vụ | Cách |
|---|---|
| Cài đặt | `pip install openai scikit-learn matplotlib numpy scipy` |
| Kết nối | `client = OpenAI()` (đọc `OPENAI_API_KEY`) |
| Nhúng văn bản | `client.embeddings.create(model="text-embedding-3-small", input=text)` |
| Nhúng nhiều văn bản | `client.embeddings.create(model=..., input=[text1, text2, ...])` |
| Chuyển đổi phản hồi | `response_dict = response.model_dump()` |
| Mức sử dụng token | `response_dict['usage']['total_tokens']` |
| Lấy vector | `response_dict['data'][0]['embedding']` |
| Giảm xuống 2D | `TSNE(n_components=2, perplexity=...).fit_transform(array)` |
| Vẽ biểu đồ | `plt.scatter(x, y)` |
| Cảnh báo | t-SNE mất thông tin. Không tin tưởng khoảng cách giữa các cụm. |
| Định dạng đầu vào | `f"Headline: {...}\nTopic: {...}"` để tạo một chuỗi cho mỗi bản ghi |
| Nhúng danh sách | `create_embeddings(texts)` trả về `response.model_dump()` |
| Khoảng cách | `scipy.spatial.distance.cosine(query_vector, embedding)` (nhỏ hơn = gần hơn) |
| `n` gần nhất | Lưu trữ `{"distance", "index"}`, `sorted(..., key=...)`, lát `[:n]` |
| Ánh xạ quay lại | `articles[result["index"]]` |
| Khuyến nghị | Loại trừ các mục lịch sử, `np.mean(history_vectors, axis=0)`, sau đó `find_n_closest()` |
| Phân loại | Nhúng lớp và mục, `find_closest()` cho mỗi mục, `topics[closest["index"]]["label"]` |
