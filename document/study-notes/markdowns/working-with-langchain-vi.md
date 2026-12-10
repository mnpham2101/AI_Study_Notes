# Làm Việc với LangChain

## Giới Thiệu

**LangChain** là một framework để xây dựng các ứng dụng trên các mô hình ngôn ngữ lớn (LLMs). Nó cung cấp một giao diện chung cho nhiều nhà cung cấp mô hình (OpenAI, Hugging Face, v.v.), cộng với các khối xây dựng cho các prompt, chuỗi, và công cụ. Bạn viết ứng dụng một lần và hoán đổi mô hình bên dưới.

LangChain xây dựng dựa trên ý tưởng về **prompting**: văn bản bạn gửi đến một mô hình để điều khiển phản hồi của nó. Hai ý tưởng từ các ghi chú trước carry over trực tiếp.

**Prompting có thể có các vai trò**

- Trong OpenAI API, một prompt là danh sách các tin nhắn, và mỗi tin nhắn có **vai trò**: `system` (quy tắc và nhân cách), `user` (câu hỏi), và `assistant` (trả lời trước). Xem [develop-ai-systems-with-openai.md](develop-ai-systems-with-openai.md).
- LangChain giữ cùng ý tưởng cho các mô hình chat, với các vai trò được đặt tên `system`, `human`, và `ai`.

**Prompting có thể có một template**

- Một prompt thường là cùng văn bản với chỉ một vài giá trị thay đổi, chẳng hạn như câu hỏi của người dùng.
- **Prompt template** là công thức có thể tái sử dụng cho văn bản đó. Nó giữ các phần cố định (hướng dẫn, bối cảnh) và **placeholders** mà bạn điền vào khi chạy.
- Một template có thể được xây dựng từ **các ví dụ**: các cặp câu hỏi-trả lời được hiển thị cho mô hình nên nó sao chép mẫu. Đây là **prompting ít shot**.

Nó bao gồm:

- LangChain là gì và nó phù hợp ở đâu.
- Cài đặt và kết nối với OpenAI và Hugging Face models.
- Gửi các prompt với vai trò, ví dụ, và template.
- Xâu chuỗi một template vào một mô hình với toán tử `|`.
- Xâu chuỗi các prompt, nên đầu ra của một prompt nguồn cấp cho cái tiếp theo.

Tên mô hình thay đổi theo thời gian, nên kiểm tra danh sách mô hình của nhà cung cấp.

Tham khảo:

- Tài liệu LangChain: <https://python.langchain.com/docs/introduction/>
- Tích hợp: <https://python.langchain.com/docs/integrations/providers/>

---

## Làm Việc với LangChain và OpenAI

**Khái niệm chính**

- **Gói tích hợp**: LangChain chia nhà cung cấp thành các gói riêng biệt, chẳng hạn như `langchain-openai` và `langchain-huggingface`. Chỉ cài đặt những gì bạn sử dụng.
- **Đối tượng LLM / mô hình chat**: vỏ bọc LangChain xung quanh một mô hình, chẳng hạn như `ChatOpenAI` hoặc `HuggingFacePipeline`. Mọi vỏ bọc có cùng phương pháp `invoke()`.
- **`invoke()`**: gửi một đầu vào và trả về đầu ra của mô hình.
- **Prompt template**: một prompt có thể tái sử dụng với `{placeholders}`. `PromptTemplate` là cho văn bản thuần túy. `ChatPromptTemplate` là cho các tin nhắn dựa trên vai trò. `FewShotPromptTemplate` xây dựng prompt từ danh sách các ví dụ.
- **Chuỗi**: vài thành phần được kết nối nên đầu ra của một cái nguồn cấp cho cái tiếp theo, ví dụ `template | llm`.
- **LCEL** (Ngôn Ngữ Biểu Thức LangChain): cú pháp để xây dựng các chuỗi. Toán tử `|` (pipe) kết nối các thành phần.

Tài liệu: [LangChain – Chat models](https://python.langchain.com/docs/concepts/chat_models/) · [Prompt templates](https://python.langchain.com/docs/concepts/prompt_templates/)

Các bước trong phần này:

1. Cài đặt các gói.
2. Kết nối với một mô hình (OpenAI hoặc Hugging Face).
3. Gửi các prompt: vai trò, ví dụ, template, sau đó invoke.

### 1.1 Cài Đặt Các Gói

```bash
pip install langchain langchain-openai langchain-huggingface
```

| Gói | Được sử dụng cho |
|---|---|
| `langchain` | Framework cốt lõi (`langchain-core` được cài đặt với nó và giữ các lớp prompt) |
| `langchain-openai` | `ChatOpenAI`, tích hợp OpenAI |
| `langchain-huggingface` | `HuggingFacePipeline`, tích hợp Hugging Face |

Tuyến Hugging Face cũng cần `transformers` và một backend như `torch`:

```bash
pip install transformers torch
```

Đặt khóa API của bạn làm biến môi trường. Không bao giờ mã hóa cứng hoặc commit nó lên git.

```bash
# macOS / Linux
export OPENAI_API_KEY="sk-..."

# Windows PowerShell
$env:OPENAI_API_KEY = "sk-..."
```

### 1.2 Kết Nối với LangChain

LangChain kết nối với một mô hình bằng cách tạo một đối tượng vỏ bọc. Cả hai ví dụ dưới đây kết thúc bằng cách gọi giống nhau, `llm.invoke(...)`, đó là điểm của framework.

#### Ví Dụ 1: kết nối với OpenAI

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4o-mini",
    # api_key="...",           # tùy chọn: đọc từ OPENAI_API_KEY nếu bỏ qua
)

response = llm.invoke("What is LangChain?")
print(response.content)
# LangChain is a framework designed for developing applications...
```

- `ChatOpenAI` đọc `OPENAI_API_KEY` từ môi trường. Chỉ chuyển `api_key=` nếu bạn phải.
- Các tham số khác: `max_completion_tokens` (độ dài phản hồi) và `temperature` (tính ngẫu nhiên).
- `invoke()` trả về một đối tượng tin nhắn. Văn bản nằm trong `response.content`.

#### Ví Dụ 2: kết nối với Hugging Face

```python
from langchain_huggingface import HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="meta-llama/Llama-3.2-3B-Instruct",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 100},
)

response = llm.invoke("What is Hugging Face?")
print(response)
# Hugging Face is a popular open-source artificial intelligence (AI) library...
```

- `from_model_id()` tải xuống mô hình và chạy nó **trên máy của bạn**.
- `model_id` là tên kho lưu trữ trên Hugging Face Hub. Các mô hình Llama bị cấm: chấp nhận giấy phép trên trang mô hình và đăng nhập bằng mã thông báo Hugging Face trước.
- `task="text-generation"` chọn loại pipeline.
- `pipeline_kwargs` chuyển các tùy chọn cho Hugging Face pipeline, chẳng hạn như `max_new_tokens`.
- `HuggingFacePipeline` là một LLM thuần túy, nên `invoke()` trả về một **chuỗi**, không phải một đối tượng tin nhắn.

Xem [working-with-hugging-face.md](working-with-hugging-face.md) cho phía Hugging Face.

| | `ChatOpenAI` | `HuggingFacePipeline` |
|---|---|---|
| Nơi mô hình chạy | Các máy chủ OpenAI | Máy của bạn |
| Cần | `OPENAI_API_KEY` | Tải xuống mô hình, mã thông báo Hub cho các mô hình bị cấm |
| `invoke()` trả về | Tin nhắn (`.content`) | Chuỗi |
| Tùy chọn Độ dài | `max_completion_tokens` | `max_new_tokens` |

### 1.3 Gửi các Prompt

Bước này kết hợp ba ý tưởng từ giới thiệu: **vai trò**, **ví dụ**, và một **template**. Nó sau đó gửi prompt đến một mô hình bằng cách xâu chuỗi.

Các mảnh:

| Mảnh | Lớp LangChain | Mục đích |
|---|---|---|
| Vai Trò | `ChatPromptTemplate.from_messages([...])` | Các tin nhắn được gắn thẻ `system`, `human`, `ai` |
| Trình Định Dạng Ví Dụ | `ChatPromptTemplate` hoặc `PromptTemplate` | Cho thấy cách một ví dụ được viết |
| Ví Dụ | danh sách từ điển | Các cặp câu hỏi-trả lời |
| Mẫu Ít Shot | `FewShotChatMessagePromptTemplate` (chat) hoặc `FewShotPromptTemplate` (văn bản) | Chèn tất cả các ví dụ vào prompt |
| Chuỗi | `template \| llm` | Lấp đầy template, sau đó gọi mô hình |

[Các ví dụ mã chi tiết được cung cấp trong tài liệu...]

---

## Tóm Tắt

| Nhiệm Vụ | Cách |
|---|---|
| Cài Đặt | `pip install langchain langchain-openai langchain-huggingface` |
| Kết Nối với OpenAI | `ChatOpenAI(model="gpt-4o-mini")` (đọc `OPENAI_API_KEY`) |
| Kết Nối với Hugging Face | `HuggingFacePipeline.from_model_id(model_id=..., task="text-generation", pipeline_kwargs={...})` |
| Gửi một Prompt | `llm.invoke("...")`, sau đó `.content` cho các mô hình chat |
| Template Văn Bản Thuần Túy | `PromptTemplate.from_template("... {x}")` |
| Vai Trò | `ChatPromptTemplate.from_messages([("system", ...), ("human", ...), ("ai", ...)])` |
| Ví Dụ (chat) | `FewShotChatMessagePromptTemplate(examples=..., example_prompt=...)` |
| Ví Dụ (văn bản) | `FewShotPromptTemplate(examples=..., example_prompt=..., suffix=..., input_variables=[...])` |
| Chuỗi | `template \| llm` (LCEL) |
| Chạy một Chuỗi | `chain.invoke({"placeholder": value})` |
| Xâu Chuỗi Các Prompt | `{"next_var": prompt_1 \| llm \| StrOutputParser()} \| prompt_2 \| llm \| StrOutputParser()` |
