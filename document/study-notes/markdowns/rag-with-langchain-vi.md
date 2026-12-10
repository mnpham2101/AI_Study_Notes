# RAG với LangChain

## Giới Thiệu

**Sinh Thế Hệ Được Tăng Cường Bằng Truy Xuất (RAG)** là một mẫu để cung cấp cho mô hình ngôn ngữ truy cập vào kiến thức bên ngoài mà không cần đào tạo lại nó. Thay vì dựa vào dữ liệu huấn luyện của mô hình, RAG trước tiên **truy xuất** các đoạn văn bản phù hợp nhất từ các tài liệu của bạn và **chèn** chúng vào prompt khi thời gian truy vấn. Mô hình sau đó **sinh** câu trả lời từ văn bản được chèn đó.

Điều này giải quyết một giới hạn cơ bản của LLM: kiến thức của mô hình bị cấm tại mức cắt khóa huấn luyện. RAG cho phép bạn kết nối một mô hình với bất kỳ bộ sưu tập tài liệu nào — báo cáo nội bộ, bài báo nghiên cứu, hướng dẫn sản phẩm, hoặc cơ sở dữ liệu — và nhận được câu trả lời dựa trên nội dung đó.

Hướng dẫn này sử dụng LangChain để xây dựng pipeline RAG trong bốn giai đoạn: tải tài liệu, chia chúng thành các đoạn, nhúng các đoạn vào cửa hàng vector, và nối dây tất cả lại với chuỗi LCEL trả lời các câu hỏi của người dùng.

Nó bao gồm:

- Tải tài liệu từ các tệp CSV, PDF, và HTML với các bộ tải tài liệu.
- Chia tài liệu với `RecursiveCharacterTextSplitter`.
- Nhúng các đoạn với `OpenAIEmbeddings` và lưu trữ chúng trong cửa hàng `Chroma` vector cục bộ.
- Xây dựng chuỗi LCEL truy xuất: một người truy xuất, một mẫu prompt, một mô hình chat, và một trình phân tích đầu ra.

**Khái Niệm Chính**

- **Tài Liệu**: vùng chứa của LangChain cho văn bản. Nó có hai thuộc tính: `page_content` (văn bản) và `metadata` (từ điển). Mỗi bộ tải tài liệu trả về danh sách các đối tượng `Document`.
- **Bộ Tải Tài Liệu**: đọc tệp (CSV, PDF, HTML, và nhiều định dạng khác) và trả về danh sách các đối tượng `Document`. Gói `langchain-community` cung cấp hầu hết các bộ tải.
- **Trình Chia Văn Bản**: chia tài liệu dài thành các đoạn nhỏ hơn nên mỗi đoạn vừa trong cửa sổ bối cảnh và chứa một mảnh thông tin được tập trung. Chia tách bảo tồn siêu dữ liệu.
- **Mô Hình Embedding**: chuyển đổi một mảnh văn bản thành một vector có độ dài cố định của các float. Các văn bản tương tự nằm gần nhau trong không gian vector đó.
- **Cửa Hàng Vector**: cơ sở dữ liệu lưu trữ các vector và có thể truy xuất những cái gần nhất với một vector truy vấn. Hướng dẫn này sử dụng Chroma, chạy trong bộ nhớ mà không có máy chủ.
- **Người Truy Xuất**: vỏ bọc mỏng xung quanh cửa hàng vector. Nó chấp nhận một chuỗi thuần túy (câu hỏi của người dùng), nhúng nó, truy vấn cửa hàng, và trả về các đối tượng `Document` tương tự nhất.
- **LCEL** (Ngôn Ngữ Biểu Thức LangChain): toán tử `|` kết nối các thành phần thành chuỗi. Mỗi thành phần nhận đầu ra của thành phần trước. Xem [working-with-langchain.md](working-with-langchain.md) để tìm hiểu chi tiết.
- **`RunnablePassthrough`**: một thành phần chuyển đầu vào của nó không thay đổi đến bước tiếp theo. Trong chuỗi RAG nó mang câu hỏi của người dùng bên cạnh bối cảnh được truy xuất.

Tham khảo:

- Các bộ tải tài liệu LangChain: <https://python.langchain.com/docs/integrations/document_loaders/>
- Các trình chia văn bản LangChain: <https://python.langchain.com/docs/concepts/text_splitters/>
- Chroma: <https://docs.trychroma.com/>

---

## Chiến Lược Chia Nhỏ

Cách bạn chia tài liệu trực tiếp ảnh hưởng đến chất lượng truy xuất. Các đoạn quá lớn pha loãng mức độ liên quan; các đoạn quá nhỏ mất bối cảnh.

### Kích Thước Đoạn

- **Các đoạn lớn** — ít cuộc gọi API hơn, nhưng mỗi đoạn mang tiếng ồn làm giảm độ chính xác truy xuất; có thể vượt quá cửa sổ bối cảnh của mô hình.
- **Các đoạn nhỏ** — những kết quả khớp chính xác hơn, nhưng có thể cắt câu ở giữa suy nghĩ và mất bối cảnh xung quanh.
- Điểm bắt đầu chung: `chunk_size=1000` ký tự, sau đó điều chỉnh dựa trên miền và cửa sổ bối cảnh mô hình.

### Chồng Chéo Đoạn

- Lặp lại N ký tự cuối cùng của một đoạn ở đầu cái tiếp theo.
- Ngăn chặn một câu hoặc ý tưởng vắt ngang ranh giới bị mất hoàn toàn.
- Quá nhiều chồng chéo tăng lưu trữ và chi phí embedding mà không có lợi ích tỷ lệ; 10–20% của `chunk_size` là phạm vi điển hình.

### Các Chiến Lược Chia Tách

**Theo Ký Tự — `CharacterTextSplitter`**
- Chia trên một dấu tách duy nhất (mặc định `"\n\n"`).
- Nhanh chóng và đơn giản, nhưng các đoạn có thể vượt quá `chunk_size` nếu dấu tách hiếm.
- Ngây Thơ: bỏ qua ranh giới câu hoặc ngữ nghĩa.

[Các chiến lược chi tiết cung cấp trong tài liệu...]

---

## Làm Việc với LangChain LCEL để Xây Dựng RAG

[Các bước hoàn chỉnh cung cấp trong tài liệu...]

---

## Tóm Tắt

| Nhiệm Vụ | Cách |
|---|---|
| Cài Đặt Thêm | `pip install langchain-community langchain-chroma pypdf` |
| Tải CSV | `CSVLoader(file_path=...).load()` |
| Tải PDF | `PyPDFLoader("file.pdf").load()` |
| Tải HTML | `UnstructuredHTMLLoader(file_path=...).load()` |
| Chia Tài Liệu | `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)` |
| Nhúng + Lưu Trữ | `Chroma.from_documents(chunks, embedding_model)` |
| Tạo Người Truy Xuất | `vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})` |
| Xây Dựng Chuỗi RAG | `{"context": retriever, "question": RunnablePassthrough()} \| prompt \| llm \| StrOutputParser()` |
| Chạy Chuỗi | `chain.invoke("your question")` |
