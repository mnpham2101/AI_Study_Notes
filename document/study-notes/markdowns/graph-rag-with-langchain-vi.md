# Graph RAG với LangChain

## Giới Thiệu

Tìm kiếm Vector RAG tiêu chuẩn truy xuất các đoạn theo độ tương tự ngữ nghĩa. Nó hoạt động tốt cho văn bản, nhưng gặp khó khăn khi:

- Các câu hỏi yêu cầu tuân theo một **chuỗi các mối quan hệ** ("Tổ chức nào phát triển mô hình đánh bại BERT?").
- Các câu trả lời phụ thuộc vào **tra cứu thực thể chính xác** hoặc duyệt qua có cấu trúc, không chỉ độ tương tự.
- Các tài liệu có cấu trúc quan hệ phong phú — mạng lưới trích dẫn, hệ thống phân cấp tổ chức, phụ thuộc kỹ thuật.

**Graph RAG** lưu trữ kiến thức dưới dạng mạng các thực thể (nút) và các mối quan hệ được nhập (cạnh). Thay vì tìm kiếm độ tương tự, nó tạo ra một truy vấn Cypher và duyệt qua biểu đồ, trả về các sự kiện có cấu trúc mà LLM sử dụng để sáng tạo một câu trả lời.

Nó bao gồm:

- Tải và chia tài liệu thành các đoạn.
- Chuyển đổi văn bản thành các tài liệu biểu đồ bằng `LLMGraphTransformer`.
- Lưu trữ biểu đồ kiến thức trong Neo4j.
- Truy vấn với `GraphCypherQAChain`.
- Cải thiện truy xuất bằng lọc lược đồ, xác thực Cypher, và prompting ít shot.

**Khái Niệm Chính**

- **Nút**: một thực thể trong biểu đồ. Có một `id`, một `type` (nhãn), và các thuộc tính tùy chọn. Ví dụ: `Person`, `Concept`, `Organization`, `Model`.
- **Cạnh (Mối Quan Hệ)**: một kết nối được định hướng và được nhập giữa hai nút. Ví dụ: `DEVELOPED_BY`, `BASED_ON`, `PERFORMS`.
- **Cơ Sở Dữ Liệu Biểu Đồ**: lưu trữ dữ liệu dưới dạng nút và cạnh. Xuất sắc ở duyệt qua nhiều bước sẽ yêu cầu nhiều nối trong cơ sở dữ liệu quan hệ.
- **Neo4j**: cơ sở dữ liệu biểu đồ phổ biến. Được truy cập qua giao thức `bolt://`. LangChain bọc nó bằng `Neo4jGraph`.
- **Cypher**: ngôn ngữ truy vấn Neo4j. Cú pháp khớp mẫu: `MATCH (n:Model)-[:DEVELOPED_BY]->(o:Organization) RETURN o`.
- **`LLMGraphTransformer`**: thành phần LangChain sử dụng LLM để trích xuất nút và mối quan hệ từ văn bản, tạo ra các đối tượng `GraphDocument`.
- **`GraphDocument`**: vùng chứa LangChain cho biểu đồ được trích xuất từ một tài liệu. Giữ `nodes` (danh sách `Node`) và `relationships` (danh sách `Relationship`).
- **`GraphCypherQAChain`**: chuỗi LangChain lấy một câu hỏi ngôn ngữ tự nhiên, tạo Cypher, truy vấn Neo4j, và chuyển các kết quả cho LLM để tạo ra một câu trả lời.

Tham khảo:

- Tích hợp Neo4j LangChain: <https://python.langchain.com/docs/integrations/graphs/neo4j_cypher/>
- LLMGraphTransformer: <https://python.langchain.com/docs/how_to/graph_constructing/>
- Tải xuống Neo4j: <https://neo4j.com/download/>

---

## Làm Việc với LangChain để Xây Dựng Graph RAG

[Các bước hoàn chỉnh cung cấp trong tài liệu...]

---

## Cải Thiện Truy Xuất Biểu Đồ

Thách thức độ tin cậy chính trong Graph RAG là bước dịch ngôn ngữ tự nhiên → Cypher. Ba kỹ thuật giải quyết nó.

### Lọc Lược Đồ

Theo mặc định `GraphCypherQAChain` gửi lược đồ đầy đủ cho Cypher LLM. Các loại nút không sử dụng thêm tiếng ồn và có thể dẫn đến các truy vấn không chính xác.

```python
chain = GraphCypherQAChain.from_llm(
    graph=graph,
    llm=llm,
    exclude_types=["Concept"],   # ẩn loại nút Concept khỏi LLM
    verbose=True
)
```

### Xác Thực Truy Vấn Cypher

LLMs thường sai hướng mối quan hệ (viết `(a)-[:R]->(b)` khi lược đồ có `(b)-[:R]->(a)`).

```python
chain = GraphCypherQAChain.from_llm(
    graph=graph, llm=llm,
    validate_cypher=True    # tự động sửa hướng mối quan hệ
)
```

### Prompting Ít Shot

Cung cấp các cặp câu hỏi-Cypher ví dụ hướng LLM về các mẫu hoạt động cho lược đồ biểu đồ cụ thể của bạn.

[Ví dụ chi tiết cung cấp trong tài liệu...]

---

## Tóm Tắt

| Nhiệm Vụ | Cách |
|---|---|
| Cài Đặt Thêm | `pip install langchain-community langchain-experimental neo4j wikipedia` |
| Kết Nối với Neo4j | `Neo4jGraph(url=..., username=..., password=...)` |
| Tải Wikipedia | `WikipediaLoader(query="...").load()` |
| Chia Cho Biểu Đồ | `TokenTextSplitter(chunk_size=100, chunk_overlap=20).split_documents(docs)` |
| Văn Bản → Biểu Đồ | `LLMGraphTransformer(llm=llm).convert_to_graph_documents(docs)` |
| Lưu Trữ Biểu Đồ | `graph.add_graph_documents(graph_docs, include_source=True, baseEntityLabel=True)` |
| Kiểm Tra Lược Đồ | `graph.refresh_schema(); graph.get_schema` |
| Chạy Cypher | `graph.query("MATCH ...")` |
| Xây Dựng Chuỗi | `GraphCypherQAChain.from_llm(llm=llm, graph=graph)` |
| Truy Vấn Chuỗi | `chain.invoke({"query": "..."})["result"]` |
| Lọc Lược Đồ | `exclude_types=[...]` trên `from_llm()` |
| Xác Thực Cypher | `validate_cypher=True` trên `from_llm()` |
| Cypher Ít Shot | `cypher_prompt=FewShotPromptTemplate(...)` trên `from_llm()` |
