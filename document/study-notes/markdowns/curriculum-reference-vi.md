# Curriculum Reference — Các khái niệm chính & Thư viện

> **Mục đích:** Tài liệu tham khảo của Evaluator để đánh giá các dự án capstone. Mỗi khái niệm liệt kê các thư viện và framework được bao phủ trong khóa học. Dùng cái này để xác định xem học sinh đã áp dụng kiến thức bao phủ, có gaps, hay vượt ra ngoài curriculum.

---

## 1. Basic Setup & Authentication — Cài đặt cơ bản & Xác thực

**Thư viện / Frameworks**
- `openai` — `OpenAI()` client, `OPENAI_API_KEY` biến môi trường
- `pinecone` — `Pinecone()` client, `PINECONE_API_KEY` biến môi trường
- `chromadb` — `chromadb.PersistentClient()`, `chromadb.EphemeralClient()`
- `langchain`, `langchain-openai`, `langchain-huggingface`, `langchain-community`
- `transformers`, `datasets`, `huggingface_hub` — Hugging Face stack
- `neo4j` — connection via `bolt://` protocol, `NEO4J_URI / USERNAME / PASSWORD`
- `python-dotenv` (implied) — quản lý biến môi trường

---

## 2. API Calls (Chat Completions) — Gọi API (Chat Completions)

**Thư viện / Frameworks**
- `openai` — `client.chat.completions.create()`, `response.choices[0].message.content`
- `langchain-openai` — `ChatOpenAI`, `llm.invoke()`
- `langchain-huggingface` — `HuggingFacePipeline.from_model_id()`
- `tiktoken` — đếm token trước khi gọi API (`tiktoken.encoding_for_model()`)
- `asyncio` + `openai.AsyncOpenAI` — gọi batch concurrent

---

## 3. Tool Use (Function Calling) — Sử dụng Tool (Function Calling)

**Thư viện / Frameworks**
- `openai` — `tools=[...]`, `tool_choice`, `response.choices[0].message.tool_calls`
- `json` — `json.loads()` để parse tool arguments và trả về results
- `requests` — gọi HTTP bên trong tool implementations (external API pattern)

---

## 4. Chunking (Text Splitting) — Chunking (Text Splitting)

**Thư viện / Frameworks**
- `langchain-text-splitters` — `RecursiveCharacterTextSplitter`, `CharacterTextSplitter`, `TokenTextSplitter`
- `langchain-text-splitters` — `RecursiveCharacterTextSplitter.from_language()` (code-aware splitting)
- `langchain-experimental` — `SemanticChunker` (embedding-based splitting)
- `tiktoken` — tokenizer backend cho `TokenTextSplitter`

---

## 5. Embedding as Vectors — Embedding thành Vectors

**Thư viện / Frameworks**
- `openai` — `client.embeddings.create()`, model `text-embedding-3-small` / `text-embedding-3-large`
- `langchain-openai` — `OpenAIEmbeddings`
- `numpy` — `np.array()`, `np.mean(axis=0)` cho vector operations
- `scipy` — `scipy.spatial.distance.cosine()` cho similarity scoring
- `sklearn` — `sklearn.manifold.TSNE` cho dimensionality reduction
- `matplotlib` — `plt.scatter()` cho plotting embeddings

---

## 6. Vector Database Storage & Retrieval — Lưu trữ & Truy xuất Vector Database

**Thư viện / Frameworks**
- `chromadb` — `EphemeralClient`, `PersistentClient`, `HttpClient`; `collection.add()`, `collection.query()`, `collection.upsert()`, metadata filters (`$eq`, `$lt`, `$and`, etc.)
- `chromadb.utils.embedding_functions` — `OpenAIEmbeddingFunction`
- `langchain-chroma` — `Chroma.from_documents()`, `vector_store.as_retriever()`
- `pinecone` — `Pinecone()`, `ServerlessSpec`, `index.upsert()`, `index.query()`, `index.fetch()`; namespace management

---

## 7. Graph Database & Graph RAG — Graph Database & Graph RAG

**Thư viện / Frameworks**
- `neo4j` — Python driver, `bolt://` connection
- `langchain-community` — `Neo4jGraph`, `GraphCypherQAChain`, `WikipediaLoader`
- `langchain-experimental` — `LLMGraphTransformer` (text → `GraphDocument`)
- Cypher query language — schema filtering, few-shot Cypher prompting

---

## 8. Retriever — Retriever

**Thư viện / Frameworks**
- `langchain-chroma` — `vector_store.as_retriever(search_type="similarity"|"mmr"|"similarity_score_threshold", search_kwargs={"k": n})`
- `langchain-community` — `BM25Retriever` (sparse / keyword retrieval)
- `pinecone` — `index.query(vector=..., top_k=n, filter={...})` (manual retrieval pattern)

---

## 9. Prompt Templates — Roles & Inputs — Prompt Templates — Roles & Inputs

**Thư viện / Frameworks**
- `langchain-core` — `ChatPromptTemplate.from_messages()`, `PromptTemplate.from_template()`
- `langchain-core` — `FewShotChatMessagePromptTemplate`, `FewShotPromptTemplate`
- `langchain-core` — roles: `system`, `human`, `ai` tuples
- `openai` (raw) — `messages=[{"role": "system"|"user"|"assistant", "content": "..."}]`

---

## 10. Continuous Chatbot (Stateful Conversation) — Continuous Chatbot (Stateful Conversation)

**Thư viện / Frameworks**
- `openai` — stateless history pattern: append `assistant` message, resend full `messages` list mỗi turn
- `openai` — `stream=True`, `AsyncOpenAI` cho streaming output
- `tiktoken` — history trimming via token counting

---

## 11. Full RAG Pipeline — Full RAG Pipeline

**Thư viện / Frameworks**
- `langchain-community` — `CSVLoader`, `PyPDFLoader`, `UnstructuredHTMLLoader`
- `langchain-text-splitters` — `RecursiveCharacterTextSplitter`
- `langchain-openai` — `OpenAIEmbeddings`, `ChatOpenAI`
- `langchain-chroma` — `Chroma.from_documents()`
- `langchain-core` — `ChatPromptTemplate`, `RunnablePassthrough`, `StrOutputParser`
- `langchain-core` (LCEL) — `{"context": retriever, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()`
- `pinecone` + `openai` (raw) — manual RAG: `client.embeddings.create()` → `index.upsert()` → `index.query()` → `client.chat.completions.create()`
- `numpy`, `pandas` — batch preparation cho large ingestion
- `uuid` — stable / random record IDs

---

## 12. RAG Evaluation — Đánh giá RAG

**Thư viện / Frameworks**
- `ragas` — `faithfulness`, `context_precision`, `answer_relevancy`, `context_recall` metrics; `EvaluatorChain`
- LangSmith — `LangChainStringEvaluator` với `"qa"` evaluator type (LLM-as-judge, `CORRECT` / `INCORRECT` scoring)
- `openai` — LLM-as-judge pattern: grading prompt gửi đến `gpt-4o-mini`
- `scipy` — cosine similarity giữa answer và reference embeddings (manual evaluation)
- `openai` — `client.embeddings.create()` để embed answers và references trước khi so sánh

---

## Evaluation Rubric Notes — Ghi chú Rubric Đánh giá

| Tín hiệu | Diễn giải |
|---|---|
| Dùng thư viện bao phủ đúng cách | Trong curriculum |
| Triển khai cùng concept với uncovered library (ví dụ `llama-index`, `haystack`, `qdrant`) | Vượt ra ngoài curriculum |
| Bỏ qua chunking hoặc dùng fixed manual splits | Gap |
| Không có evaluation step | Gap |
| Dùng `SemanticChunker` hoặc `mmr` retrieval | Vượt ra ngoài coverage điển hình — advanced use của curriculum tools |
| Xây dựng Graph RAG (Neo4j + `LLMGraphTransformer`) | Advanced — bao phủ trong curriculum |
| Gọi OpenAI trực tiếp thay vì LangChain wrappers (hay ngược lại) | Chấp nhận được — cả hai được bao phủ |

---

## Specific Grading Notes — Ghi chú Grading Cụ thể

1. **LangChain tool use yêu cầu `@tool` decorator.** Một hàm được đăng ký như một LangChain tool phải được decorated với `@tool` từ `langchain_core.tools`. Implementations định nghĩa tool schemas thủ công (ví dụ raw dicts, `StructuredTool`, hoặc OpenAI-style JSON schemas) mà không dùng `@tool` được coi là vượt ra ngoài curriculum, bất kể chúng hoạt động đúng hay không.

2. **APIs, classes, và functions từ covered library không được dạy được coi là vượt ra ngoài curriculum.** Nằm trong curriculum có nghĩa là dùng specific APIs được giới thiệu trong study notes (liệt kê per concept ở trên). Dùng một class, method, hoặc parameter khác từ cùng library — một cái không được bao phủ trong notes — được coi là vượt ra ngoài curriculum, không phải gap. Ví dụ: `Chroma.from_texts()` thay vì `Chroma.from_documents()`, `index.query(id=...)` thay vì `index.query(vector=...)`, hoặc `PromptTemplate.from_file()` thay vì `PromptTemplate.from_template()`.
