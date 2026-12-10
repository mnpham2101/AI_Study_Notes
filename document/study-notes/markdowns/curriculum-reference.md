# Curriculum Reference — Key Concepts & Libraries

> **Purpose:** Evaluator's reference for assessing capstone projects. Each concept lists the libraries and frameworks covered in the course. Use this to identify whether a student applied covered knowledge, has gaps, or went beyond the curriculum.

---

## 1. Basic Setup & Authentication

**Libraries / Frameworks**
- `openai` — `OpenAI()` client, `OPENAI_API_KEY` environment variable
- `pinecone` — `Pinecone()` client, `PINECONE_API_KEY` environment variable
- `chromadb` — `chromadb.PersistentClient()`, `chromadb.EphemeralClient()`
- `langchain`, `langchain-openai`, `langchain-huggingface`, `langchain-community`
- `transformers`, `datasets`, `huggingface_hub` — Hugging Face stack
- `neo4j` — connection via `bolt://` protocol, `NEO4J_URI / USERNAME / PASSWORD`
- `python-dotenv` (implied) — environment variable management

---

## 2. API Calls (Chat Completions)

**Libraries / Frameworks**
- `openai` — `client.chat.completions.create()`, `response.choices[0].message.content`
- `langchain-openai` — `ChatOpenAI`, `llm.invoke()`
- `langchain-huggingface` — `HuggingFacePipeline.from_model_id()`
- `tiktoken` — token counting before API calls (`tiktoken.encoding_for_model()`)
- `asyncio` + `openai.AsyncOpenAI` — concurrent batch calls

---

## 3. Tool Use (Function Calling)

**Libraries / Frameworks**
- `openai` — `tools=[...]`, `tool_choice`, `response.choices[0].message.tool_calls`
- `json` — `json.loads()` for parsing tool arguments and returning results
- `requests` — HTTP calls inside tool implementations (external API pattern)

---

## 4. Chunking (Text Splitting)

**Libraries / Frameworks**
- `langchain-text-splitters` — `RecursiveCharacterTextSplitter`, `CharacterTextSplitter`, `TokenTextSplitter`
- `langchain-text-splitters` — `RecursiveCharacterTextSplitter.from_language()` (code-aware splitting)
- `langchain-experimental` — `SemanticChunker` (embedding-based splitting)
- `tiktoken` — tokenizer backend for `TokenTextSplitter`

---

## 5. Embedding as Vectors

**Libraries / Frameworks**
- `openai` — `client.embeddings.create()`, model `text-embedding-3-small` / `text-embedding-3-large`
- `langchain-openai` — `OpenAIEmbeddings`
- `numpy` — `np.array()`, `np.mean(axis=0)` for vector operations
- `scipy` — `scipy.spatial.distance.cosine()` for similarity scoring
- `sklearn` — `sklearn.manifold.TSNE` for dimensionality reduction
- `matplotlib` — `plt.scatter()` for plotting embeddings

---

## 6. Vector Database Storage & Retrieval

**Libraries / Frameworks**
- `chromadb` — `EphemeralClient`, `PersistentClient`, `HttpClient`; `collection.add()`, `collection.query()`, `collection.upsert()`, metadata filters (`$eq`, `$lt`, `$and`, etc.)
- `chromadb.utils.embedding_functions` — `OpenAIEmbeddingFunction`
- `langchain-chroma` — `Chroma.from_documents()`, `vector_store.as_retriever()`
- `pinecone` — `Pinecone()`, `ServerlessSpec`, `index.upsert()`, `index.query()`, `index.fetch()`; namespace management

---

## 7. Graph Database & Graph RAG

**Libraries / Frameworks**
- `neo4j` — Python driver, `bolt://` connection
- `langchain-community` — `Neo4jGraph`, `GraphCypherQAChain`, `WikipediaLoader`
- `langchain-experimental` — `LLMGraphTransformer` (text → `GraphDocument`)
- Cypher query language — schema filtering, few-shot Cypher prompting

---

## 8. Retriever

**Libraries / Frameworks**
- `langchain-chroma` — `vector_store.as_retriever(search_type="similarity"|"mmr"|"similarity_score_threshold", search_kwargs={"k": n})`
- `langchain-community` — `BM25Retriever` (sparse / keyword retrieval)
- `pinecone` — `index.query(vector=..., top_k=n, filter={...})` (manual retrieval pattern)

---

## 9. Prompt Templates — Roles & Inputs

**Libraries / Frameworks**
- `langchain-core` — `ChatPromptTemplate.from_messages()`, `PromptTemplate.from_template()`
- `langchain-core` — `FewShotChatMessagePromptTemplate`, `FewShotPromptTemplate`
- `langchain-core` — roles: `system`, `human`, `ai` tuples
- `openai` (raw) — `messages=[{"role": "system"|"user"|"assistant", "content": "..."}]`

---

## 10. Continuous Chatbot (Stateful Conversation)

**Libraries / Frameworks**
- `openai` — stateless history pattern: append `assistant` message, resend full `messages` list each turn
- `openai` — `stream=True`, `AsyncOpenAI` for streaming output
- `tiktoken` — history trimming via token counting

---

## 11. Full RAG Pipeline

**Libraries / Frameworks**
- `langchain-community` — `CSVLoader`, `PyPDFLoader`, `UnstructuredHTMLLoader`
- `langchain-text-splitters` — `RecursiveCharacterTextSplitter`
- `langchain-openai` — `OpenAIEmbeddings`, `ChatOpenAI`
- `langchain-chroma` — `Chroma.from_documents()`
- `langchain-core` — `ChatPromptTemplate`, `RunnablePassthrough`, `StrOutputParser`
- `langchain-core` (LCEL) — `{"context": retriever, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()`
- `pinecone` + `openai` (raw) — manual RAG: `client.embeddings.create()` → `index.upsert()` → `index.query()` → `client.chat.completions.create()`
- `numpy`, `pandas` — batch preparation for large ingestion
- `uuid` — stable / random record IDs

---

## 12. RAG Evaluation

**Libraries / Frameworks**
- `ragas` — `faithfulness`, `context_precision`, `answer_relevancy`, `context_recall` metrics; `EvaluatorChain`
- LangSmith — `LangChainStringEvaluator` with `"qa"` evaluator type (LLM-as-judge, `CORRECT` / `INCORRECT` scoring)
- `openai` — LLM-as-judge pattern: grading prompt sent to `gpt-4o-mini`
- `scipy` — cosine similarity between answer and reference embeddings (manual evaluation)
- `openai` — `client.embeddings.create()` for embedding answers and references before comparing

---

## Evaluation Rubric Notes

| Signal | Interpretation |
|---|---|
| Uses covered libraries correctly | Within curriculum |
| Implements the same concept with an uncovered library (e.g. `llama-index`, `haystack`, `qdrant`) | Beyond curriculum |
| Skips chunking or uses fixed manual splits | Gap |
| No evaluation step | Gap |
| Uses `SemanticChunker` or `mmr` retrieval | Beyond typical coverage — advanced use of curriculum tools |
| Builds Graph RAG (Neo4j + `LLMGraphTransformer`) | Advanced — covered in curriculum |
| Calls OpenAI directly instead of LangChain wrappers (or vice versa) | Acceptable — both are covered |

---

## Specific Grading Notes

1. **LangChain tool use requires `@tool` decorator.** A function registered as a LangChain tool must be decorated with `@tool` from `langchain_core.tools`. Implementations that define tool schemas manually (e.g. raw dicts, `StructuredTool`, or OpenAI-style JSON schemas) without using `@tool` are considered beyond curriculum, regardless of whether they work correctly.

2. **APIs, classes, and functions from a covered library that were not taught are considered beyond curriculum.** Being within curriculum means using the specific APIs introduced in the study notes (listed per concept above). Using a different class, method, or parameter from the same library — one not covered in the notes — is treated as beyond curriculum, not as a gap. Examples: `Chroma.from_texts()` instead of `Chroma.from_documents()`, `index.query(id=...)` instead of `index.query(vector=...)`, or `PromptTemplate.from_file()` instead of `PromptTemplate.from_template()`.
