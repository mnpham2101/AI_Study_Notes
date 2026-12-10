# RAG with LangChain

## Introduction

**Retrieval-augmented generation (RAG)** is a pattern for giving a language model access to external knowledge without retraining it. Instead of relying on the model's training data, RAG fetches the most relevant passages from your own documents and injects them into the prompt at query time. The model then answers from that injected context.

This addresses a fundamental LLM limitation: the model's knowledge is frozen at its training cut-off. RAG lets you connect a model to any document collection — internal reports, research papers, product manuals, or databases — and get answers grounded in that content.

This guide uses LangChain to build a RAG pipeline in four stages: loading documents, splitting them into chunks, embedding the chunks into a vector store, and wiring everything together with an LCEL chain that answers user questions.

It covers:

- Loading documents from CSV, PDF, and HTML files with document loaders.
- Splitting documents with `RecursiveCharacterTextSplitter`.
- Embedding chunks with `OpenAIEmbeddings` and storing them in a local `Chroma` vector store.
- Building an LCEL retrieval chain: a retriever, a prompt template, a chat model, and an output parser.

**Key concepts**

- **Document**: LangChain's container for text. It has two attributes: `page_content` (the text) and `metadata` (a dict). Every document loader returns a list of `Document` objects.
- **Document loader**: reads a file (CSV, PDF, HTML, and many other formats) and returns a list of `Document` objects. The `langchain-community` package provides most loaders.
- **Text splitter**: breaks a long `Document` into smaller chunks so each chunk fits in a context window and contains a focused piece of information. Splitting preserves the metadata.
- **Embedding model**: converts a piece of text into a fixed-length vector of floats. Similar texts land close together in that vector space.
- **Vector store**: a database that stores vectors and can retrieve the ones closest to a query vector. This guide uses Chroma, which runs in memory without a server.
- **Retriever**: a thin wrapper around a vector store. It accepts a plain string (the user's question), embeds it, queries the store, and returns the most similar `Document` objects.
- **LCEL** (LangChain Expression Language): the `|` operator that connects components into a chain. Each component receives the output of the previous one. See [working-with-langchain.md](working-with-langchain.md) for a detailed introduction.
- **`RunnablePassthrough`**: a component that passes its input unchanged to the next step. In a RAG chain it carries the user's question alongside the retrieved context.

References:

- LangChain document loaders: <https://python.langchain.com/docs/integrations/document_loaders/>
- LangChain text splitters: <https://python.langchain.com/docs/concepts/text_splitters/>
- Chroma: <https://docs.trychroma.com/>

---

## Chunking strategy

How you split documents directly affects retrieval quality. Chunks that are too large dilute relevance; chunks that are too small lose context.

### Chunk size

- **Large chunks** — fewer API calls, but each chunk carries noise that lowers retrieval precision; may exceed the model's context window.
- **Small chunks** — more precise matches, but may cut sentences mid-thought and lose surrounding context.
- A common starting point: `chunk_size=1000` characters, then tune based on the domain and model context window.

### Chunk overlap

- Repeats the last N characters of a chunk at the start of the next.
- Prevents a sentence or idea that straddles a boundary from being lost entirely.
- Too much overlap increases storage and embedding cost without proportional benefit; 10–20% of `chunk_size` is a typical range.

### Splitting strategies

**By characters — `CharacterTextSplitter`**
- Splits on a single separator (default `"\n\n"`).
- Fast and simple, but chunks can exceed `chunk_size` if the separator is rare.
- Naive: ignores sentence or semantic boundaries.

**By characters recursively — `RecursiveCharacterTextSplitter`**
- Tries separators in order: `"\n\n"` → `"\n"` → `" "` → `""`, falling back to finer splits until chunks are small enough.
- Still character-based and naive, but produces more consistent chunk sizes than `CharacterTextSplitter`.
- Good default for plain text and prose.

**By language type — `RecursiveCharacterTextSplitter.from_language()`**
- Uses language-aware separators (e.g. for Python: `"\nclass "`, `"\ndef "`, `"\n\tdef "`).
- Keeps class and function definitions together instead of splitting them mid-body.
- Supported languages include Python, JavaScript, Markdown, HTML, and others.

**By tokens — `TokenTextSplitter`**
- Splits on token boundaries rather than characters.
- Directly respects the model's context window (tokens are what models count, not characters).
- Requires a tokenizer (e.g. `tiktoken` for OpenAI models).
- Avoids the risk of a character-sized chunk that is actually over the token limit.

**Semantic splitting — `SemanticChunker`**
- Embeds sentences and groups consecutive sentences whose embeddings are similar.
- Splits where the embedding similarity drops sharply (a "semantic break").
- Context-aware: chunks align with topic shifts rather than arbitrary character counts.
- Slower and more expensive than character-based methods because it calls the embedding API during splitting.

| Strategy | Speed | Context-aware | Best for |
|---|---|---|---|
| `CharacterTextSplitter` | Fast | No | Quick prototypes |
| `RecursiveCharacterTextSplitter` | Fast | No | General plain text |
| `from_language()` | Fast | Partial (syntax) | Source code |
| `TokenTextSplitter` | Fast | No | Models with strict token limits |
| `SemanticChunker` | Slow | Yes | High-quality retrieval on prose |

---

## Retrieval strategy

The retriever controls which chunks are returned for a given question. The right strategy depends on the query type and document content.

### Dense retrieval (default)

- Encodes each chunk as a single dense vector (all dimensions non-zero).
- Retrieves by cosine similarity between the query vector and chunk vectors.
- **Pros:** captures semantic meaning; finds relevant chunks even when phrasing differs.
- **Cons:** computationally expensive; less precise for exact keyword matches.
- Used by `Chroma`, Pinecone, and most vector stores with `search_type="similarity"`.

### Sparse retrieval

- Encodes text using word frequency; most vector components are zero.
- Retrieves by exact or near-exact word overlap.
- **Pros:** precise for keyword queries; handles rare words and proper nouns well; explainable.
- **Cons:** misses paraphrases; poor generalization to unseen vocabulary.

Common sparse methods:

- **TF-IDF** — scores words by how unique they are to a document relative to the whole collection.
- **BM25** — improves TF-IDF by dampening very high-frequency words; standard baseline for keyword search. Available via `BM25Retriever` in `langchain-community`.

### Choosing a strategy

| Situation | Recommended strategy |
|---|---|
| Questions phrased differently from the source text | Dense (semantic similarity) |
| Exact names, codes, or rare terms matter | Sparse (BM25) |
| Best of both worlds needed | Hybrid (dense + sparse combined) |
| Short, well-structured documents | Dense, small `k` |
| Large noisy corpora | BM25 or hybrid |

### `search_type` options in `as_retriever()`

- `"similarity"` — returns the top-k chunks by cosine similarity. Default and most common.
- `"mmr"` (Maximal Marginal Relevance) — balances relevance with diversity; avoids returning near-duplicate chunks.
- `"similarity_score_threshold"` — only returns chunks above a minimum similarity score; filters out weak matches.

---

## RAG evaluation strategy

RAG evaluation checks two distinct things: whether the retrieved chunks were relevant, and whether the generated answer is accurate and grounded in those chunks. A system can fail at either stage, so both need to be measured.

### What to evaluate

| Dimension | Question it answers |
|---|---|
| **Output accuracy** | Is the generated answer correct? |
| **Faithfulness** | Does the answer stay within what the retrieved context actually says? |
| **Context precision** | Are the retrieved chunks relevant to the question? |

### Output accuracy — string evaluation

- Compares the model's answer against a reference answer.
- An LLM-as-judge approach: a grading prompt sends the question, the reference answer, and the predicted answer to a model (e.g. `gpt-4o-mini`) and asks it to return `CORRECT` or `INCORRECT`.
- Available via `LangChainStringEvaluator` with the `"qa"` evaluator type in LangSmith.
- Good for quick pass/fail checks when you have a labelled test set.

### Faithfulness (Ragas)

- Measures whether every claim in the generated answer can be inferred from the retrieved context.
- Score = (claims supported by context) ÷ (total claims), normalized to [0, 1].
- A score of 1.0 means nothing was hallucinated beyond the provided context.
- Low faithfulness indicates the model is "making things up" despite relevant chunks being present.

### Context precision (Ragas)

- Measures how relevant the retrieved chunks are to the question.
- Normalized to [0, 1]; 1 means all retrieved chunks are on-topic.
- Low context precision means the retriever is returning noisy or unrelated chunks, which can mislead the model even before generation begins.
- Helps diagnose whether a poor answer comes from bad retrieval or bad generation.

### Ragas framework

- Open-source evaluation library designed for RAG pipelines.
- Integrates with LangChain via `EvaluatorChain`.
- Requires a question, the generated answer, and the retrieved context strings.
- Key metrics: `faithfulness`, `context_precision`, `answer_relevancy`, `context_recall`.
- Uses an LLM internally to score each metric, so it needs an API key.

### Choosing what to measure

- Start with **faithfulness** — if the model hallucinates, retrieval quality is irrelevant.
- Add **context precision** — if faithfulness is fine but answers are still wrong, the retriever may be returning off-topic chunks.
- Use **output accuracy** when you have a labelled dataset of question–answer pairs.

---

## Working with LangChain LCEL to build RAG and retrieval chain

![RAG with LangChain — full pipeline: setup phase builds the vector store once; query phase runs the LCEL chain for every question](../assets/rag-langchain-overview.svg)

The steps in this section:

1. Set up prerequisites.
2. Load documents.
3. Split documents into chunks.
4. Embed and store chunks.
5. Build the LCEL retrieval chain.

### 1.1 Prerequisites

**1.1.1 Installing the packages**

See [section 1.1 in working-with-langchain.md](working-with-langchain.md#11-installing-the-packages) for the base LangChain packages. This guide also needs:

```bash
pip install langchain-community langchain-chroma pypdf
```

| Package | Used for |
|---|---|
| `langchain-community` | Document loaders (CSV, PDF, HTML) |
| `langchain-chroma` | The `Chroma` vector store wrapper |
| `pypdf` | PDF parsing, used by `PyPDFLoader` |

**1.1.2 Connecting to LangChain**

See [section 1.2 in working-with-langchain.md](working-with-langchain.md#12-connecting-to-langchain) to create a `ChatOpenAI` model object. This guide uses `ChatOpenAI` as the LLM and `OpenAIEmbeddings` for embedding.

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# LLM — generates the final answer
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0           # deterministic answers for Q&A
    # reads OPENAI_API_KEY from the environment
)

# Embedding model — converts text to vectors
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
    # reads OPENAI_API_KEY from the environment
)
```

| Object | Class | Purpose in the RAG pipeline |
|---|---|---|
| `llm` | `ChatOpenAI` | Generates the final answer from the filled prompt |
| `embedding_model` | `OpenAIEmbeddings` | Converts document chunks and the user's question into vectors |

---

### 1.2 Load documents

![Document loaders: CSV, PDF, and HTML files are passed to a loader; each returns a list of Document objects with page_content and metadata](../assets/rag-langchain-document-loader.svg)

A **document loader** reads a file and returns a list of `Document` objects. Each `Document` has `page_content` (the text) and `metadata` (source, page number, row number, and so on).

The `langchain-community` package provides loaders for CSV, PDF, HTML, and dozens of other formats. Each loader has a `load()` method.

**Key concepts**

- **`CSVLoader`**: each row becomes one `Document`. The row's key-value pairs form the `page_content`.
- **`PyPDFLoader`**: each page becomes one `Document`.
- **`UnstructuredHTMLLoader`**: the whole file becomes one (or a few) `Document` objects.

The steps in this section:

1. Import the loader for your file type.
2. Create the loader with the file path.
3. Call `load()` to get the list of `Document` objects.

```python
# ---------------------------------------------------------------
# CSV — one Document per row
# ---------------------------------------------------------------
from langchain_community.document_loaders.csv_loader import CSVLoader

csv_loader = CSVLoader(file_path="data/teams.csv")
documents = csv_loader.load()
print(documents[0])
# Document(page_content='Team: Nationals\nPayroll: 81.34\nWins: 98',
#           metadata={'source': 'data/teams.csv', 'row': 0})

# ---------------------------------------------------------------
# PDF — one Document per page
# ---------------------------------------------------------------
from langchain_community.document_loaders import PyPDFLoader

pdf_loader = PyPDFLoader("data/research_paper.pdf")
documents = pdf_loader.load()
print(documents[0])
# Document(page_content='Retrieval-Augmented Generation for...',
#           metadata={'source': 'data/research_paper.pdf', 'page': 0})

# ---------------------------------------------------------------
# HTML — one Document per file (or section)
# ---------------------------------------------------------------
from langchain_community.document_loaders import UnstructuredHTMLLoader

html_loader = UnstructuredHTMLLoader(file_path="data/page.html")
documents = html_loader.load()
print(documents[0].metadata)
# {'source': 'data/page.html'}
```

| Loader | File | One `Document` per | Metadata keys |
|---|---|---|---|
| `CSVLoader` | `.csv` | Row | `source`, `row` |
| `PyPDFLoader` | `.pdf` | Page | `source`, `page` |
| `UnstructuredHTMLLoader` | `.html` | File (or section) | `source` |

---

### 1.3 Split documents into chunks

![Text splitting: a long Document is split into smaller chunks by RecursiveCharacterTextSplitter; each chunk overlaps the previous by chunk_overlap characters](../assets/rag-langchain-text-splitter.svg)

LLM context windows have a token limit. A document with hundreds of pages cannot fit in a single prompt. Splitting also ensures that each chunk contains a focused piece of information, so the retriever returns precisely what the question needs.

LangChain provides two text splitters:

- **`CharacterTextSplitter`**: splits on a single separator (default `"\n\n"`). Chunks can exceed `chunk_size` if the separator does not appear often enough.
- **`RecursiveCharacterTextSplitter`**: tries a list of separators in order (`"\n\n"`, `"\n"`, `" "`, `""`), falling back to a finer one when chunks are still too long. Produces more consistent chunk sizes. Prefer this for most documents.

**`chunk_overlap`** repeats the last N characters of a chunk at the start of the next. This preserves context across chunk boundaries — a sentence that begins near the end of one chunk is not lost.

The steps in this section:

1. Create the splitter with `chunk_size` and `chunk_overlap`.
2. Call `split_documents()` with the list from the loader.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,     # maximum characters per chunk
    chunk_overlap=200    # characters repeated from the previous chunk
)

# split_documents() works on Document objects and preserves metadata.
# split_text() works on a plain string and returns list[str].
chunks = splitter.split_documents(documents)

print(len(chunks))                              # number of chunks produced
print(chunks[0].page_content[:80])              # first 80 characters of chunk 0
print(chunks[0].metadata)                       # same source and page as the original
```

| Method | Input | Output | Metadata |
|---|---|---|---|
| `split_text(text)` | `str` | `list[str]` | None |
| `split_documents(docs)` | `list[Document]` | `list[Document]` | Preserved from source |

Tip: set `chunk_size` to roughly one-third of the model's context window, and `chunk_overlap` to 10–20% of `chunk_size`.

---

### 1.4 Embed and store chunks

![Embedding and storage: document chunks are converted to vectors by OpenAIEmbeddings and stored in Chroma; a retriever wraps the store to serve similarity queries](../assets/rag-langchain-embedding-storage.svg)

Embedding converts each chunk into a vector of floats. The vector store indexes these vectors so it can retrieve the closest ones to any query vector at run time. This step makes retrieval possible.

This guide uses `OpenAIEmbeddings` and `Chroma`.

- **`OpenAIEmbeddings`**: calls the OpenAI embedding API. `text-embedding-3-small` returns a 1536-dimensional vector per chunk.
- **`Chroma`**: a local, in-memory vector store. `Chroma.from_documents()` embeds all chunks and stores them in one call.

The steps in this section:

1. Call `Chroma.from_documents()` to embed all chunks and store them.
2. Create a retriever from the vector store with `as_retriever()`.

```python
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

# ---------------------------------------------------------------
# Step 1: Embed all chunks and store them in a local Chroma index.
# This calls the OpenAI embedding API once per chunk.
# ---------------------------------------------------------------
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model
)

# ---------------------------------------------------------------
# Step 2: Wrap the store in a retriever.
# search_type="similarity" uses cosine similarity.
# k=3 returns the three most similar chunks for each query.
# ---------------------------------------------------------------
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)
```

What `as_retriever()` returns: an object that, given a plain string question, embeds the question with the same `embedding_model`, queries the vector store, and returns the top `k` chunks as a list of `Document` objects. The LCEL chain calls this automatically when the chain runs.

| Object | What it holds |
|---|---|
| `vector_store` | All chunk vectors and their metadata, stored in Chroma |
| `retriever` | The same store, wrapped so a string input returns `list[Document]` |

---

### 1.5 Build the LCEL retrieval chain

![LCEL retrieval chain: a question enters the chain; the retriever fetches context while RunnablePassthrough carries the question; both feed ChatPromptTemplate, then ChatOpenAI, then StrOutputParser returns the answer](../assets/rag-langchain-lcel-chain.svg)

The LCEL retrieval chain connects four components with the `|` operator. Each component receives the output of the previous one. The chain takes a plain string question and returns a plain string answer.

**How the chain works**

The first component is a dict that runs two things in parallel on the same input (the user's question):

- `"context": retriever` — the retriever embeds the question, queries the vector store, and returns the top `k` chunks joined as a string.
- `"question": RunnablePassthrough()` — the question passes through unchanged.

The result `{"context": "...", "question": "..."}` fills both placeholders in the `ChatPromptTemplate`. The model generates an answer from that combined prompt, and `StrOutputParser` extracts the text from the returned `AIMessage`.

The steps in this section:

1. Build the prompt template with `{context}` and `{question}` placeholders.
2. Assemble the chain with the `|` operator.
3. Invoke the chain with a plain string question.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------
# Step 1: Prompt template
# {context}  is filled by the retriever (the top-k chunks)
# {question} is filled by RunnablePassthrough (the original input)
# ---------------------------------------------------------------
prompt = ChatPromptTemplate.from_template("""
Use the following context to answer the question.
If you don't know the answer, say you don't know.

Context: {context}

Question: {question}
""")

# ---------------------------------------------------------------
# Step 2: Assemble the chain
# ---------------------------------------------------------------
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ---------------------------------------------------------------
# Step 3: Invoke
# ---------------------------------------------------------------
result = chain.invoke("What are the key findings in the paper?")
print(result)
# The key findings are: RAG models set new records on open-domain QA tasks...
```

How the input moves through the chain:

| Step | Component | Receives | Returns |
|---|---|---|---|
| 1 | `{"context": retriever, "question": RunnablePassthrough()}` | `str` (the question) | `{"context": str, "question": str}` |
| 2 | `prompt` | `{"context": "...", "question": "..."}` | `ChatPromptValue` (filled prompt) |
| 3 | `llm` | `ChatPromptValue` | `AIMessage` |
| 4 | `StrOutputParser()` | `AIMessage` | `str` (plain text answer) |

**Clarifying the LCEL model**

Your model of the four-component chain is correct. One important clarification: the document loading, splitting, embedding, and vector store creation (sections 2–4) are **setup steps** that run once. They are not part of the LCEL chain. Only the **retriever** — derived from the finished vector store — is part of the chain, as the component that fetches context at query time.

```python
# Setup — run once to build the vector store
documents = loader.load()
chunks    = splitter.split_documents(documents)
store     = Chroma.from_documents(chunks, embedding_model)
retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# Chain — run for every user question
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
result = chain.invoke("What are the key findings?")
```

The chain's first component `{"context": retriever, "question": RunnablePassthrough()}` is a `RunnableParallel` created automatically by LangChain when you place a dict in the chain. It runs both values on the same input and returns a dict with the same keys.

---

## Summary

| Task | How |
|---|---|
| Install extras | `pip install langchain-community langchain-chroma pypdf` |
| Load CSV | `CSVLoader(file_path=...).load()` |
| Load PDF | `PyPDFLoader("file.pdf").load()` |
| Load HTML | `UnstructuredHTMLLoader(file_path=...).load()` |
| Split documents | `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)` |
| Embed + store | `Chroma.from_documents(chunks, embedding_model)` |
| Create retriever | `vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})` |
| Build RAG chain | `{"context": retriever, "question": RunnablePassthrough()} \| prompt \| llm \| StrOutputParser()` |
| Run chain | `chain.invoke("your question")` |
