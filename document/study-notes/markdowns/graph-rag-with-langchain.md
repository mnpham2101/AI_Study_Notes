# Graph RAG with LangChain

## Introduction

Standard vector RAG retrieves chunks by semantic similarity. It works well for prose, but struggles when:

- Questions require following a **chain of relationships** ("Which organization developed the model that beat BERT?").
- Answers depend on **exact entity lookups** or structured traversal, not just similarity.
- Documents have rich relational structure — citation networks, organizational hierarchies, technical dependencies.

**Graph RAG** stores knowledge as a network of entities (nodes) and typed relationships (edges). Instead of similarity search, it generates a Cypher query and traverses the graph, returning structured facts that the LLM uses to compose an answer.

It covers:

- Loading and chunking documents.
- Converting text to graph documents with `LLMGraphTransformer`.
- Storing the knowledge graph in Neo4j.
- Querying with `GraphCypherQAChain`.
- Improving retrieval with schema filtering, Cypher validation, and few-shot prompting.

**Key concepts**

- **Node**: an entity in the graph. Has an `id`, a `type` (label), and optional properties. Examples: `Person`, `Concept`, `Organization`, `Model`.
- **Edge (Relationship)**: a directed, typed connection between two nodes. Examples: `DEVELOPED_BY`, `BASED_ON`, `PERFORMS`.
- **Graph database**: stores data as nodes and edges. Excels at multi-hop traversal that would require many joins in a relational database.
- **Neo4j**: a popular graph database. Accessed via the `bolt://` protocol. LangChain wraps it with `Neo4jGraph`.
- **Cypher**: Neo4j's query language. Pattern-matching syntax: `MATCH (n:Model)-[:DEVELOPED_BY]->(o:Organization) RETURN o`.
- **`LLMGraphTransformer`**: a LangChain component that uses an LLM to extract nodes and relationships from text, producing `GraphDocument` objects.
- **`GraphDocument`**: LangChain container for a graph extracted from one document. Holds `nodes` (list of `Node`) and `relationships` (list of `Relationship`).
- **`GraphCypherQAChain`**: a LangChain chain that takes a natural language question, generates Cypher, queries Neo4j, and passes the results to an LLM to produce an answer.

References:

- LangChain Neo4j integration: <https://python.langchain.com/docs/integrations/graphs/neo4j_cypher/>
- LLMGraphTransformer: <https://python.langchain.com/docs/how_to/graph_constructing/>
- Neo4j download: <https://neo4j.com/download/>

---

## Working with LangChain to build Graph RAG

![Graph RAG with LangChain — full pipeline: setup builds the knowledge graph; query phase uses GraphCypherQAChain](../assets/graph-rag-overview.svg)

The steps in this section:

1. Set up prerequisites.
2. Load and chunk documents.
3. Convert documents to graph documents.
4. Store the knowledge graph in Neo4j.
5. Query with `GraphCypherQAChain`.

### 1.1 Prerequisites

**1.1.1 Installing the packages**

See [section 1.1 in working-with-langchain.md](working-with-langchain.md#11-installing-the-packages) for the base LangChain packages. This guide also needs:

```bash
pip install langchain-community langchain-experimental langchain-openai neo4j wikipedia
```

| Package | Used for |
|---|---|
| `langchain-community` | `WikipediaLoader`, `Neo4jGraph`, `GraphCypherQAChain` |
| `langchain-experimental` | `LLMGraphTransformer` |
| `neo4j` | Python driver for the Neo4j database |
| `wikipedia` | Used internally by `WikipediaLoader` |

**1.1.2 Connecting to Neo4j**

Neo4j must be running before you connect. Download and start the desktop app from <https://neo4j.com/download/>, or run it with Docker. Credentials are set via environment variables.

```python
import os
from langchain_community.graphs import Neo4jGraph

graph = Neo4jGraph(
    url=os.environ["NEO4J_URI"],           # e.g. "bolt://localhost:7687"
    username=os.environ["NEO4J_USERNAME"], # default: "neo4j"
    password=os.environ["NEO4J_PASSWORD"]
)
```

- The `NEO4J_URI` uses the `bolt://` protocol.
- Never hard-code credentials. Store them in environment variables or a `.env` file.
- `graph` is the object used throughout — to store data, inspect the schema, and run Cypher.

---

### 1.2 Load and chunk documents

This guide uses `WikipediaLoader` to fetch Wikipedia articles. Any document loader from [section 1.2 in rag-with-langchain.md](rag-with-langchain.md#12-load-documents) works here.

Graph RAG uses `TokenTextSplitter` rather than `RecursiveCharacterTextSplitter` because the transformer processes each chunk independently and token limits matter more than paragraph boundaries.

```python
from langchain_community.document_loaders import WikipediaLoader
from langchain_text_splitters import TokenTextSplitter

# Load up to 3 Wikipedia articles about large language models
raw_documents = WikipediaLoader(query="large language model").load()

# Split into token-sized chunks
text_splitter = TokenTextSplitter(chunk_size=100, chunk_overlap=20)
documents = text_splitter.split_documents(raw_documents[:3])

print(documents[0])
# Document(page_content='A large language model (LLM) is a computational model...',
#           metadata={'title': 'Large language model', 'source': 'https://...'})
```

| Parameter | Guidance |
|---|---|
| `query` | The Wikipedia search term |
| `chunk_size` | Keep small (100–500 tokens) — `LLMGraphTransformer` calls the LLM once per chunk |
| `chunk_overlap` | 10–20 tokens; ensures entities that span a boundary appear in at least one chunk |

---

### 1.3 Convert documents to graph documents

![Graph structure: nodes are entities; edges are directed, typed relationships; LLMGraphTransformer extracts both from text automatically](../assets/graph-rag-structure.svg)

`LLMGraphTransformer` sends each chunk to an LLM, which extracts entities (nodes) and relationships (edges) and returns them as a `GraphDocument`.

```python
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer

llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")
llm_transformer = LLMGraphTransformer(llm=llm)

# One API call per chunk — keep chunks small
graph_documents = llm_transformer.convert_to_graph_documents(documents)

print(graph_documents[0])
# GraphDocument(
#   nodes=[
#     Node(id='Llm', type='Computational model'),
#     Node(id='Language Generation', type='Concept'),
#     Node(id='Ibm', type='Organization'), ...],
#   relationships=[
#     Relationship(
#       source=Node(id='Llm', type='Computational model'),
#       target=Node(id='Language Generation', type='Concept'),
#       type='CAPABLE_OF'), ...])
```

- `temperature=0` — deterministic extraction is important for consistent node and edge ids.
- The LLM decides what counts as an entity and which relationships to extract; a stronger model (e.g. `gpt-4o`) produces richer graphs.
- Each `GraphDocument` corresponds to one input chunk and contains a `nodes` list and a `relationships` list.

---

### 1.4 Store graph documents in Neo4j

```python
graph.add_graph_documents(
    graph_documents,
    include_source=True,   # link each node back to its source Document via a MENTIONS edge
    baseEntityLabel=True   # adds the __Entity__ label to every node for uniform queries
)
```

| Parameter | Effect |
|---|---|
| `include_source=True` | Creates a `(:Document)-[:MENTIONS]->(node)` edge for every extracted entity |
| `baseEntityLabel=True` | Tags each node with `__Entity__` so you can query all entities regardless of type |

Inspect the schema after storing:

```python
graph.refresh_schema()
print(graph.get_schema)
# Node properties:
# Document {title: STRING, id: STRING, text: STRING, source: STRING}
# Concept {id: STRING}
# Organization {id: STRING}
# The relationships:
# (:Document)-[:MENTIONS]->(:Organization)
# (:Concept)-[:DEVELOPED_BY]->(:Person)
```

Run a manual Cypher query to verify the data:

```python
results = graph.query("""
MATCH (m:Model {id: "Gpt-4"})-[:DEVELOPED_BY]->(org:Organization)
RETURN org
""")
print(results)
# [{'org': {'id': 'Openai'}}]
```

---

### 1.5 Query with GraphCypherQAChain

![GraphCypherQAChain flow: question → Cypher LLM (uses schema) → Neo4j query → QA LLM → answer](../assets/graph-rag-chain.svg)

`GraphCypherQAChain` wires the whole query pipeline together. Given a natural language question it:

1. Sends the question and the graph schema to a **Cypher LLM**, which generates a Cypher query.
2. Runs the Cypher query against Neo4j and collects the results.
3. Sends the original question plus the graph results to a **QA LLM**, which writes the final answer.

```python
from langchain_community.chains.graph_qa.cypher import GraphCypherQAChain
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")

chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True    # prints the generated Cypher and the graph results
)

result = chain.invoke({"query": "What is the most accurate model?"})
print(result["result"])
# > Generated Cypher: MATCH (m:Model) RETURN m ORDER BY m.accuracy DESC LIMIT 1
# > Full Context: [{'m': {'id': 'Artificial Neural Networks'}}]
# Artificial Neural Networks
```

How the input moves through the chain:

| Step | What happens |
|---|---|
| 1 | Question + graph schema → Cypher LLM → Cypher query string |
| 2 | Cypher query string → Neo4j → structured result rows |
| 3 | Question + result rows → QA LLM → plain text answer |

The `llm` argument sets both the Cypher LLM and the QA LLM. Use `cypher_llm` and `qa_llm` to set them separately — a larger model for Cypher generation and a cheaper one for the final answer.

---

## Improving graph retrieval

The main reliability challenge in graph RAG is the natural language → Cypher translation step. Three techniques address it.

### Filtering the schema

By default `GraphCypherQAChain` sends the full schema to the Cypher LLM. Unused node types add noise and can lead to incorrect queries.

```python
chain = GraphCypherQAChain.from_llm(
    graph=graph,
    llm=llm,
    exclude_types=["Concept"],   # hide the Concept node type from the LLM
    verbose=True
)
```

- `exclude_types` removes node types and their relationships from the schema sent to the LLM.
- Use it when certain node types are irrelevant to the queries you expect — fewer types means a simpler schema and fewer hallucinated relationships.

### Validating the Cypher query

LLMs frequently get relationship directions wrong (writing `(a)-[:R]->(b)` when the schema has `(b)-[:R]->(a)`).

```python
chain = GraphCypherQAChain.from_llm(
    graph=graph, llm=llm,
    validate_cypher=True    # automatically corrects relationship directions
)
```

With `validate_cypher=True` the chain:

1. Detects nodes and relationships in the generated Cypher.
2. Checks their directions against the stored schema.
3. Corrects any mismatches before running the query.

### Few-shot prompting

Providing example question–Cypher pairs steers the LLM toward the patterns that work for your specific graph schema.

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

examples = [
    {
        "question": "Which companies developed large language models?",
        "query": "MATCH (o:Organization)-[:DEVELOPS]->(m:Concept {id: 'Large Language Model'}) RETURN DISTINCT o.id",
    },
    {
        "question": "How many papers were published in 2016?",
        "query": "MATCH (p:Paper) WHERE p.year = 2016 RETURN count(p)",
    },
]

example_prompt = PromptTemplate.from_template(
    "User input: {question}\nCypher query: {query}"
)

cypher_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="You are a Neo4j expert. Given a question, write a Cypher query.\n\nSchema:\n{schema}\n",
    suffix="User input: {question}\nCypher query: ",
    input_variables=["question"],
)

chain = GraphCypherQAChain.from_llm(
    graph=graph, llm=llm,
    cypher_prompt=cypher_prompt,
    validate_cypher=True
)
```

- Use examples that reflect the relationship patterns and node types in your schema.
- 2–5 well-chosen examples are usually enough; more is not always better.
- Combine with `validate_cypher=True` for the best results.

---

## Summary

| Task | How |
|---|---|
| Install extras | `pip install langchain-community langchain-experimental neo4j wikipedia` |
| Connect to Neo4j | `Neo4jGraph(url=..., username=..., password=...)` |
| Load Wikipedia | `WikipediaLoader(query="...").load()` |
| Chunk for graphs | `TokenTextSplitter(chunk_size=100, chunk_overlap=20).split_documents(docs)` |
| Text → graph | `LLMGraphTransformer(llm=llm).convert_to_graph_documents(docs)` |
| Store graph | `graph.add_graph_documents(graph_docs, include_source=True, baseEntityLabel=True)` |
| Inspect schema | `graph.refresh_schema(); graph.get_schema` |
| Run Cypher | `graph.query("MATCH ...")` |
| Build chain | `GraphCypherQAChain.from_llm(llm=llm, graph=graph)` |
| Query chain | `chain.invoke({"query": "..."})["result"]` |
| Filter schema | `exclude_types=[...]` on `from_llm()` |
| Validate Cypher | `validate_cypher=True` on `from_llm()` |
| Few-shot Cypher | `cypher_prompt=FewShotPromptTemplate(...)` on `from_llm()` |
