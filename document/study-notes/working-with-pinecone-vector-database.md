# Working with Pinecone (Managed Vector Database)

## Introduction

**Pinecone** is a **managed (cloud) vector database**. You do not install or run a database server. You create an account, get an API key, and call Pinecone over the network with a Python client. This guide uses it with the OpenAI embedding models from [working-with-openai-embeddings.md](working-with-openai-embeddings.md) and follows the same structure as [working-with-chroma-vector-database.md](working-with-chroma-vector-database.md). The general ideas (why a vector database, metadata, ANN search) are explained there and are not repeated here.

It covers:

- Pinecone's own concepts: organization, project, index, namespace, record.
- Pod-based and serverless indexes.
- Installing, connecting, creating an index, adding, updating, deleting, querying, fetching, filtering, and inspecting.
- A comparison with Chroma.

References:

- Pinecone docs: <https://docs.pinecone.io/>
- Python SDK: <https://github.com/pinecone-io/pinecone-python-client>

---

### Concepts introduced by Pinecone

| Concept | What it is | Closest Chroma idea |
|---|---|---|
| **Organization** | The top-level account. Owns billing, members, and projects. | none (Chroma has no accounts when run locally) |
| **Project** | A group of indexes and API keys inside an organization. Usually one per app or environment (dev, prod). | none |
| **Index** | The main storage unit. It holds vectors and serves queries. Fixed `dimension` and `metric`. | collection |
| **Namespace** | A partition **inside** an index. Queries run against one namespace at a time. | none (use separate collections or a metadata filter) |
| **Record** | One stored item: `id`, `values` (the vector), and optional `metadata`. | item |

#### Hierarchy

```
Organization
└── Project                      (API keys belong to a project)
    └── Index                    (dimension + metric + spec, fixed at creation)
        ├── Namespace "books"
        │   ├── Record  id="b1"  values=[...]  metadata={...}
        │   └── Record  id="b2"  ...
        └── Namespace "movies"
            └── Record  id="m1"  ...
```

How it is used:

1. **Organization**: you sign up once. It is where you manage billing and invite people.
2. **Project**: create one per application or environment. An **API key is tied to one project** and can only see that project's indexes.
3. **Index**: create one per kind of vector. All records in an index must have the **same dimension** (1536 for `text-embedding-3-small`) and are compared with the same **metric**.
4. **Namespace**: split one index into groups, for example one per customer, per language, or per document type. A query searches **one namespace only**, so data in other namespaces is never touched. Namespaces are created automatically on the first upsert. If you do not give one, the record goes to the default namespace (`""`).
5. **Record**: the vector and its metadata. The record `id` is unique **within a namespace**.

#### Index vs namespace

| | Index | Namespace |
|---|---|---|
| Created with | `create_index()` (takes seconds to minutes) | Automatically, by upserting into it |
| Dimension and metric | Set when created. Cannot change. | Inherited from the index |
| Cost | Each index is a billable unit and the plan limits how many you can have. | Free to add many |
| Best for | Different embedding models or dimensions | Separating data that shares a model: tenants, languages, environments |

Tip: for a multi-tenant app, use **one index with one namespace per tenant**. It isolates the data and avoids creating many indexes.

#### Pod-based vs serverless

An index runs on one of two architectures. You choose it with the `spec` argument when you create the index.

| | Serverless | Pod-based |
|---|---|---|
| Capacity | Scales automatically. No sizing. | You pick pod type (`p1`, `p2`, `s1`), size, number of pods and replicas. |
| Billing | Pay for storage and for read/write operations used. | Pay for the pods running, whether used or not. |
| Setup | `ServerlessSpec(cloud, region)` | `PodSpec(environment, pod_type, pods, replicas)` |
| Namespaces | Supported | Supported |
| Consistency | Eventually consistent: a write may take a moment to show in query and fetch. | Also eventually consistent, usually faster to show. |
| Free plan | Available | Not available |
| Status | **Recommended default.** Gets new features first. | Older option. Use only if you need fixed, predictable capacity. |

This guide uses **serverless**. Details of plans, regions, and limits change over time. Check the current pricing and limits page before relying on them.

---

## 1. Working with Pinecone

**Key concepts**

- **`Pinecone`**: the client object. It manages indexes (create, list, describe, delete).
- **`Index`**: a handle to one index. It manages records (upsert, query, fetch, update, delete).
- **Record**: `id`, `values`, `metadata`.
- **You supply the vectors.** A plain Pinecone index does not call an embedding model for you. Create embeddings first (for example with OpenAI) and send the numbers. (Pinecone also offers indexes with hosted embedding models. See the note in 1.3.)

Docs: [Pinecone – Quickstart](https://docs.pinecone.io/guides/get-started/quickstart)


The steps in this section:

1. Install the SDK and get an API key.
2. Connect to the database.
3. Create an index.
4. Delete the index.
5. Inspect records.
6. Add data.
7. Update and delete.
8. Query and fetch.
9. Filter with metadata.

### 1.1 Installing and getting an API key

Requirements: a recent Python 3 (check the SDK page for the current minimum).

```bash
pip install pinecone openai
```

The package is named `pinecone`. The old name `pinecone-client` is deprecated. If both are installed, uninstall the old one first.

Check the install:

```python
import pinecone

print(pinecone.__version__)
```

**Getting an API key**

1. Sign up at <https://app.pinecone.io/>. This creates your organization and a first project.
2. In the console, open your project and go to **API Keys**.
3. Create a key (or copy the default one) and store it safely.

Put the key in the environment, never in code or git:

```bash
# macOS / Linux
export PINECONE_API_KEY="pcsk_..."
export OPENAI_API_KEY="sk-..."

# Windows PowerShell
$env:PINECONE_API_KEY = "pcsk_..."
$env:OPENAI_API_KEY = "sk-..."
```

Notes:

- The key belongs to **one project**. Another project needs its own key.
- A key you lose cannot be read again. Create a new one.
- Pinecone has no local mode. Every call goes to the cloud, so you need internet access and an account.

### 1.2 Connecting to the database

**Key concepts**

- `Pinecone(api_key=...)` creates the client. If you omit `api_key`, it reads `PINECONE_API_KEY`.
- The client works at the **project** level. To work with records, get an `Index` handle from it.

Docs: [Pinecone – Python SDK](https://docs.pinecone.io/reference/python-sdk)

```python
import os
from pinecone import Pinecone

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])   # or Pinecone() to use the env var

print(pc.list_indexes().names())       # names of the existing indexes; [] if none
```

Compared with Chroma:

- There is no `heartbeat()`. A successful `list_indexes()` call shows that the key works.
- A wrong key raises an authentication error on the first call, not when you create the client.

### 1.3 Creating an index

**Key concepts**

- `create_index()` makes a new index. It fails if the name already exists, so check with `has_index()` first.
- `dimension` must match the embedding model. `text-embedding-3-small` gives **1536**.
- `metric` is the similarity measure: `"cosine"` (default), `"euclidean"`, or `"dotproduct"`. Use `cosine` to match the OpenAI notes.
- `spec` selects serverless or pod-based, plus the cloud and region.
- Both `dimension` and `metric` are **fixed** once the index exists.

Docs: [Pinecone – Create an index](https://docs.pinecone.io/guides/index-data/create-an-index)

```python
from pinecone import ServerlessSpec

index_name = "products"

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=1536,                  # must match the embedding model
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index = pc.Index(index_name)             # handle used for all record operations
```

| Argument | What it does |
|---|---|
| `name` | Index name. Lowercase letters, digits, and hyphens. Unique in the project. |
| `dimension` | Length of every vector. |
| `metric` | `"cosine"`, `"euclidean"`, or `"dotproduct"`. |
| `spec` | `ServerlessSpec(cloud=..., region=...)` or `PodSpec(...)`. |

Useful index calls:

```python
print(pc.describe_index(index_name))     # dimension, metric, host, status, spec
print(pc.list_indexes())
```

Notes:

- Creation is not instant. `create_index()` waits until the index is ready by default. If you set `timeout=-1`, it returns at once and you must check `pc.describe_index(name).status["ready"]`.
- The available clouds and regions depend on your plan. The free plan allows only some of them. The console shows the options.
- `pc.Index(name)` looks up the index host for you. In production code you can pass the host directly (`pc.Index(host="...")`) to skip that lookup.
- **Embedding with Pinecone:** instead of sending your own vectors, you can create an index tied to a Pinecone-hosted model with `create_index_for_model()` and then upsert and search with plain text. This guide uses the standard index with OpenAI vectors so the vectors match the other notes.

### 1.4 Deleting the index

**Key concepts**

- `delete_index()` removes the index and **all its data**. It cannot be undone.
- Indexes can have **deletion protection**. If enabled, turn it off first.
- Index-level calls (create, delete) come first in this guide. The data examples in 1.5 to 1.9 need the index from 1.3, so run the delete **last**, when you are finished.

```python
pc.delete_index(index_name)

print(pc.has_index(index_name))      # False
```

If deletion protection is on:

```python
pc.configure_index(index_name, deletion_protection="disabled")
pc.delete_index(index_name)
```

Tips:

- To empty an index but keep it, use `index.delete(delete_all=True, namespace=...)` for each namespace instead.
- To start fresh in a script: `if pc.has_index(name): pc.delete_index(name)`, then create it again.
- Remember the free plan limits the number of indexes. Delete the ones you no longer use.

### 1.5 Inspecting records

**Key concepts**

- The examples assume the five products from 1.6 are already in the `shop` namespace. On an empty index the stats show zero records and `fetch()` returns nothing.
- `describe_index_stats()` shows how many records are in the index and in each namespace.
- `fetch()` shows the full content of chosen records.
- `list()` yields record ids (serverless indexes), optionally by id prefix.

```python
stats = index.describe_index_stats()
print(stats)
# {'dimension': 1536,
#  'namespaces': {'shop': {'vector_count': 5}},
#  'total_vector_count': 5, ...}

print(stats.namespaces["shop"].vector_count)     # records in one namespace

# List ids (they come in pages). Useful for browsing or copying data.
for id_batch in index.list(namespace="shop"):
    print(id_batch)                              # e.g. ['p1', 'p2', 'p3', 'p4', 'p5']

# Prefix listing works when ids have a structure such as "doc1#chunk1"
# for id_batch in index.list(prefix="doc1#", namespace="shop"): ...

# Read the stored vector and metadata of one record
record = index.fetch(ids=["p1"], namespace="shop").vectors["p1"]
print(record.metadata)
print(len(record.values))                        # 1536
```

Notes:

- Stats can be a few seconds behind recent writes (eventual consistency).
- There is no `peek()` or `count()`. Use `describe_index_stats()` for counts and `list()` + `fetch()` to browse.
- Giving ids a prefix like `doc1#chunk0` makes it easy to list, fetch, and delete all chunks of one document.

### 1.6 Adding data

**Key concepts**

- `index.upsert()` writes records. It is the only write call for new data: there is no separate `add()`.
- Each record is a dictionary with `id` (string), `values` (list of floats) and optional `metadata`.
- If the `id` already exists in that namespace, the record is **replaced**.
- `namespace` chooses where the records go. It is created on first use.
- You must create the vectors yourself.

Docs: [Pinecone – Upsert records](https://docs.pinecone.io/guides/index-data/upsert-data)

```python
from openai import OpenAI

openai_client = OpenAI()          # reads OPENAI_API_KEY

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

def embed(texts):
    response = openai_client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [item.embedding for item in response.data]

vectors = embed([p["text"] for p in products])      # one API call for all five texts

index.upsert(
    vectors=[
        {
            "id": p["id"],
            "values": vec,
            "metadata": {                            # facts, not embedded
                "text": p["text"],                   # keep the text here to show it later
                "category": p["category"],
                "price": p["price"],
                "in_stock": p["in_stock"],
            },
        }
        for p, vec in zip(products, vectors)
    ],
    namespace="shop",
)
```

What happens:

1. You embed the texts with OpenAI.
2. Pinecone stores each `id`, `values`, and `metadata` in the `shop` namespace.

Notes:

- **Pinecone does not store a separate `document` field.** Put the original text in `metadata` (as `"text"` above), or keep it in your own database and look it up by `id`.
- Metadata values can be a string, number, boolean, or a list of strings. A record's metadata is limited in size (about 40 KB).
- Upsert in batches (for example 100 records per call). There is a limit on records and request size per call, so check the docs for large loads.
- Writes are **eventually consistent**. A query or fetch right after an upsert may not see the new records yet. In a script, wait a moment or poll `describe_index_stats()` until the count is right.

Tuple form: `index.upsert(vectors=[("p1", vec, {"category": "computers"})])` also works, but dictionaries are clearer.

### 1.7 Updating and deleting

**Key concepts**

- `upsert()` replaces the **whole** record (values and metadata). Use it to change the vector or to reload data.
- `update()` changes part of one existing record: the values, or some metadata fields.
- `delete()` removes records by id, by metadata filter, or the whole namespace.

```python
# Change one metadata field only. Other fields stay. No re-embedding.
index.update(
    id="p2",
    set_metadata={"price": 1399, "in_stock": True},
    namespace="shop",
)

# Change the text: you must embed again, then replace the vector
new_text = "Ceramic non-stick frying pan, 28 cm"
index.upsert(
    vectors=[{
        "id": "p5",
        "values": embed([new_text])[0],
        "metadata": {"text": new_text, "category": "kitchen", "price": 25, "in_stock": True},
    }],
    namespace="shop",
)

# Delete by id
index.delete(ids=["p5"], namespace="shop")

# Delete by metadata filter (support depends on the index type and version; check the docs)
# index.delete(filter={"in_stock": {"$eq": False}}, namespace="shop")

# Delete every record in a namespace (keeps the index)
# index.delete(delete_all=True, namespace="shop")
```

Notes:

- Pinecone does **not** re-embed for you. If the text changes, you create a new vector and upsert it.
- `update()` with `set_metadata` **merges** into the existing metadata. To remove a field, upsert the whole record without it.
- Deleting an id that does not exist is not an error.
- Deleting a namespace's records is permanent. The empty namespace then disappears.

**`upsert()` vs `update()`**

| | `upsert()` | `update()` |
|---|---|---|
| Id is new | Adds the record. | Does nothing. |
| Id exists | **Replaces** values and metadata. | Changes only the fields you give. |
| Needs vector | Yes. | No (only to change the values). |
| Use for | Loading data, re-running a script, changing the text. | Editing a metadata field cheaply. |

### 1.8 Querying vs fetching

**Key concepts**

- `index.query()` finds the records **nearest to a vector**. It is similarity search.
- `index.fetch()` reads records **by id**. It never compares vectors.
- Both work on one namespace at a time.

Docs: [Pinecone – Query](https://docs.pinecone.io/guides/search/semantic-search) · [Fetch](https://docs.pinecone.io/guides/manage-data/fetch-data)

#### Querying

You pass a **vector**, not text. Embed the query with the same model as the data.

```python
query_vec = embed(["a computer for work"])[0]

results = index.query(
    vector=query_vec,
    top_k=3,                     # how many matches to return
    namespace="shop",
    include_metadata=True,       # off by default
    include_values=False,        # off by default; set True to get the vectors back
)

for match in results.matches:
    print(f"{match.score:.3f} | {match.id} | {match.metadata['text']} | {match.metadata['price']} USD")
```

The result is an object. `results.matches` is a **flat list**, closest first (not a list of lists as in Chroma):

```python
{
    "matches": [
        {"id": "p1", "score": 0.69, "metadata": {...}},     # illustrative numbers
        {"id": "p2", "score": 0.62, "metadata": {...}},
        {"id": "p3", "score": 0.39, "metadata": {...}},
    ],
    "namespace": "shop",
    "usage": {"read_units": 6},
}
```

| Field | Meaning |
|---|---|
| `id` | Id of the match. |
| `score` | Similarity. For `cosine`, **higher is closer** (up to 1). This is the opposite of Chroma's `distances`, where smaller is closer. |
| `metadata` | Returned only if `include_metadata=True`. |
| `values` | Returned only if `include_values=True`. |

Query by an existing record instead of a vector:

```python
index.query(id="p1", top_k=3, namespace="shop")    # finds records similar to p1 (p1 is included)
```

Notes:

- One `query()` call takes **one** vector. For several queries, call it several times.
- For `euclidean`, the score is a distance (smaller is closer). For `cosine` and `dotproduct`, it is a similarity.

#### Fetching

```python
fetched = index.fetch(ids=["p1", "p3"], namespace="shop")

for id_, record in fetched.vectors.items():       # a dict keyed by id
    print(id_, record.metadata["text"], len(record.values))   # 1536
```

Ids that do not exist are simply missing from `fetched.vectors`.

**`query()` vs `fetch()`**

| | `query()` | `fetch()` |
|---|---|---|
| Question answered | "Which records are *closest in meaning* to this vector?" | "Give me the records with these ids." |
| Input | A vector (or an id to use as the vector) | A list of ids |
| Output | `matches`: a ranked list with `score` | `vectors`: a dict by id, no score, no ranking |
| Uses a filter | Yes | No (fetch by id only) |
| Returns vector | Only if `include_values=True` | Always |
| Returns metadata | Only if `include_metadata=True` | Always |

### 1.9 Filtering with metadata

**Key concepts**

- `filter` is an argument of `query()`. It filters on **metadata** while the search runs.
- The filter is a dictionary with `$`-operators, similar to MongoDB queries.
- Only records that match are considered, so you still get up to `top_k` results.

Docs: [Pinecone – Filter by metadata](https://docs.pinecone.io/guides/search/filter-by-metadata)

| Operator | Meaning |
|---|---|
| `$eq`, `$ne` | Equal, not equal (string, number, boolean). |
| `$gt`, `$gte`, `$lt`, `$lte` | Greater, greater or equal, less, less or equal (numbers). |
| `$in`, `$nin` | Value is in, or not in, a list. |
| `$exists` | The field exists (`true`) or does not (`false`). |
| `$and`, `$or` | Combine conditions. |

```python
# One condition ({"category": "audio"} is the same as {"category": {"$eq": "audio"}})
results = index.query(
    vector=embed(["something to listen to music"])[0],
    top_k=2,
    namespace="shop",
    filter={"category": {"$eq": "audio"}},
    include_metadata=True,
)

# Several conditions. A comma-separated dict is an implicit $and.
results = index.query(
    vector=embed(["something to listen to music"])[0],
    top_k=2,
    namespace="shop",
    filter={
        "category": {"$eq": "audio"},
        "price": {"$lt": 100},
        "in_stock": {"$eq": True},
    },
    include_metadata=True,
)

# $or
results = index.query(
    vector=embed(["something for the home"])[0],
    top_k=3,
    namespace="shop",
    filter={"$or": [{"category": {"$eq": "kitchen"}}, {"price": {"$lt": 100}}]},
    include_metadata=True,
)
```

Notes:

- Metadata filters apply to **metadata only**. There is no `where_document`. To filter on text, store a keyword or tag as a metadata field.
- Use the same value types you stored: `"899"` (string) does not match `899` (number).
- A record without the field does not match a comparison on it.
- `fetch()` does not take a filter. To list records by metadata without a vector, use `query()` with a filter, or the newer fetch-by-metadata call if your SDK version has it.

---

## 2. Pinecone compared with Chroma

Both store vectors with metadata and return the nearest ones. Chroma is a library or small server that you run yourself. Pinecone is a fully managed cloud service.

### 2.1 Terms

| Idea | Chroma | Pinecone |
|---|---|---|
| Group of items | collection | index |
| Sub-group inside it | none | namespace |
| One item | item (`id`, `document`, `embedding`, `metadata`) | record (`id`, `values`, `metadata`) |
| Vector | `embedding` | `values` |
| Original text | `documents` (separate field) | not a field. Put it in `metadata`. |
| Facts used to filter | `metadatas` | `metadata` |
| Id type | string | string |
| Similarity in result | `distances` (smaller is closer) | `score` (for cosine, larger is closer) |

### 2.2 Feature comparison

| Topic | Chroma | Pinecone |
|---|---|---|
| Type | Open source, self-hosted (also a cloud offering) | Proprietary, managed cloud service |
| Where it runs | In memory, local folder, own server | Pinecone's cloud only |
| Setup | `pip install chromadb`, no account | `pip install pinecone`, account + API key |
| Cost | Free (you pay for your own hardware) | Free tier, then usage-based pricing |
| Embeddings | Embeds text for you through an embedding function | You send vectors (or use an index with a hosted model) |
| Original text | Stored in `documents` | Store it in `metadata` yourself |
| Partitioning | Separate collections | Namespaces inside one index |
| Add data | `add()` ignores existing ids; `upsert()` | `upsert()` only (add or overwrite) |
| Partial update | `update()` (text, metadata) with re-embedding | `update()` (values, metadata fields), no re-embedding |
| Query input | Text or vectors, several queries per call | One vector (or id) per call |
| Result shape | Dict of lists of lists | Object with a flat `matches` list |
| Filter syntax | `where`, `where_document` | `filter` (metadata only) |
| Filter operators | `$eq $ne $gt $gte $lt $lte $in $nin $and $or $contains` | `$eq $ne $gt $gte $lt $lte $in $nin $exists $and $or` |
| Consistency | Immediate: a write is visible at once | Eventual: a write may take a moment to be visible |
| Distance metric | `l2`, `ip`, `cosine` | `cosine`, `euclidean`, `dotproduct` |
| Scaling | One machine or small server | Automatic (serverless) to very large data |
| Operations | You back up, upgrade, and monitor | Pinecone handles it |
| Multi-tenancy | Collection per tenant | Namespace per tenant |
| Works offline | Yes | No |
| Learning curve | Low | Low to medium (accounts, index specs, eventual consistency) |

### 2.3 Task and API side by side

| Task | Chroma | Pinecone |
|---|---|---|
| Install | `pip install chromadb` | `pip install pinecone` |
| Credentials | none (OpenAI key only for embeddings) | `PINECONE_API_KEY` |
| Connect | `client = chromadb.PersistentClient(path="./chroma_db")` | `pc = Pinecone(api_key=...)` |
| Check connection | `client.heartbeat()` | `pc.list_indexes()` |
| Create store | `client.get_or_create_collection(name, embedding_function=ef, configuration={"hnsw": {"space": "cosine"}})` | `pc.create_index(name=..., dimension=1536, metric="cosine", spec=ServerlessSpec(...))` |
| Check it exists | `client.list_collections()` | `pc.has_index(name)` |
| Get handle | `client.get_collection(name, embedding_function=ef)` | `index = pc.Index(name)` |
| Partition | one collection per group | `namespace="..."` argument on every call |
| Add data | `collection.add(ids=..., documents=..., metadatas=...)` | `index.upsert(vectors=[{"id", "values", "metadata"}], namespace=...)` |
| Add or overwrite | `collection.upsert(...)` | `index.upsert(...)` |
| Create vectors | automatic (embedding function) | `openai_client.embeddings.create(...)` yourself |
| Update metadata | `collection.update(ids=..., metadatas=...)` | `index.update(id=..., set_metadata={...})` |
| Update text | `collection.update(ids=..., documents=...)` (re-embeds) | embed again, then `index.upsert(...)` |
| Delete by id | `collection.delete(ids=[...])` | `index.delete(ids=[...])` |
| Delete by filter | `collection.delete(where={...})` | `index.delete(filter={...})` (check support for your index type) |
| Delete all items | `client.delete_collection(name)` and recreate | `index.delete(delete_all=True, namespace=...)` |
| Similarity search | `collection.query(query_texts=[...], n_results=3)` | `index.query(vector=..., top_k=3, include_metadata=True)` |
| Search + filter | `where={"price": {"$lt": 100}}` | `filter={"price": {"$lt": 100}}` |
| Filter on text | `where_document={"$contains": "..."}` | not available (use a metadata field) |
| Read by id | `collection.get(ids=[...])` | `index.fetch(ids=[...])` |
| Read by filter | `collection.get(where={...})` | `index.query(..., filter={...})` (needs a vector) |
| Count | `collection.count()` | `index.describe_index_stats()` |
| Browse | `collection.peek(n)` | `index.list()` + `index.fetch()` |
| Read results | `results["documents"][0]` (list of lists) | `results.matches` (flat list) |
| Closeness | `results["distances"][0]` (smaller = closer) | `match.score` (larger = closer for cosine) |
| Delete store | `client.delete_collection(name)` | `pc.delete_index(name)` |

Same task in both, for comparison:

```python
# Chroma: text in, similar text out
collection = client.get_or_create_collection("products", embedding_function=ef)
collection.add(ids=["p1"], documents=["wireless headphones"], metadatas=[{"category": "audio"}])
results = collection.query(query_texts=["music"], n_results=3, where={"category": "audio"})
print(results["documents"][0])
```

```python
# Pinecone: vectors in, matches out
index = pc.Index("products")
index.upsert(vectors=[{"id": "p1", "values": embed(["wireless headphones"])[0],
                       "metadata": {"text": "wireless headphones", "category": "audio"}}],
             namespace="shop")
results = index.query(vector=embed(["music"])[0], top_k=3, namespace="shop",
                      filter={"category": {"$eq": "audio"}}, include_metadata=True)
print([m.metadata["text"] for m in results.matches])
```

### 2.4 When to choose which

- **Chroma:** prototypes, notebooks, learning RAG, small apps, offline work, or when data must stay on your machine. Text goes in, similar text comes out, with no account.
- **Pinecone:** production services that need no database operations, data that grows large, many tenants (namespaces), and uptime handled for you. You accept a cloud dependency, an API key, and usage cost.

Tips:

- The core idea is the same: embed, store with filterable facts, find the nearest vectors. Moving between them mostly means rewriting the connect, embedding, and result-reading code.
- Keep your embedding code in one function (like `embed()` above). Then the store is the only part that changes.
- Neither database remembers which model made the vectors. Record the model name yourself.
- Because Pinecone is eventually consistent, tests that upsert and then immediately query can fail intermittently. Chroma does not have this problem.

---

## Summary

| Task | How |
|---|---|
| Install | `pip install pinecone` |
| API key | Console → project → API Keys; set `PINECONE_API_KEY` |
| Connect | `pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])` |
| Create index | `pc.create_index(name, dimension=1536, metric="cosine", spec=ServerlessSpec(cloud="aws", region="us-east-1"))` |
| Check / list / describe | `pc.has_index(name)`, `pc.list_indexes()`, `pc.describe_index(name)` |
| Get index handle | `index = pc.Index(name)` |
| Add or replace records | `index.upsert(vectors=[{"id", "values", "metadata"}], namespace=...)` |
| Change metadata fields | `index.update(id=..., set_metadata={...}, namespace=...)` |
| Delete records | `index.delete(ids=[...])`, `index.delete(filter={...})`, `index.delete(delete_all=True)` |
| Find similar records | `index.query(vector=..., top_k=n, include_metadata=True, namespace=...)` |
| Read query results | `results.matches` (flat list, each with `id`, `score`, `metadata`) |
| Filter metadata | `filter={"category": {"$eq": "audio"}, "price": {"$lt": 100}}`, `$and`, `$or`, `$in`, `$exists` |
| Fetch by id | `index.fetch(ids=[...], namespace=...).vectors` |
| Inspect | `index.describe_index_stats()`, `index.list(prefix=...)` |
| Delete index | `pc.delete_index(name)` |
| Hierarchy | Organization → Project → Index → Namespace → Record |
| Serverless vs pod | Serverless scales automatically and is billed by use. Pod-based uses fixed pods you size. |
| Namespace | A partition inside an index. Created on first upsert. One query searches one namespace. |
| Metadata | Facts used to filter. Not embedded. Also the place to keep the original text. |
