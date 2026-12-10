# Working with LangChain

## Introduction

**LangChain** is a framework for building applications on top of large language models (LLMs). It gives one common interface to many model providers (OpenAI, Hugging Face, and others), plus building blocks for prompts, chains, and tools. You write the application once and swap the model underneath.

LangChain builds on the idea of **prompting**: the text you send to a model to steer its reply. Two ideas from earlier notes carry over directly.

**Prompting can have roles**

- In the OpenAI API, a prompt is a list of messages, and each message has a **role**: `system` (rules and persona), `user` (the question), and `assistant` (a previous reply). See [develop-ai-systems-with-openai.md](develop-ai-systems-with-openai.md).
- LangChain keeps the same idea for chat models, with the roles named `system`, `human`, and `ai`.

**Prompting can have a template**

- A prompt is often the same text with only a few values changing, such as the user's question.
- A **prompt template** is a reusable recipe for that text. It holds fixed parts (instructions, context) and **placeholders** that you fill in at run time.
- A template can be built from **examples**: question and answer pairs shown to the model so it copies the pattern. This is **few-shot prompting**.

It covers:

- What LangChain is and where it fits.
- Installing and connecting to OpenAI and Hugging Face models.
- Sending prompts with roles, examples, and templates.
- Chaining a template to a model with the `|` operator.
- Chaining prompts, so the output of one prompt feeds the next.

Model names change over time, so check the provider's model list.

References:

- LangChain docs: <https://python.langchain.com/docs/introduction/>
- Integrations: <https://python.langchain.com/docs/integrations/providers/>

---

## Working with LangChain and OpenAI

**Key concepts**

- **Integration package**: LangChain splits providers into separate packages, such as `langchain-openai` and `langchain-huggingface`. Install only what you use.
- **LLM / chat model object**: the LangChain wrapper around a model, such as `ChatOpenAI` or `HuggingFacePipeline`. Every wrapper has the same `invoke()` method.
- **`invoke()`**: sends an input and returns the model's output.
- **Prompt template**: a reusable prompt with `{placeholders}`. `PromptTemplate` is for plain text. `ChatPromptTemplate` is for role-based messages. `FewShotPromptTemplate` builds the prompt from a list of examples.
- **Chain**: several components connected so the output of one feeds the next, for example `template | llm`.
- **LCEL** (LangChain Expression Language): the syntax for building chains. The `|` (pipe) operator connects components.

Docs: [LangChain – Chat models](https://python.langchain.com/docs/concepts/chat_models/) · [Prompt templates](https://python.langchain.com/docs/concepts/prompt_templates/)

The steps in this section:

1. Install the packages.
2. Connect to a model (OpenAI or Hugging Face).
3. Send prompts: roles, examples, template, then invoke.

### 1.1 Installing the packages

```bash
pip install langchain langchain-openai langchain-huggingface
```

| Package | Used for |
|---|---|
| `langchain` | Core framework (`langchain-core` is installed with it and holds the prompt classes) |
| `langchain-openai` | `ChatOpenAI`, the OpenAI integration |
| `langchain-huggingface` | `HuggingFacePipeline`, the Hugging Face integration |

The Hugging Face route also needs `transformers` and a backend such as `torch`:

```bash
pip install transformers torch
```

Set your API key as an environment variable. Never hard-code it or commit it to git.

```bash
# macOS / Linux
export OPENAI_API_KEY="sk-..."

# Windows PowerShell
$env:OPENAI_API_KEY = "sk-..."
```

### 1.2 Connecting to LangChain

LangChain connects to a model by creating a wrapper object. Both examples below end with the same call, `llm.invoke(...)`, which is the point of the framework.

#### Example 1: connect to OpenAI

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4o-mini",
    # api_key="...",           # optional: read from OPENAI_API_KEY if omitted
)

response = llm.invoke("What is LangChain?")
print(response.content)
# LangChain is a framework designed for developing applications...
```

- `ChatOpenAI` reads `OPENAI_API_KEY` from the environment. Pass `api_key=` only if you must.
- Other parameters: `max_completion_tokens` (reply length) and `temperature` (randomness).
- `invoke()` returns a message object. The text is in `response.content`.

#### Example 2: connect to Hugging Face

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

- `from_model_id()` downloads the model and runs it **on your machine**.
- `model_id` is the repository name on the Hugging Face Hub. Llama models are gated: accept the license on the model page and log in with a Hugging Face token first.
- `task="text-generation"` selects the pipeline type.
- `pipeline_kwargs` passes options to the Hugging Face pipeline, such as `max_new_tokens`.
- `HuggingFacePipeline` is a plain LLM, so `invoke()` returns a **string**, not a message object.

See [working-with-hugging-face.md](working-with-hugging-face.md) for the Hugging Face side.

| | `ChatOpenAI` | `HuggingFacePipeline` |
|---|---|---|
| Where the model runs | OpenAI servers | Your machine |
| Needs | `OPENAI_API_KEY` | Model download, Hub token for gated models |
| `invoke()` returns | Message (`.content`) | String |
| Length option | `max_completion_tokens` | `max_new_tokens` |

### 1.3 Sending prompts

This step combines the three ideas from the introduction: **roles**, **examples**, and a **template**. It then sends the prompt to a model by chaining.

The pieces:

| Piece | LangChain class | Purpose |
|---|---|---|
| Roles | `ChatPromptTemplate.from_messages([...])` | Messages tagged `system`, `human`, `ai` |
| Example formatter | `ChatPromptTemplate` or `PromptTemplate` | Shows how one example is written |
| Examples | list of dictionaries | The question and answer pairs |
| Few-shot template | `FewShotChatMessagePromptTemplate` (chat) or `FewShotPromptTemplate` (text) | Inserts all examples into the prompt |
| Chain | `template \| llm` | Fills the template, then calls the model |

```python
# ---------------------------------------------------------------
# Step 1: Define the roles
# ---------------------------------------------------------------
from langchain_core.prompts import ChatPromptTemplate

system_role = ("system", "You are a calculator that responds with math only.")
human_role = ("human", "Answer this math question: {math}")   # {math} is a placeholder

# ---------------------------------------------------------------
# Step 2: Define the examples
# ---------------------------------------------------------------
# Each example is a dictionary. The keys match the placeholders below.
examples = [
    {"math": "What is two plus two?",     "answer": "2+2=4"},
    {"math": "What is three times four?", "answer": "3x4=12"},
]

# ---------------------------------------------------------------
# Step 3: Build the template from the roles and examples
# ---------------------------------------------------------------
from langchain_core.prompts import FewShotChatMessagePromptTemplate

# 3a. How one example is written: a human message, then an ai reply
example_prompt = ChatPromptTemplate.from_messages(
    [
        human_role,
        ("ai", "{answer}"),
    ]
)

# 3b. Repeat that format for every example
few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
)

# 3c. Final template: system role, then the examples, then the real question
template = ChatPromptTemplate.from_messages(
    [
        system_role,
        few_shot_prompt,
        human_role,
    ]
)

# ---------------------------------------------------------------
# Step 4: Connect the template to a model with a chain
# ---------------------------------------------------------------
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")
llm_chain = template | llm          # LCEL: the | operator pipes the prompt into the model

# ---------------------------------------------------------------
# Step 5: Send the prompt
# ---------------------------------------------------------------
response = llm_chain.invoke({"math": "What is five times five?"})
print(response.content)
# 5x5=25
```

How it works:

- **Step 1**: a role is a `(role, text)` tuple. The `human` message carries the `{math}` placeholder.
- **Step 2**: the examples are plain dictionaries. A DataFrame converts with `df.to_dict(orient="records")`.
- **Step 3**: the example formatter reuses `human_role`, so examples and the real question share the same wording. The final template places the examples between the system message and the real question.
- **Steps 4-5**: `template | llm` is a chain. `invoke()` fills the template, sends the messages to the model, and returns the reply in `response.content`.

To see the prompt before it is sent, call `invoke()` on the template alone:

```python
print(template.invoke({"math": "What is five times five?"}).to_messages())
# [SystemMessage(...), HumanMessage(...), AIMessage(content='2+2=4'), ..., HumanMessage(content='Answer this math question: What is five times five?')]
```

#### Text prompts: `PromptTemplate` and `FewShotPromptTemplate`

For plain text models (such as `HuggingFacePipeline`), use text templates. There are no roles, only one string.

```python
# ---------------------------------------------------------------
# Step 1: Define a simple template with one placeholder
# ---------------------------------------------------------------
from langchain_core.prompts import PromptTemplate

prompt_template = PromptTemplate.from_template(
    "Explain this concept simply and concisely: {concept}"
)
print(prompt_template.invoke({"concept": "Prompting LLMs"}))
# text='Explain this concept simply and concisely: Prompting LLMs'

# ---------------------------------------------------------------
# Step 2: Define the examples and how one example is formatted
# ---------------------------------------------------------------
from langchain_core.prompts import FewShotPromptTemplate

examples = [
    {"question": "Does Henry Campbell have any pets?",
     "answer": "Henry Campbell has a dog called Pluto."},
    {"question": "What is the capital of Italy?",
     "answer": "Rome"},
]
example_prompt = PromptTemplate.from_template("Question: {question}\n{answer}")

# ---------------------------------------------------------------
# Step 3: Build the few-shot template
# ---------------------------------------------------------------
few_shot_template = FewShotPromptTemplate(
    examples=examples,                 # the list of dictionaries
    example_prompt=example_prompt,     # how each example is formatted
    suffix="Question: {input}",        # text added after the examples
    input_variables=["input"],         # placeholders in the suffix
)

# ---------------------------------------------------------------
# Step 4: Chain it to a model and send the prompt
# ---------------------------------------------------------------
llm_chain = few_shot_template | llm
response = llm_chain.invoke({"input": "What is the name of Henry Campbell's dog?"})
print(response.content)
# The name of Henry Campbell's dog is Pluto.
```

- The output is one string: every formatted example, then the `suffix`.
- Use `FewShotPromptTemplate` for a larger example set loaded from data. Write a few examples by hand with `PromptTemplate` or `ChatPromptTemplate`.
- With a `HuggingFacePipeline` model, the chain returns a string, so use `print(response)`.

Tips:

- Placeholder names are case-sensitive and must match the keys passed to `invoke()`.
- A missing key raises an error, so a typo is caught before any API call is made.
- Examples cost tokens on every call. Keep only the few that teach the pattern.

---

## Chaining prompts

Chaining is a special use of the steps in section 1: the output of the first call to the model becomes the input variable of a second prompt template.

The steps in this section:

1. Build two templates, where the second uses the output of the first.
2. Pipe each template through the model and the parser.
3. Join both chains into one with a dict that names the first output.

### 2.1 Building the prompt templates

The first template's placeholder is filled by you. The second template's placeholder is filled with the **output** of the first call.

```
first_input  = "Question: {input1}"     # input1 comes from you
second_input = "Question: {input2}"     # input2 is the output of the first prompt
```

In code, using the travel example (`input1` is `destination`, `input2` is `activities`):

```python
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------
# Step 1: Define the first template. Its placeholder is filled by you
# ---------------------------------------------------------------
destination_prompt = PromptTemplate(
    input_variables=["destination"],
    template="I am planning a trip to {destination}. Can you suggest some activities to do there?",
)

# ---------------------------------------------------------------
# Step 2: Define the second template. Its placeholder is filled by the first answer
# ---------------------------------------------------------------
activities_prompt = PromptTemplate(
    input_variables=["activities"],
    template="I only have one day, so can you create an itinerary from your top three activities: {activities}.",
)

llm = ChatOpenAI(model="gpt-4o-mini", api_key=openai_api_key)

# ---------------------------------------------------------------
# Step 3: Call invoke() twice, passing the first output into the second
# ---------------------------------------------------------------
first_output = llm.invoke(destination_prompt.invoke({"destination": "Rome"})).content
# '1. Colosseum, 2. Roman Forum, 3. Vatican Museums, ...'

final = llm.invoke(activities_prompt.invoke({"activities": first_output})).content
print(final)
```

The first `invoke()` takes `{"destination": "Rome"}`. The second takes `{"activities": first_output}`, the text the model just wrote. This works, but the output is copied between calls by hand.

### 2.2 Piping a prompt through the model and the parser

The pipe `|` sends the output of each component into the next one, so a chain is written as `prompt | llm | StrOutputParser()`.

```python
from langchain_core.output_parsers import StrOutputParser

chain_1 = destination_prompt | llm | StrOutputParser()
print(chain_1.invoke({"destination": "Rome"}))
# 1. Colosseum, 2. Roman Forum, 3. Vatican Museums, ...
```

Why each piece is in the chain:

| Component | Receives | Returns | Why it is there |
|---|---|---|---|
| `destination_prompt` | dict, such as `{"destination": "Rome"}` | formatted prompt | A template only builds text. It does not call a model. |
| `llm` | formatted prompt | `AIMessage` | The model generates the answer from the prompt. |
| `StrOutputParser()` | `AIMessage` | `str` | A message object is not plain text. The parser extracts the text, so it can fill a `{placeholder}` in the next template. |

- A template alone never reaches the model. The pipe to `llm` sends the prompt and gets a reply.
- `StrOutputParser()` replaces the manual `.content` from section 2.1. Without it, the next template would receive a message object instead of text.

### 2.3 Joining the chains

Instead of calling `invoke()` twice and copying the output by hand (section 2.1), join both chains into one and call `invoke()` once.

`chain_1` returns a string, but `activities_prompt` expects a dict with the key `activities`. A dict placed before the pipe gives the string that name:

![Chaining two prompts: the first chain's output is wrapped in a dict whose key matches the variable in the second prompt](../images/langchain-prompt-chaining.svg)

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------
# Step 1: Define one prompt per task
# ---------------------------------------------------------------
destination_prompt = PromptTemplate(
    input_variables=["destination"],
    template="I am planning a trip to {destination}. Can you suggest some activities to do there?",
)
activities_prompt = PromptTemplate(
    input_variables=["activities"],
    template="I only have one day, so can you create an itinerary from your top three activities: {activities}.",
)

# ---------------------------------------------------------------
# Step 2: Define the model
# ---------------------------------------------------------------
llm = ChatOpenAI(model="gpt-4o-mini", api_key=openai_api_key)

# ---------------------------------------------------------------
# Step 3: Chain the prompts
# ---------------------------------------------------------------
seq_chain = ({"activities": destination_prompt | llm | StrOutputParser()}
             | activities_prompt
             | llm
             | StrOutputParser())

# ---------------------------------------------------------------
# Step 4: Run the chain with the input of the FIRST prompt
# ---------------------------------------------------------------
print(seq_chain.invoke({"destination": "Rome"}))
```

How the input and output move through the chain:

1. `invoke()` receives `{"destination": "Rome"}`. This is the input of the **first** prompt only.
2. `destination_prompt | llm | StrOutputParser()` fills `{destination}`, calls the model, and parses the reply into a plain string, the list of activities.
3. That string has no name yet. The dict `{"activities": ...}` gives it one, so the output becomes `{"activities": "1. Colosseum, ..."}`.
4. The dict is piped into `activities_prompt`, which fills `{activities}` from the matching key.
5. `| llm | StrOutputParser()` runs the second prompt and returns the final itinerary as a string.

Key points:

- A dict inside a chain runs each value on the input and returns a dict with the same keys. LangChain converts it automatically, using `RunnableParallel`.
- The dict **key** must equal the next prompt's placeholder: `"activities"` matches `{activities}`. A mismatch raises a missing-variable error.
- Only the first prompt's variables are passed to `invoke()`. Later prompts get theirs from the previous step.
- The model is called once per prompt, so two prompts make two API calls.

---

## Summary

| Task | How |
|---|---|
| Install | `pip install langchain langchain-openai langchain-huggingface` |
| Connect to OpenAI | `ChatOpenAI(model="gpt-4o-mini")` (reads `OPENAI_API_KEY`) |
| Connect to Hugging Face | `HuggingFacePipeline.from_model_id(model_id=..., task="text-generation", pipeline_kwargs={...})` |
| Send a prompt | `llm.invoke("...")`, then `.content` for chat models |
| Plain text template | `PromptTemplate.from_template("... {x}")` |
| Roles | `ChatPromptTemplate.from_messages([("system", ...), ("human", ...), ("ai", ...)])` |
| Examples (chat) | `FewShotChatMessagePromptTemplate(examples=..., example_prompt=...)` |
| Examples (text) | `FewShotPromptTemplate(examples=..., example_prompt=..., suffix=..., input_variables=[...])` |
| Chain | `template \| llm` (LCEL) |
| Run a chain | `chain.invoke({"placeholder": value})` |
| Chain prompts | `{"next_var": prompt_1 \| llm \| StrOutputParser()} \| prompt_2 \| llm \| StrOutputParser()` |
