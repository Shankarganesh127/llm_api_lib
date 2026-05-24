# Generic LLM API Library

This project provides a compact reusable Python library with one interface for:

- Local OpenAI-compatible models (for example DGX Spark endpoints)
- OpenAI
- Gemini
- Claude (Anthropic)

## Install

```bash
uv sync
```

## Run (CLI)

```bash
uv run python main.py "Explain tokenization in simple words"

# or via script entrypoint
uv run llm-api "Explain tokenization in simple words"
```

## Use As A Library

```python
from llm_api_lib import LLMClient

client = LLMClient()  # Loads .env automatically
answer = client.chat("Generate a concise project summary")
print(answer)
```

### Configure At Instance Creation

You can override provider settings directly while creating the client:

```python
from llm_api_lib import LLMClient

client = LLMClient(
	provider="local",
	model="openai/gpt-oss:20b",
	base_url="http://localhost:8080/api",
	# api_key can be passed directly, or read from .env when omitted
)

print(client.chat("reply with OK only"))
```

If you want a fully explicit config without reading `.env` at all:

```python
from llm_api_lib import LLMClient

client = LLMClient(
	provider="local",
	model="openai/gpt-oss:20b",
	base_url="http://localhost:8080/api",
	api_key="your-key",
	temperature=0.2,
	load_env=False,
)
```

## Provider Configuration

Set `LLM_PROVIDER` to one of:

- `local`
- `openai`
- `gemini`
- `claude`

Optional common variables:

- `LLM_MODEL`
- `EMBEDDING_MODEL`
- `LLM_TEMPERATURE` (default: `0.2`)

### Agent Embeddings Setup

Set an embedding model in your environment:

```bash
export EMBEDDING_MODEL="openai/text-embedding-3-small"
```

Use embeddings from the same client:

```python
from llm_api_lib import LLMClient

client = LLMClient(
	provider="local",
	model="openai/gpt-oss:20b",
	embedding_model="openai/text-embedding-3-small",
	base_url="http://localhost:8080/api",
)

vectors = client.embed(["first chunk", "second chunk"])
print(len(vectors), len(vectors[0]))
```

### 1) Local model endpoint (DGX Spark or any OpenAI-compatible server)

```bash
export LLM_PROVIDER=local
export LOCAL_LLM_BASE_URL="http://localhost:8000/v1"
export LOCAL_LLM_API_KEY="dummy"
export LLM_MODEL="openai/llama-3.1-8b-instruct"
uv run python main.py "Write a short status summary"
```

### 2) OpenAI

```bash
export LLM_PROVIDER=openai
export OPENAI_API_KEY="<your-key>"
export LLM_MODEL="openai/gpt-4o-mini"
uv run python main.py "Give me 3 architecture options"
```

### 3) Gemini

```bash
export LLM_PROVIDER=gemini
export GEMINI_API_KEY="<your-key>"
export LLM_MODEL="gemini/gemini-1.5-flash"
uv run python main.py "Summarize this design"
```

### 4) Claude

```bash
export LLM_PROVIDER=claude
export ANTHROPIC_API_KEY="<your-key>"
export LLM_MODEL="anthropic/claude-3-5-sonnet-20241022"
uv run python main.py "Draft a concise API doc"
```

## Notes

- For local servers, the key is often optional, but some OpenAI-compatible clients require any non-empty string.
- If your local endpoint is not OpenAI-compatible, add a provider-specific adapter in `llm_api_lib/core.py`.
