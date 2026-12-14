
## Setup Instructions

### 1. Create a Project Folder

Create a new folder for your project and navigate into it.

### 2. Install `uv`

**Ubuntu / macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 3. Initialize the Project

```bash
uv init --no-package
```
```bash
uv sync
```


### 4. Activate the Virtual Environment

**Ubuntu / macOS:**
```bash
source .venv/bin/activate
```


**window powershell:**

```bash
.\.venv\Scripts\Activate.ps1
```

### 5. Install Required Packages

```bash
uv add "fastapi[standard]" llama-index llama-index-llms-google-genai llama-index-llms-groq llama-index-llms-openai python-dotenv pymupdf pymongo ipykernel 
```

**Packages installed:**
- `fastapi[standard]` — Web framework with standard extras
- `llama-index` — Core LlamaIndex framework
- `llama-index-llms-google-genai` — Google GenAI LLM integration
- `llama-index-llms-openai` — OpenAI LLM integration
- `python-dotenv` — Load environment variables from `.env`
- `pymupdf` — PDF parsing and manipulation
- `pymonogo` - For  MongoDB 
- `ipykernel` - To run juypter notebook



# minio docker
```bash
docker run -d \
  --name minio \
  -p 9002:9000 \
  -p 9003:9001 \
  -e MINIO_ROOT_USER=minioadmin \
  -e MINIO_ROOT_PASSWORD=minioadmin \
  -v minio_data:/data \
  pgsty/minio:latest server /data --console-address ":9001"
```