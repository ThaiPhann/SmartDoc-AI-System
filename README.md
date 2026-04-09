# SmartDoc AI: Intelligent Document Q&A System

## Overview
**Domain**: Document Q&A System (RAG Pipeline)
**Project Type**: WEB (Streamlit Application)
**Success Criteria**:
- Users can upload multiple PDF documents.
- PDFs are accurately parsed via PDFPlumber, split perfectly, and embedded using Multilingual MPNet.
- Vector search retrieves the top-k=3 relevant chunks using local FAISS index.
- Local inference via Qwen2.5:1.5b (Ollama) returns accurate answers based on the retrieved context.
- Full Vietnamese and English language support.

## Tech Stack
- **Frontend/UI**: Streamlit (v1.41.1) - Excellent for fast, data-driven prototyping with session-state support.
- **Orchestration**: LangChain (v0.3.16) - Industry standard for connecting LLMs to custom data sources.
- **Vector Database**: FAISS (faiss-cpu>=1.12.0) - Fast local vector indexing for low-latency searches.
- **Embedding Model**: Multilingual MPNet (`paraphrase-multilingual-mpnet-base-v2`) - Ideal for accurate multilingual embeddings.
- **LLM**: Qwen2.5:1.5b (via Ollama) - Outstanding performance-to-size ratio for local inference.
- **Document Processing**: PDFPlumber - Retains table/text structures significantly better than standard `PyPDFLoader`.

## File Structure
```text
.
├── config/
│   ├── __init__.py
│   └── settings.py           # Configuration variables (chunk size, top_k, model names, paths)
├── core/
│   ├── __init__.py
│   ├── document_processor.py # PDFPlumber loading, RecursiveCharacterTextSplitter logic
│   ├── vector_store.py       # FAISS index management, Embedding model initialization
│   ├── llm_engine.py         # Ollama Qwen2.5 connection, Prompt engineering templates
│   └── rag_pipeline.py       # Main LangChain orchestration connecting retrievers and LLM
├── ui/
│   ├── __init__.py
│   ├── components.py         # Streamlit UI elements (sidebar, progress tracking, chat history)
│   └── styles.py             # Custom Streamlit CSS overrides
├── data/
│   ├── uploads/              # Temporary PDF storage for processing
│   └── faiss_index/          # Persisted FAISS vector index data
├── documentation/            
│   ├── project_report.tex    # LaTex report              
│   └── README.md             # Documentation guide
│
├── .env                      # Environment variables & constants
├── requirements.txt          # Python dependencies
└── app.py                    # Main Streamlit application entry point
```

## Task Breakdown

### 1. Environment & Infrastructure Setup
- **Agent**: `backend-specialist`
- **Skill**: `python-patterns`
- **What**: Initialize the Python environment, define the file structure, and set up config/settings variables. Develop `requirements.txt`.
- **Verify**: `pip install -r requirements.txt` succeeds and project directory is properly scaffolded.

### 2. Document Processing Pipeline
- **Agent**: `backend-specialist`
- **Skill**: `python-patterns`
- **What**: Implement `core/document_processor.py`. Configure `PDFPlumberLoader` to read PDFs and configure `RecursiveCharacterTextSplitter` (chunk=1000, overlap=100).
- **Verify**: Providing a sample PDF yields the correct array of overlapping text/table chunks.

### 3. Vector Embeddings & Indexing Setup
- **Agent**: `backend-specialist`
- **Skill**: `python-patterns`
- **What**: Implement `core/vector_store.py`. Initialize Multilingual MPNet embeddings. Build functions to ingest chunks into a FAISS index and persist it locally.
- **Verify**: Text chunks can be successfully inserted into the FAISS index and retrieved using a mock string query (testing top-k=3).

### 4. LLM Integration & RAG Orchestration
- **Agent**: `backend-specialist`
- **Skill**: `python-patterns`
- **What**: Implement `core/llm_engine.py` to connect to local Ollama (qwen2.5:1.5b) and `core/rag_pipeline.py` to define the system prompts and chain the retriever with the LLM.
- **Verify**: Sending a combined hardcoded context and a Vietnamese/English query yields a coherent, factual response from local Ollama.

### 5. Frontend UI Development
- **Agent**: `frontend-specialist`
- **Skill**: `python-patterns`
- **What**: Develop `app.py` and `ui/components.py`. Create file uploader, progress feedback indicators (Splitting/Embedding stages), and chat layout. Wire the UI state to the `rag_pipeline`.
- **Verify**: Streamlit loads locally on port 8501 without errors and file uploads trigger processing cleanly.

### 6. E2E Integration & Testing
- **Agent**: `test-engineer`
- **Skill**: `webapp-testing`
- **What**: End-to-end execution. Upload a real PDF, process it, display progress, index it, and execute a natural language query in both test languages.
- **Verify**: App successfully returns a grounded answer derived strictly from the uploaded PDF text.

---

## ✅ Phase X: Verification (Pre-Flight)
- [ ] Run Lint / Type checking.
- [ ] Backend core component unit tests pass.
- [ ] Streamlit rendering runs without layout breakages.
- [ ] Verify local Ollama endpoint accessibility.

---
## Setup

### 1. Clone repository

```bash
git clone https://github.com/ThaiPhann/SmartDoc-AI-System.git
cd SmartDoc-AI-System
```

---

### 2. Create virtual environment

> Recommended: Python 3.10

```bash
py -3.10 -m venv .venv
```

Activate environment:

* Windows:

```bash
.venv\Scripts\activate
```

* macOS / Linux:

```bash
source .venv/bin/activate
```

---

### 3. Install dependencies

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

---

### 4. Setup environment variables

Create a `.env` file in the root directory:

```env
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL_NAME=qwen2.5:1.5b

CHUNK_SIZE=1000
CHUNK_OVERLAP=100
TOP_K_RETRIEVAL=3

MAX_UPLOAD_SIZE_MB=15
```

---

### 5. Install & run Ollama (Local LLM)

Download Ollama:
https://ollama.com/download

After installation, run:

```bash
ollama run qwen2.5:1.5b
```

> The model will be downloaded automatically on first run.

Verify:

```bash
ollama list
```

---

### 6. Run the application

```bash
streamlit run app.py
```

Open browser:

```
http://localhost:8501
```

---

### 7. Verify setup

* Upload a PDF file
* Enter a question
* System returns an answer based on document content

If all steps work → ✅ Setup completed successfully

---

## 🧪 Troubleshooting

### Issue: `ollama not recognized`

* Restart terminal
* Ensure Ollama is installed and added to PATH

---

### Issue: FAISS / zstandard installation error

* Use Python 3.10
* Run:

```bash
pip install --prefer-binary -r requirements.txt
```

---

### Issue: `No module named torchvision`

* This is a warning from transformers
* Safe to ignore (not required for this project)

---

## 📌 Notes

* Do not commit `.env` or `.venv`
* Use `.env.example` as a template for configuration
* Ensure Ollama is running before querying the system
