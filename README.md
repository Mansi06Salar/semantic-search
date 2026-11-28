# Semantic Search and AI Agents

A Python learning project exploring semantic search, retrieval-augmented generation (RAG), and basic AI agent workflows using Google's Gemini models and FAISS.

The project includes experiments with document chunking, embeddings, vector search, retrieval evaluation, Maximum Marginal Relevance (MMR), and tool-calling agents.

## Project Components

| File | Purpose |
|---|---|
| `semantic_search.py` | Semantic search implementation |
| `chunking.py` | Document chunking |
| `rag.py` | Retrieval-augmented generation (RAG) |
| `evaluation.py` | Retrieval evaluation experiments |
| `mmr_test.py` | Maximum Marginal Relevance (MMR) experiment |
| `function_calling.py` | Gemini function-calling experiment |
| `basic_agent.py` | Basic tool-calling AI agent |
| `test_agent.py` | Unit tests for the basic agent |
| `threshold_test.py` | Threshold-related experiment |
| `data/documents.txt` | Source documents for search experiments |
| `documents.index` | Vector index file |
| `metadata.json` | Associated metadata |

## Technologies

- Python
- Google GenAI Python SDK
- Gemini models
- Gemini Embedding 001
- FAISS
- NumPy
- PyPDF
- `unittest`

## Concepts Explored

### Semantic Search

Converting text into embeddings and retrieving documents based on semantic similarity rather than relying only on exact keyword matches.

### Document Chunking

Splitting documents into smaller text chunks to support embedding and retrieval.

### Retrieval-Augmented Generation (RAG)

Retrieving relevant document chunks and using them as context for an LLM to generate an answer.

### Retrieval Evaluation

Experimenting with retrieval quality using evaluation queries and metrics such as Recall@K.

### Maximum Marginal Relevance (MMR)

Experimenting with selecting relevant results while reducing redundancy among retrieved documents.

### AI Agents and Function Calling

Exploring how an LLM can select tools, execute actions, use tool results, handle errors, and generate a final response.

## Setup

### 1. Create and activate a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure your Gemini API key

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
```

Replace the placeholder with your actual API key.

Never commit your API key to GitHub.

## Running the Experiments

Run the relevant Python file from the project directory.

For example:

```powershell
python semantic_search.py
```

```powershell
python rag.py
```

```powershell
python basic_agent.py
```

Some experiments may require a configured Gemini API key and the associated data or index files.

## Running the Agent Tests

Run the basic agent's unit tests:

```powershell
python -m unittest test_agent.py -v
```

The current agent test suite contains 11 tests covering action parsing, action selection, API retry behavior, tool execution, duplicate tool prevention, and clarification limits.

## Project Status

This repository is a learning and experimentation project focused on building a practical understanding of semantic search and AI application engineering.

The components are experimental and are not presented as a production-ready AI platform.