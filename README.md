# Semantic Search, Agentic RAG and MCP

A Python learning and experimentation project exploring semantic search, Retrieval-Augmented Generation (RAG), and AI agents using Google's Gemini models, FAISS, and the Model Context Protocol (MCP).

The project demonstrates how an LLM can retrieve information from a knowledge base, decide which tools to use, interact with external tools through MCP, and generate responses using the retrieved information.

## Features

- Semantic search using text embeddings and FAISS
- Document chunking and metadata management
- Retrieval-Augmented Generation (RAG)
- Retrieval evaluation using Recall@K
- Maximum Marginal Relevance (MMR)
- Gemini-powered agentic decision-making
- Tool calling and action validation
- MCP server and client integration
- Asynchronous MCP tool execution
- Error handling and duplicate tool-call prevention
- Unit testing using Python `unittest`

## Architecture

The project combines a Gemini-powered agent, a local RAG knowledge base, and external tools exposed through an MCP server.

### Agent workflow

1. The user submits a question.
2. Gemini decides which action is appropriate.
3. For knowledge-based questions, the agent uses the local RAG pipeline.
4. For product price or delivery questions, the agent calls the corresponding MCP tool.
5. The tool result is returned to the agent.
6. The agent uses the available information to generate a final response.

### Architecture overview

```text
                  User Question
                       |
                       v
                Gemini AI Agent
                       |
                 Action Selection
                       |
             +---------+---------+
             |                   |
             v                   v
       Local RAG              MCP Tools
             |                   |
       FAISS Retrieval       MCP Client
             |                   |
       Retrieved Chunks     MCP Server
             |                   |
       Gemini Answer        +----+----+
             |              |         |
             |           Product   Delivery
             |            Price      Time
             |              |         |
             +--------------+---------+
                            |
                            v
                      Final Response
```

## Project Structure

| File / Directory | Purpose |
|---|---|
| `basic_agent.py` | Gemini-powered agent with RAG and MCP tool integration |
| `rag.py` | Retrieval-Augmented Generation implementation |
| `semantic_search.py` | Semantic search implementation |
| `chunking.py` | Document chunking |
| `evaluation.py` | Retrieval evaluation experiments |
| `mmr_test.py` | Maximum Marginal Relevance experiment |
| `threshold_test.py` | Retrieval threshold experiments |
| `function_calling.py` | Gemini function-calling experiment |
| `mcp_server.py` | MCP server exposing product price and delivery tools |
| `mcp_client.py` | Standalone MCP client for testing server tools |
| `mcp_tools.py` | MCP connection management and tool execution helpers |
| `test_agent.py` | Unit tests for agent behavior |
| `test_mcp_tools.py` | Manual MCP integration test |
| `data/documents.txt` | Source documents for search experiments |
| `documents.index` | FAISS vector index |
| `metadata.json` | Document chunk metadata |
| `requirements.txt` | Main application dependencies |
| `requirements-mcp.txt` | Dedicated MCP server environment dependency |

## Technologies

- Python
- Google GenAI Python SDK
- Gemini models
- Gemini Embedding 001
- FAISS
- NumPy
- Model Context Protocol (MCP)
- asyncio
- unittest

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

Selecting relevant results while reducing redundancy among retrieved documents.

### Agentic AI and Tool Calling

Exploring how an LLM can select tools, execute actions, use tool results, handle errors, and generate a final response.

### Model Context Protocol (MCP)

Using MCP to expose external tools through a standardized client-server interaction.

The project includes two MCP tools:

- `get_product_price`: Returns a mock product price of ₹999.
- `get_delivery_time`: Returns a mock estimated delivery time of 3 days.

The agent invokes these tools through an MCP client session.

## Setup

### Prerequisites

- Python 3.13
- Git
- A Gemini API key

### 1. Clone the repository

```powershell
git clone https://github.com/Mansi06Salar/semantic-search.git
cd semantic-search
```

### 2. Create the main virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install main application dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Create the dedicated MCP environment

The MCP server is launched using a separate Python environment.

```powershell
python -m venv .venv-mcp
.\.venv-mcp\Scripts\Activate.ps1
```

Install its dependencies:

```powershell
python -m pip install -r requirements-mcp.txt
```

Return to the main environment when needed:

```powershell
deactivate
.\.venv\Scripts\Activate.ps1
```

### 5. Configure the Gemini API key

In PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
```

Replace the placeholder with your actual Gemini API key.

Never commit your API key or `.env` secrets to GitHub.

## Running the Project

Run commands from the project root directory with the main `.venv` activated.

### Semantic search

```powershell
python semantic_search.py
```

### RAG

```powershell
python rag.py
```

### Agentic RAG with MCP

```powershell
python basic_agent.py
```

The agent automatically launches mcp_server.py as a subprocess using the Python interpreter inside .venv-mcp. The MCP client communicates with the server through standard input/output (stdio), initializes a client session, and invokes the registered tools asynchronously.

### Standalone MCP client

```powershell
python mcp_client.py
```

This independently connects to the MCP server, lists available tools, and tests their execution.

### MCP integration test

```powershell
python test_mcp_tools.py
```

This manually verifies that the MCP client can call both product price and delivery time tools.

## Running Tests

### Agent unit tests

```powershell
python -m unittest test_agent.py -v
```

The agent test suite currently contains 16 tests covering:

- Action parsing
- Gemini action selection
- MCP action execution
- Duplicate tool-call prevention
- API retry behavior
- Quota-error handling
- Clarification limits
- Asynchronous entry-point behavior

### Discoverable test suite

```powershell
python -m unittest discover -v
```

## Current Project Status

The project is an ongoing learning and experimentation project focused on understanding practical AI application engineering.

It combines semantic search, RAG, agentic workflows, and MCP-based tool integration.

The MCP price and delivery tools currently return mock data. The project is not presented as a production-ready ecommerce platform.