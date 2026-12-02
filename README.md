# Multi-Document RAG AI Chatbot

An AI-powered document question-answering application that allows users to upload multiple documents, retrieve relevant information, ask questions, compare documents, and receive answers with source references.

Built with **FastAPI, React, Google Gemini, FAISS, and SQLite**.

## 🚀 Live Demo

**Try the application:**  
https://multi-document-rag-ai-chatbot-ten.vercel.app

**Backend API:**  
https://multi-document-rag-ai-chatbot-oregon-test.onrender.com

**Tech:** React + FastAPI + Gemini + FAISS

## Features

- **Multi-format document upload:** Supports PDF, DOCX, and TXT files.
- **Multi-document RAG:** Retrieve information across multiple uploaded documents.
- **Semantic search:** Uses Gemini embeddings and FAISS vector similarity search.
- **Source references:** Displays document names and page references where available.
- **Document selection:** Search selected documents or the entire processed document library.
- **Question extraction:** Extract numbered questions and requested question ranges from documents.
- **Conversational AI:** Supports general chat and document-grounded questions.
- **Streaming responses:** Displays generated answers progressively.
- **Conversation management:** Create, rename, and delete conversations.
- **Document management:** View and delete uploaded documents.


## Application Screenshots

### Dashboard
![RAG Chatbot Dashboard](docs/screenshots/dashboard.png)

### Multi-Document Question Answering
![Multi-Document RAG Response](docs/screenshots/multi-document-chat.png)


## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, Vite, CSS |
| Backend | Python, FastAPI |
| LLM | Google Gemini |
| Embeddings | Gemini Embedding |
| Vector Database | FAISS |
| Database | SQLite |
| Document Processing | PyMuPDF, python-docx |

## Architecture
## Architecture

```mermaid
flowchart TD
    A[React Frontend] --> B[FastAPI Backend]
    B --> C[Document Processor]
    C --> D[Text Chunking]
    D --> E[Gemini Embeddings]
    E --> F[FAISS Index]
    C --> G[SQLite Metadata and Chunks]
    H[User Question] --> B
    B --> I[Document Retriever]
    I --> F
    I --> G
    I --> J[Relevant Context]
    J --> K[Gemini LLM]
    K --> L[Answer with Sources]
    L --> A
```

## Project Structure

```text
rag-ai-chatbot/
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
├── chat_storage.py
├── document_extractor.py
├── document_indexer.py
├── document_processor.py
├── document_retriever.py
├── main.py
├── rag_engine.py
├── requirements.txt
├── .env.example
└── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.10 or later
- Node.js and npm
- Google Gemini API key

### 1. Clone the repository

```bash
git clone https://github.com/RishiSaran-Vennampalli/multi-document-rag-ai-chatbot.git
cd multi-document-rag-ai-chatbot
```

### 2. Set up the Python backend

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Never commit your actual API key.

### 4. Start the backend

```bash
uvicorn main:app --reload
```

Backend:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 5. Start the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite development URL shown in your terminal, usually:

`http://localhost:5173`

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Backend welcome endpoint |
| GET | `/health` | Health check |
| POST | `/documents/upload` | Upload a document |
| GET | `/documents` | List documents |
| GET | `/documents/{document_id}` | Get document details |
| DELETE | `/documents/{document_id}` | Delete a document |
| POST | `/chat` | Chat with the assistant |
| POST | `/chat/stream` | Stream chat responses |
| GET | `/conversations` | List conversations |
| POST | `/conversations` | Create a conversation |
| PATCH | `/conversations/{conversation_id}/rename` | Rename a conversation |
| DELETE | `/conversations/{conversation_id}` | Delete a conversation |

See `/docs` for the complete API specification.

## Current Limitations

- Gemini API usage is subject to model availability and rate limits.
- OCR for scanned PDFs is not currently implemented.
- Page references are available for PDFs; DOCX and TXT files do not have reliable page references.
- Uploaded files and generated indexes are stored locally in the current implementation.

## Future Improvements

- OCR support for scanned documents.
- Automated testing and evaluation of retrieval quality.
- Improved document retrieval and reranking.
- Cloud deployment with persistent file and index storage.
- Authentication and multi-user document isolation.

## Author

**Vennampalli Rishi Saran**

B.Tech – Artificial Intelligence and Machine Learning

GitHub: https://github.com/RishiSaran-Vennampalli

LinkedIn: https://www.linkedin.com/in/vennampalli-rishi-saran-6a8640348/