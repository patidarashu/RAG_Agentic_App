# 🤖 RAG Agentic AI – Personal Knowledge Assistant

A locally running AI-powered knowledge assistant built using **Retrieval-Augmented Generation (RAG), Python, Streamlit, and Ollama**.

The application allows users to ask questions about a personal knowledge base and generates context-aware responses using locally hosted Large Language Models (LLMs).

## 🚀 Features

- **Retrieval-Augmented Generation (RAG):** Retrieves relevant information from the knowledge base before generating answers.
- **Semantic Search:** Uses vector embeddings to identify relevant content.
- **Local LLM Integration:** Runs models locally through Ollama.
- **Interactive Chat Interface:** User-friendly Streamlit-based chatbot.
- **Source-Based Responses:** Displays retrieved knowledge sections and relevance scores.
- **Conversation History:** Maintains chat context during a session.
- **Privacy-Focused:** Supports local processing without requiring external LLM APIs.

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM Runtime | Ollama |
| Chat Model | Qwen3 4B Instruct |
| Embedding Model | Nomic Embed Text |
| Vector Similarity | NumPy |
| Backend | Python, Requests |
| RAG Architecture | Retrieval-Augmented Generation |

## 🏗️ Project Architecture

```text
User Question
      |
      v
Streamlit Chat Interface
      |
      v
Embedding Generation
      |
      v
Semantic + Keyword Retrieval
      |
      v
Relevant Knowledge Retrieval
      |
      v
Ollama - Qwen3 LLM
      |
      v
Context-Aware Response
      |
      v
Display Answer in Streamlit
```

## 📂 Project Structure

```text
RAG_Agentic_App/
│
├── app.py
├── rag.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── docs/
    └── knowledge_base.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/patidarashu/RAG_Agentic_App.git
cd RAG_Agentic_App
```

### 2. Create a virtual environment

```bash
python -m venv rag
```

Activate it on Windows:

```bash
rag\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Download Ollama:

https://ollama.com/download

### 5. Download required models

```bash
ollama pull qwen3:4b-instruct
ollama pull nomic-embed-text
```

### 6. Run the application

Make sure Ollama is running, then execute:

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔍 How It Works

1. Knowledge-base documents are loaded from the `docs` directory.
2. Documents are divided into sections for retrieval.
3. The embedding model converts document sections into numerical vectors.
4. When a user asks a question, the application generates a query embedding.
5. Semantic similarity and keyword matching identify relevant sections.
6. Retrieved content is passed to the local LLM as context.
7. The LLM generates a response based on the retrieved information.

## 🔒 Privacy

This project is designed for local execution using Ollama. Documents and prompts are processed locally by the application and local models, subject to the configured software and services.

Do not add passwords, API keys, confidential documents, or private personal information to a public repository.

## 👨‍💻 Author

**Ashish Patidar**

Data Analytics | Python | SQL | RAG | Generative AI | Data Engineering

GitHub: https://github.com/patidarashu

---

*Built as a hands-on project to explore RAG architectures, local LLM integration, semantic retrieval, and AI-powered knowledge assistants.*