### Web-Based RAG with Intelligent Internet Fallback

🚀 Overview
This project is a Retrieval-Augmented Generation (RAG) system that answers user queries using uploaded documents.

** If the answer is not found in the local knowledge base, it automatically falls back to web search to provide relevant results.
🧠 Key Features
📄 Multi-format document support (PDF, DOCX, PPTX, TXT)
🔍 Semantic search using FAISS and embeddings
🌐 Automatic web fallback using DuckDuckGo
🧠 LLM-based answer generation with source attribution
💬 Interactive UI using Chainlit

⚙️ How It Works
User Query
   ↓
Local Search (FAISS)
   ↓
If similarity < threshold → Web Search
   ↓
Combine Context (Local + Web)
   ↓
LLM Generates Answer

## Tech Stack
Python
LangChain
Azure OpenAI
FAISS
Chainlit
DuckDuckGo Search

## Setup Instructions
git clone <repo>
cd web-based-rag
pip install -r requirements.txt
Create .env file:
AZURE_OPENAI_ENDPOINT=your_endpoint
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_DEPLOYMENT_NAME=your_model
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=your_embedding_model
Run the app:
chainlit run app.py


## Usage
Upload a document
Ask questions
If answer not found → system searches the web

## Limitations
Basic prompt design (can be improved)
No reranking of retrieved chunks
No persistent vector storage
 