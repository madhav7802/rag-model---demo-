# Enterprise RAG Architecture using MongoDB Atlas Vector Search

![RAG Architecture](https://images.unsplash.com/photo-1620712943543-bcc4688e7485?q=80&w=1200&auto=format&fit=crop)

This repository contains a production-ready **Retrieval-Augmented Generation (RAG)** model architecture built in Python. It leverages **LangChain** for orchestration, **OpenAI** for embeddings and LLM generation, and **MongoDB Atlas Vector Search** for high-performance semantic retrieval.

This project was built to demonstrate the concepts mastered during my **Building RAG Apps Using MongoDB** certification.

## Features
- 📄 **Document Ingestion Pipeline**: Automatically loads, chunks, and processes PDF documents using `RecursiveCharacterTextSplitter`.
- 🧠 **Semantic Embeddings**: Uses OpenAI's `text-embedding-3-small` (or compatible) for state-of-the-art vector representations.
- 🗄️ **MongoDB Atlas Vector Search**: High-performance nearest-neighbor search for retrieving contextual chunks.
- 💬 **Generative Q&A Chain**: Uses `GPT-4o-mini` to synthesize concise, accurate answers based *only* on the retrieved context.

## Prerequisites
- Python 3.9+
- MongoDB Atlas cluster with Vector Search enabled
- OpenAI API Key

## Setup & Installation

1. Clone this repository:
```bash
git clone https://github.com/madhav7802/rag-model-demo.git
cd rag-model-demo
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure your environment variables in a `.env` file:
```env
OPENAI_API_KEY=sk-your-openai-key
MONGO_URI=mongodb+srv://<username>:<password>@cluster.mongodb.net/
DB_NAME=rag_database
COLLECTION_NAME=documents
VECTOR_INDEX_NAME=vector_index
```

4. **Ensure your MongoDB Atlas Vector Index is created** on the `documents` collection with the specified `VECTOR_INDEX_NAME`.

## Usage

### Ingesting Documents
To ingest a directory of PDF files and populate your MongoDB Vector database:
```bash
python main.py --ingest ./data/
```

### Querying the RAG Model
To ask a question against your ingested knowledge base:
```bash
python main.py --query "What are the key benefits of Vector Search in MongoDB?"
```

## Architecture
1. **Load**: `PyPDFLoader` and `DirectoryLoader` ingest source data.
2. **Split**: `RecursiveCharacterTextSplitter` chunks data to fit LLM context windows.
3. **Embed & Store**: `OpenAIEmbeddings` vectorize text; `MongoDBAtlasVectorSearch` persists them.
4. **Retrieve**: User queries are vectorized and a similarity search returns the top `K` most relevant chunks.
5. **Generate**: An LLM (`ChatOpenAI`) takes the prompt template + context + question to generate a grounded response.

## Author
**Ojasvi Bhardwaj** - Software Engineer
[GitHub](https://github.com/madhav7802) | [LinkedIn](https://linkedin.com/in/ojasvi-bhardwaj-b3ba93396)
