import os
import argparse
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from pymongo import MongoClient

# Load environment variables
load_dotenv()

# Configuration
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("DB_NAME", "rag_database")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "documents")
VECTOR_INDEX_NAME = os.getenv("VECTOR_INDEX_NAME", "vector_index")

def init_mongodb():
    """Initialize MongoDB connection and return the collection."""
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]
    return collection

def ingest_documents(data_dir: str):
    """Load documents, split them into chunks, and store them in MongoDB Vector Search."""
    print(f"Loading documents from {data_dir}...")
    loader = DirectoryLoader(data_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    
    if not documents:
        print("No documents found to ingest.")
        return

    print(f"Loaded {len(documents)} document(s). Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(documents)
    
    print(f"Created {len(docs)} document chunks. Generating embeddings and storing in MongoDB...")
    embeddings = OpenAIEmbeddings()
    collection = init_mongodb()
    
    # Store documents in MongoDB Atlas Vector Search
    MongoDBAtlasVectorSearch.from_documents(
        docs, 
        embeddings, 
        collection=collection, 
        index_name=VECTOR_INDEX_NAME
    )
    print("Ingestion complete!")

def setup_rag_chain():
    """Set up the Retrieval-Augmented Generation (RAG) chain."""
    embeddings = OpenAIEmbeddings()
    collection = init_mongodb()
    
    # Initialize the vector store
    vector_store = MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings,
        index_name=VECTOR_INDEX_NAME
    )
    
    # Create the retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    
    # Initialize the LLM
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    
    # Define the prompt template
    template = """Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer, just say that you don't know. 
    Use three sentences maximum and keep the answer concise.

    Context: {context}
    
    Question: {question}
    
    Answer:"""
    prompt = PromptTemplate.from_template(template)
    
    # Build the RAG chain
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()} 
        | prompt 
        | llm 
        | StrOutputParser()
    )
    
    return rag_chain

def query_rag(question: str):
    """Query the RAG model with a question."""
    print(f"\nQuerying: {question}")
    chain = setup_rag_chain()
    response = chain.invoke(question)
    print(f"\nResponse: {response}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MongoDB RAG Model Architecture")
    parser.add_argument("--ingest", type=str, help="Directory containing PDF documents to ingest")
    parser.add_argument("--query", type=str, help="Question to ask the RAG model")
    
    args = parser.parse_args()
    
    if args.ingest:
        ingest_documents(args.ingest)
    elif args.query:
        query_rag(args.query)
    else:
        print("Please provide an action. Use --help for usage.")
