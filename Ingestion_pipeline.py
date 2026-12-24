import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path="docs"):
    loader = DirectoryLoader(path=docs_path,
     glob="*.txt",
     loader_cls=TextLoader,
     loader_kwargs={"encoding": "utf-8"},)
    
    documents = loader.load()
    if len(documents) == 0:
        raise FileNotFoundError("No documents found")

    for i, doc in enumerate(documents[:2]):  # Show first 2 documents
        print(f"\nDocument {i+1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")

    return documents

def chunk_documents(documents, chunk_size=800, chunk_overlap=0):
    text_splitter = CharacterTextSplitter(
        chunk_size= chunk_size,
        chunk_overlap= chunk_overlap
    )
    chunks = text_splitter.split_documents(documents)

    for i, chunk in enumerate(chunks[:5]):  # Show first 5 chunks
        print(f"\nChunk {i+1}:")
        print(f"  Source: {chunk.metadata['source']}")
        print(f"  Content length: {len(chunk.page_content)} characters")
        print(f"  Content preview: {chunk.page_content[:100]}...")
        print(f"  metadata: {chunk.metadata}")
        print("-" * 50)

    if len(chunks) > 5:
        print(f"Showing first 5 chunks, total chunks: {len(chunks)}")
    return chunks

def create_vector_store(chunks, persist_directory="db/chroma_db"):
    print("Creating embeddings and storing in ChromaDB...")

    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("--- Finished creating vector store ---")

    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore

def main():
    print("Starting ingestion pipeline...")

    #1.load documents
    documents = load_documents(docs_path="docs")
    #2.chunk documents
    chunks = chunk_documents(documents)
    #3.embed and store documents
    vectorstore = create_vector_store(chunks, persist_directory="db/chroma_db")

    print("\nIngestion complete! Your documents are now ready for RAG queries.")
    return vectorstore

if __name__ == "__main__":
    main()
