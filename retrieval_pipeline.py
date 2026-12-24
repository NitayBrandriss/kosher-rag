from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()
#load embeddings model and vector store
persist_directory="db/chroma_db"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(
    persist_directory=persist_directory,
    embedding_function=embeddings,
    collection_metadata={"hnsw:space": "cosine"},
)

#serch relevant documents
query =  "Which company did NVIDIA acquire to enter the mobile processor market?"
retriver = db.as_retriever(search_kwargs={"k": 5, "score_threshold": 0.3})
relevant_docs = retriver.invoke(query)

print(f"User Query: {query}")
#display results
print("context:")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")

# Synthetic Questions: 

# 1. "What was NVIDIA's first graphics accelerator called?"
# 2. "Which company did NVIDIA acquire to enter the mobile processor market?"
# 3. "What was Microsoft's first hardware product release?"
# 4. "How much did Microsoft pay to acquire GitHub?"
# 5. "In what year did Tesla begin production of the Roadster?"
# 6. "Who succeeded Ze'ev Drori as CEO in October 2008?"
# 7. "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"
# 8. "What was the original name of Microsoft before it became Microsoft?"

context = "\n\n".join(
    f"Document {i}:\n{doc.page_content}"
    for i, doc in enumerate(relevant_docs, 1)
)

combined_query = f"""Please answer the following question: {query}

Context:
{context} 
"""
#load llm model
llm_model = ChatOpenAI(model="gpt-4o-mini")

#define the message for the llm model
messages = [
    SystemMessage(content="You are a helpful assistant that answers questions based on the context provided. Answer in a concise and to-the-point manner. If the context does not contain the answer, say you do not know."),
    HumanMessage(content=combined_query)
]
#invoke the llm model
response = llm_model.invoke(combined_query)

#display the answer
print(f"Answer: {response.content}")                     