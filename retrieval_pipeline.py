from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


load_dotenv()

#load embeddings model and vector store
persist_directory="db/chroma_db"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db = Chroma(
    persist_directory=persist_directory,
    embedding_function=embeddings,
    collection_metadata={"hnsw:space": "cosine"},
)

#load llm model
llm_model = ChatOpenAI(model="gpt-4o-mini")

#store conversation history
conversation_history = []

def ask_question(user_question):
    #step 1: use history to make a clear question
    if conversation_history:
        #make a standalone question with ai
        messages = [
            SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question."),
            ] + conversation_history + [
            HumanMessage(content=f"new user question: {user_question}")
            ]

        response = llm_model.invoke(messages)
        serch_question = response.content.strip()
        print(f"Search Question: {serch_question}")
    else:
        serch_question = user_question

    #step 2: serch relevant documents
    retriver = db.as_retriever(search_kwargs={"k": 5})
    relevant_docs = retriver.invoke(serch_question)

    print(f"User Query: {serch_question}")
    #display results
    print("context:")
    for i, doc in enumerate(relevant_docs, 1):
        print(f"Document {i}:\n{doc.page_content}\n")

    #step 3: combine the question and the context
    context = "\n\n".join(
        f"Document {i}:\n{doc.page_content}"
        for i, doc in enumerate(relevant_docs, 1)
    )

    combined_query = f"""Please answer the following question: {user_question}

    Context:
    {context} 
    """
    #step 4: get the answer from the llm model
    messages = [
        SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history. Answer in a concise and to-the-point manner. If the context does not contain the answer, say you do not know."),
    ]+ conversation_history + [
        HumanMessage(content=combined_query)
    ]
    #invoke the llm model
    response = llm_model.invoke(messages)
    answer = response.content
          
    #step 5: update the conversation history
    conversation_history.append(HumanMessage(content=user_question))
    conversation_history.append(AIMessage(content=answer))

    return answer

def start_chat():
    print("Welcome to the chatbot! ask any question about the context or Type 'exit' to end the chat.")
    while True:
        user_question = input("You: ")
        if user_question.lower() == "exit":
            break
        answer = ask_question(user_question)
        print(f"Answer: {answer}")

if __name__ == "__main__":
    start_chat()

     # Synthetic Questions: 

    # 1. "What was NVIDIA's first graphics accelerator called?"
    # 2. "Which company did NVIDIA acquire to enter the mobile processor market?"
    # 3. "What was Microsoft's first hardware product release?"
    # 4. "How much did Microsoft pay to acquire GitHub?"
    # 5. "In what year did Tesla begin production of the Roadster?"
    # 6. "Who succeeded Ze'ev Drori as CEO in October 2008?"
    # 7. "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"
    # 8. "What was the original name of Microsoft before it became Microsoft?"
