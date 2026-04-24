from rag import create_rag
from langchain_ollama import OllamaLLM

db = create_rag()
retriever = db.as_retriever()

llm = OllamaLLM(model="llama3.2")

query = input("Ask a question: ")

docs = retriever.invoke(query)

context = " ".join([doc.page_content for doc in docs])

response = llm.invoke(f"Answer based on this context: {context}\nQuestion: {query}")

print("\nAnswer:\n", response)