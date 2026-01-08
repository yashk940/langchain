from typing import TypedDict, List
from langgraph.graph import StateGraph
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document
from dotenv import load_dotenv

load_dotenv()

# -----------------------------
# 1. Define state
# -----------------------------
class RAGState(TypedDict):
    question: str
    docs: List[str]
    answer: str

# -----------------------------
# 2. Setup vector store (mock retrieval)
# -----------------------------
docs = [
    Document(page_content="LangGraph enables stateful LLM workflows."),
    Document(page_content="LangChain is used for prompts, tools, and models.")
]

embeddings = OpenAIEmbeddings()
db = FAISS.from_documents(docs, embeddings)
retriever = db.as_retriever(search_kwargs={"k": 1})

# -----------------------------
# 3. Setup LLM
# -----------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# -----------------------------
# 4. Define nodes
# -----------------------------
def retrieve_node(state: RAGState):
    print("\n[DEBUG] Entering RETRIEVE node")
    results = retriever.invoke(state["question"])
    context = [doc.page_content for doc in results]

    print("[DEBUG] Retrieved docs:", context)

    return {"docs": context}

def llm_node(state: RAGState):
    print("\n[DEBUG] Entering LLM node")
    prompt = f"""
    Answer the question using only the context below.

    Context:
    {state['docs']}

    Question:
    {state['question']}
    """
    response = llm.invoke(prompt)

    print("[DEBUG] Generated answer")

    return {"answer": response.content}

# -----------------------------
# 5. Build graph
# -----------------------------
graph = StateGraph(RAGState)

graph.add_node("retrieve", retrieve_node)
graph.add_node("llm", llm_node)

graph.set_entry_point("retrieve")
graph.add_edge("retrieve", "llm")
graph.set_finish_point("llm")

app = graph.compile()

# -----------------------------
# 6. Execute with local debugging
# -----------------------------
if __name__ == "__main__":
    result = app.invoke(
        {"question": "What is LangGraph used for?"}
    )

    print("\n[FINAL OUTPUT]")
    print(result["answer"])