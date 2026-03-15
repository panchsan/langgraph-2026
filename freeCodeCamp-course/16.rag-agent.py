import os
from typing import Annotated, List, TypedDict
from dotenv import load_dotenv

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage
)

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

load_dotenv()

# ----------------------------
# LLM
# ----------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

# ----------------------------
# Embeddings
# ----------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# Load PDF
# ----------------------------

PDF_PATH = "MLPaper.pdf"

if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"{PDF_PATH} not found")

loader = PyPDFLoader(PDF_PATH)
pages = loader.load()

print(f"Loaded {len(pages)} pages")

# ----------------------------
# Split Documents
# ----------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

docs = splitter.split_documents(pages)

# ----------------------------
# Vector Database (Persistent)
# ----------------------------

persist_directory = "ragdb"
collection_name = "pdf-rag"

vector_store = Chroma(
    persist_directory=persist_directory,
    embedding_function=embeddings,
    collection_name=collection_name
)

# Only add documents if DB empty
if vector_store._collection.count() == 0:
    print("Creating vector database...")
    vector_store.add_documents(docs)
    print("Vector DB created")
else:
    print("Loaded existing vector database")

retriever = vector_store.as_retriever(search_kwargs={"k": 4})

# ----------------------------
# Retrieval Tool
# ----------------------------

@tool
def retrieve(query: str) -> str:
    """Search the PDF document for relevant information"""

    docs = retriever.invoke(query)

    if not docs:
        return "No results found."

    results = []

    for i, doc in enumerate(docs):
        results.append(f"Result {i+1}:\n{doc.page_content}")

    return "\n\n".join(results)

tools = [retrieve]
llm = llm.bind_tools(tools)

tools_dict = {tool.name: tool for tool in tools}

# ----------------------------
# Agent State
# ----------------------------

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

# ----------------------------
# System Prompt
# ----------------------------

system_prompt = """
You are an AI assistant helping users understand a PDF.

You have access to a retrieval tool called 'retrieve'.

Use it whenever you need information from the document.

Always cite the result numbers from the retrieved context.
"""

# ----------------------------
# LLM Node
# ----------------------------

def call_llm(state: AgentState):

    messages = [SystemMessage(content=system_prompt)] + state["messages"]

    response = llm.invoke(messages)

    return {"messages": [response]}

# ----------------------------
# Tool Node
# ----------------------------

def run_tools(state: AgentState):

    tool_calls = state["messages"][-1].tool_calls

    tool_messages = []

    for call in tool_calls:

        tool_name = call["name"]
        tool_args = call["args"]

        print(f"\nExecuting tool: {tool_name}")

        if tool_name not in tools_dict:
            result = "Tool not found."
        else:
            result = tools_dict[tool_name].invoke(tool_args.get("query", ""))

        tool_messages.append(
            ToolMessage(
                tool_call_id=call["id"],
                name=tool_name,
                content=str(result)
            )
        )

    return {"messages": tool_messages}

# ----------------------------
# Conditional Logic
# ----------------------------

def should_continue(state: AgentState):

    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0:
        return "tools"

    return "end"

# ----------------------------
# Build Graph
# ----------------------------

graph = StateGraph(AgentState)

graph.add_node("llm", call_llm)
graph.add_node("tools", run_tools)

graph.set_entry_point("llm")

graph.add_conditional_edges(
    "llm",
    should_continue,
    {
        "tools": "tools",
        "end": END
    }
)

graph.add_edge("tools", "llm")

agent = graph.compile()

# ----------------------------
# CLI Interface
# ----------------------------

def chat():

    print("\n===== RAG AGENT READY =====\n")

    while True:

        question = input("Ask a question (or type exit):\n> ")

        if question.lower() in ["exit", "quit"]:
            break

        result = agent.invoke({
            "messages": [HumanMessage(content=question)]
        })

        print("\nANSWER:\n")
        response = result["messages"][-1].content

        if isinstance(response, list):
            print(response[0]["text"])
        else:
            print(response)
        print("\n----------------------------------\n")

# ----------------------------
# Run
# ----------------------------

if __name__ == "__main__":
    chat()