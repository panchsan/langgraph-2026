import os
from typing import Annotated, List
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool

from langgraph.graph.message import TypedDict, add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode


load_dotenv()


# ---------------------------------
# Global Document Storage
# ---------------------------------

document_content = ""


# ---------------------------------
# State Definition
# ---------------------------------

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


# ---------------------------------
# Tools
# ---------------------------------

@tool
def update(content: str) -> str:
    """Update the content of the provided document."""

    global document_content

    document_content = content

    return f"Document updated successfully.\nCurrent content:\n{document_content}"


@tool
def save(filename: str) -> str:
    """Save the document content to a text file."""

    global document_content

    if not filename.endswith(".txt"):
        filename = f"{filename}.txt"

    try:
        with open(filename, "w") as file:
            file.write(document_content)

        print(f"\nDocument saved successfully as {filename}")

        return f"Document saved successfully as {filename}"

    except Exception as e:
        return f"Error while saving the document: {str(e)}"


tools = [update, save]


# ---------------------------------
# LLM
# ---------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
).bind_tools(tools)


# ---------------------------------
# Agent Node
# ---------------------------------

def our_agent(state: AgentState):

    global document_content

    system_prompt = SystemMessage(
        content=f"""
You are an Email Drafter assistant.

Your job is to help users create and update documents.

Rules:
- If the user wants to update or modify the content, call the 'update' tool.
- If the user wants to save and finish, call the 'save' tool.
- Always show the current document state after modification.

Current document content:
{document_content}
"""
    )

    if not state["messages"]:

        user_input = "I'm ready to help you create or update a document."
        user_message = HumanMessage(content=user_input)

    else:

        user_input = input("\nWhat would you like to do with the document?\n> ")

        print(f"\nUSER: {user_input}")

        user_message = HumanMessage(content=user_input)

    messages = [system_prompt] + list(state["messages"]) + [user_message]

    response = llm.invoke(messages)

    print(f"\nAI: {response.content}")

    if hasattr(response, "tool_calls") and response.tool_calls:
        tool_names = [tc["name"] for tc in response.tool_calls]
        print(f"\nUsing tools: {tool_names}")

    return {"messages": list(state["messages"]) + [user_message, response]}


# ---------------------------------
# Continue / Exit Logic
# ---------------------------------

def should_continue(state: AgentState):

    messages = state["messages"]

    for message in reversed(messages):

        if isinstance(message, ToolMessage):

            if "saved" in message.content.lower() and "document" in message.content.lower():

                return "end"

    return "continue"


# ---------------------------------
# Print Messages
# ---------------------------------

def print_messages(messages):

    for message in messages[-3:]:

        if isinstance(message, HumanMessage):
            print(f"\nUSER: {message.content}")

        elif isinstance(message, AIMessage):
            print(f"\nAI: {message.content}")

        elif isinstance(message, ToolMessage):
            print(f"\nTOOL RESULT: {message.content}")


# ---------------------------------
# Build Graph
# ---------------------------------

graph = StateGraph(AgentState)

graph.add_node("agent", our_agent)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "agent")
graph.add_edge("agent", "tools")

graph.add_conditional_edges(
    "tools",
    should_continue,
    {
        "continue": "agent",
        "end": END
    }
)

app = graph.compile()


# ---------------------------------
# Run Application
# ---------------------------------

def run_document_drafter():

    print("\n========= DOCUMENT DRAFTER STARTED =========")

    state = {"messages": []}

    for step in app.stream(state, stream_mode="values"):

        if "messages" in step:
            print_messages(step["messages"])

    print("\n========= DOCUMENT DRAFTER FINISHED =========")


# ---------------------------------
# Main Entry
# ---------------------------------

if __name__ == "__main__":
    run_document_drafter()