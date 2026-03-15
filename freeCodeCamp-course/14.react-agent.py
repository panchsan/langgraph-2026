import os
from typing import Annotated,Sequence,List
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage # The foundation of all messages in LangChain
from langchain_core.messages import ToolMessage # Passes data back to the LLM after a tool is used
# such as the context
from langchain_core.messages import SystemMessage # Used to set the behavior of the LLM
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.tools import tool

from langgraph.graph.message import TypedDict, add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

@tool
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b

@tool
def subtract(a: int, b: int) -> int:
    """Subtract two numbers."""
    return a - b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

@tool
def divide(a: int, b: int) -> int:
    """Divide two numbers."""
    if b == 0:
        raise ValueError("Cannot divide by zero.")
    return a / b

my_tools= [add, subtract, multiply, divide]

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
).bind_tools(my_tools)

def model_call(state:AgentState) -> AgentState:
    system_prompt= SystemMessage(
        content="You are my helpful AI assistant, please answer my query to the best of your ability"
    )
    response= llm.invoke([system_prompt] + state["messages"])
    return {"messages": [response]}

def should_continue(state:AgentState) -> AgentState:
    messages= state["messages"]
    last_message= messages[-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"

graph= StateGraph(AgentState)
graph.add_node("our_agent", model_call)

tool_node= ToolNode(tools=my_tools)
graph.add_node("tool_node", tool_node)

graph.add_edge(START, "our_agent")

graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "continue": "tool_node",
        "end": END
    }
)

graph.add_edge("tool_node", "our_agent")

agent= graph.compile()

def print_stream(stream):
    for s in stream:
        message= s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

inputs= {
    "messages":[("user","Add 2 and 3 and then multiply the result by 4 and finally tell me a joke on programming")]
}
print_stream(agent.stream(inputs,stream_mode="values"))                
