import os
from typing import List, TypedDict, Union
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]  

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash",temperature=0.7)

def process(state: AgentState) -> AgentState:
    """This node processes the conversation by sending the messages to the LLM and appending the response."""
    response = llm.invoke(state["messages"])

    state["messages"].append(AIMessage(content=response.content))  # Append the LLM response to the messages
    print(f"\nAI Response: {response.content}")

    # print("CURRENT STATE: ", state['messages'])

    return state

graph= StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)
agent= graph.compile()

conversation_history = []  # This will store the conversation history

user_input = input("Enter: ")
while user_input.lower() != "exit":
    conversation_history.append(HumanMessage(content=user_input))  # Append user input to conversation history
    result= agent.invoke({"messages": conversation_history})  # Pass the entire conversation history to the agent
    
    conversation_history = result["messages"]  # Update conversation history with the latest messages
    user_input = input("Enter: ")
          

with open("conversation_history.txt", "w") as file:
    file.write("Conversation History Log:\n")
    for message in conversation_history:
            if isinstance(message, HumanMessage):
                file.write(f"User: {message.content}\n")
            elif isinstance(message, AIMessage):
                file.write(f"AI: {message.content}\n")   
    file.write("\nEnd of Conversation\n")

print("Conversation history saved to conversation_history.txt")    
                   