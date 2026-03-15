from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END


class AgentState(TypedDict):
    name: str
    age: int
    skills: List[str]
    result: str


def first_node(state: AgentState) -> AgentState:
    state["result"] = f"{state['name']}, welcome to the system. "
    return state


def second_node(state: AgentState) -> AgentState:
    skills = ", ".join(state["skills"])
    state["result"] += f"You have skills in {skills}. "
    return state


def third_node(state: AgentState) -> AgentState:
    state["result"] += f"You are {state['age']} years old."
    return state


graph = StateGraph(AgentState)

graph.add_node("first_node", first_node)
graph.add_node("second_node", second_node)
graph.add_node("third_node", third_node)

graph.add_edge(START, "first_node")
graph.add_edge("first_node", "second_node")
graph.add_edge("second_node", "third_node")
graph.add_edge("third_node", END)

bot = graph.compile()

input_state = {
    "name": "Panchsan",
    "age": 36,
    "skills": ["Python", "Machine Learning"],
    "result": ""
}

response = bot.invoke(input_state)

print(response["result"])