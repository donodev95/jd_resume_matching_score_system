from langgraph.graph import END, START, StateGraph
from app.ai.state import AgentState
from app.ai.nodes import parse_input_node
from logging import Logger
from langgraph.checkpoint.memory import MemorySaver


def create_agent_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("parse_input_node", parse_input_node)

    workflow.add_edge(START, "parse_input_node")
    workflow.add_edge("parse_input_node", END)

    memory = MemorySaver()
    graph = workflow.compile(checkpointer=memory)
    return graph
