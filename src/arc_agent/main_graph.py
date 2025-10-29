from langgraph.graph import StateGraph, END
from langchain_core.language_models import BaseChatModel

from .agent_state import AgentState
from .graph_nodes import (
    analyze_pattern,
    validate_pattern,
    key_generation,
    route_on_validation,
)


def create_arc_workflow(llm: BaseChatModel, max_attempts: int) -> StateGraph:
    """
    Creates and compiles the LangGraph workflow for ARC problem solving.
    It applies MAX_ATTEMPTS and LLM to the nodes.
    """
    partial_analyze = lambda state: analyze_pattern(state, llm)
    partial_key_gen = lambda state: key_generation(state, llm)
    partial_route = lambda state: route_on_validation(state, max_attempts)

    workflow = StateGraph(AgentState)
    workflow.add_node('analyze_pattern', partial_analyze)
    workflow.add_node('validate_pattern', validate_pattern)
    workflow.add_node('key_generation', partial_key_gen)

    workflow.set_entry_point('analyze_pattern')
    workflow.add_edge('analyze_pattern', 'validate_pattern')
    workflow.add_conditional_edges(
        'validate_pattern',
        partial_route,
        {
            'key_generation': 'key_generation',
            'analyze_pattern': 'analyze_pattern',
            END: END
        }
    )
    workflow.add_edge('key_generation', END)

    return workflow.compile()
