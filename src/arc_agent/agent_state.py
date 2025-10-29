from typing import TypedDict, Annotated, List, Dict, Any
from langchain_core.messages import BaseMessage
import operator


class AgentState(TypedDict):
    """
    Shared state schema for the ARC reasoning workflow.
    The 'messages' field uses operator.add for accumulation.
    """
    task_id: str
    messages: Annotated[List[BaseMessage], operator.add]
    ground_truth: List[List[int]]
    answer: List[List[List[int]]]
    pattern_summary: str
    pattern_decomposition: List[Dict[str, Any]]
    attempts: int
    rag_key: str
    is_correct: bool
    feedback: str
