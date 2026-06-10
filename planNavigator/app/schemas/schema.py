import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict):
    query: str
    user_id: str
    messages: Annotated[list, operator.add]
    sql_results: dict
    recommendations: list
    vector_results: list
    next_agent: str
    final_response: str
    error: str
