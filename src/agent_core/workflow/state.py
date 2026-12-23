"""Request-local state for the single model and tool loop."""

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    preferred_language: str
