"""Foresight: resource-aware multimodal local research agent."""

__version__ = "0.1.0"


def __getattr__(name):
    if name == "ResearchAgent":
        from .agent import ResearchAgent
        return ResearchAgent
    raise AttributeError(name)
