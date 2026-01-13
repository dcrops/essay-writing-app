from __future__ import annotations

import os
from typing import TypedDict, List, Annotated, Optional

from dotenv import load_dotenv, find_dotenv
from pydantic import BaseModel

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from tavily import TavilyClient
import uuid



load_dotenv(find_dotenv(), override=True)


# ----------------------------
# State
# ----------------------------
class AgentState(TypedDict, total=False):
    task: str
    queries: List[str]
    content: List[str]           # collected research snippets
    draft: str
    critique: str
    iterations: int
    max_iterations: int


# ----------------------------
# Models / clients
# ----------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

tavily_api_key = os.getenv("TAVILY_API_KEY")
tavily = TavilyClient(api_key=tavily_api_key) if tavily_api_key else None


# ----------------------------
# Structured output schema
# ----------------------------
class Queries(BaseModel):
    queries: List[str]


# ----------------------------
# Prompts
# ----------------------------
RESEARCH_PLAN_PROMPT = """You are a research assistant.
Generate 3-5 search queries to research the user's task.
Return only the queries."""
DRAFT_PROMPT = """Write a high-quality essay/response using the provided research snippets.
Be clear, structured, and cite snippets loosely (no need for formal citations)."""
CRITIQUE_PROMPT = """Critique the draft for:
- missing points
- weak reasoning
- clarity issues
- structure issues
Provide actionable feedback."""
REVISE_PROMPT = """Revise the draft using the critique. Improve clarity and completeness."""


# ----------------------------
# Nodes
# ----------------------------
def research_plan_node(state: AgentState) -> AgentState:
    task = state["task"]
    result: Queries = llm.with_structured_output(Queries).invoke(
        [
            SystemMessage(content=RESEARCH_PLAN_PROMPT),
            HumanMessage(content=task),
        ]
    )
    return {"queries": result.queries}


def research_node(state: AgentState) -> AgentState:
    # IMPORTANT BUGFIX vs your screenshot:
    # state.get('content' or []) is WRONG because ('content' or []) == 'content'
    # so you were effectively doing state.get('content') and sometimes getting None.
    content = state.get("content", [])

    if tavily is None:
        # No key: allow pipeline to run without web research
        return {"content": content + ["(Tavily disabled: no TAVILY_API_KEY set)"]}

    for q in state.get("queries", []):
        resp = tavily.search(query=q, max_results=2)
        for r in resp.get("results", []):
            snippet = r.get("content")
            if snippet:
                content.append(snippet)

    return {"content": content}


def generate_node(state: AgentState) -> AgentState:
    task = state["task"]
    research = state.get("content", [])
    draft = llm.invoke(
        [
            SystemMessage(content=DRAFT_PROMPT),
            HumanMessage(content=f"Task:\n{task}\n\nResearch snippets:\n{research}"),
        ]
    ).content
    return {"draft": draft}


def critique_node(state: AgentState) -> AgentState:
    draft = state.get("draft", "")
    critique = llm.invoke(
        [
            SystemMessage(content=CRITIQUE_PROMPT),
            HumanMessage(content=draft),
        ]
    ).content
    return {"critique": critique}


def revise_node(state: AgentState) -> AgentState:
    draft = state.get("draft", "")
    critique = state.get("critique", "")
    revised = llm.invoke(
        [
            SystemMessage(content=REVISE_PROMPT),
            HumanMessage(content=f"Draft:\n{draft}\n\nCritique:\n{critique}"),
        ]
    ).content

    iters = state.get("iterations", 0) + 1
    return {"draft": revised, "iterations": iters}


def should_continue(state: AgentState):
    # Loop until iterations reaches max_iterations
    return "generate" if state.get("iterations", 0) < state.get("max_iterations", 0) else END


# ----------------------------
# Build graph
# ----------------------------
def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("plan", research_plan_node)
    builder.add_node("research", research_node)
    builder.add_node("generate", generate_node)
    builder.add_node("critique", critique_node)
    builder.add_node("revise", revise_node)

    builder.set_entry_point("plan")
    builder.add_edge("plan", "research")
    builder.add_edge("research", "generate")
    builder.add_edge("generate", "critique")
    builder.add_edge("critique", "revise")

    # conditional loop edge
    builder.add_conditional_edges("revise", should_continue)

    # for debugging + optional continuity
    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


graph = build_graph()


def run_essay(task: str, max_iterations: int = 2, thread_id: str | None = None):
    if thread_id is None:
        thread_id = str(uuid.uuid4())

    initial_state = {
        "task": task,
        "content": [],
        "iterations": 0,
        "max_iterations": max_iterations,
    }

    result = graph.invoke(
        initial_state,
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )
    return result
