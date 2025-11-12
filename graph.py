import time
from operator import add
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph.state import END, START, StateGraph

from models import TextAnalysisReport
from tools import read_file_tool, write_file_tool

load_dotenv()


@tool
def read_file(path: str) -> str:
    return read_file_tool(path)


@tool
def write_file(path: str, content: str) -> str:
    return write_file_tool(path, content)


llm = ChatOpenAI(
    model="openai/gpt-oss-safeguard-20b", base_url="https://openrouter.ai/api/v1"
)


class AnalysisState(TypedDict):
    messages: Annotated[list[BaseMessage], add]
    filename: str
    text: str
    tone: str
    grammar_report: TextAnalysisReport
    final_report: TextAnalysisReport
    report_path: str


tone_agent = llm
grammar_agent = llm.with_structured_output(TextAnalysisReport)
merge_agent = llm.with_structured_output(TextAnalysisReport)

TONE_AGENT_PROMPT = """
    You are ToneAgent, an expert at analyzing emotional tone and intent.
    Analyze the emotional tone and intent of the given text in a concise, single-sentence description.

    Text to analyze:
    {text}
    """

GRAMMAR_AGENT_PROMPT = """
    You are CriticAgent, a professional writing critic.
    Evaluate the grammar, clarity, and style of the given text.
    Provide:
    - A grammar score from 0-100
    - Clarity assessment
    - List of specific grammar and style issues
    - Rewrite suggestions with reasons
    - Overall summary
    - Set tone to empty string for now (will be merged later)

    Text to analyze:
    {text}
    """

MERGE_PROMPT = """
    You are a report coordinator merging tone and grammar analyses.
    Combine the following into a unified report:

    Tone Analysis:
    {tone}

    Grammar Report:
    {grammar_report}

    Create a complete TextAnalysisReport that includes:
    - The tone from ToneAgent
    - All grammar analysis from CriticAgent (grammar_score, clarity, issues, rewrite_suggestions, overall_summary)
    """


def read_file_node(state: AnalysisState) -> AnalysisState:
    """Reads the text file for analysis."""
    print("[1/5] Reading file:", state["filename"])
    start_time = time.time()
    text_content = read_file_tool(state["filename"])
    print(
        f"File read successfully ({len(text_content)} chars, {time.time() - start_time:.2f}s)"
    )
    return {**state, "text": text_content, "messages": []}


def tone_analysis_node(state: AnalysisState) -> AnalysisState:
    """Analyzes the emotional tone and intent."""
    print("[2/5] Running ToneAgent analysis...")
    start_time = time.time()

    prompt = TONE_AGENT_PROMPT.format(text=state["text"])
    response = tone_agent.invoke(prompt)
    tone = response.content if hasattr(response, "content") else str(response)

    print(f"ToneAgent completed in {time.time() - start_time:.2f}s")
    return {"tone": tone}


def grammar_analysis_node(state: AnalysisState) -> AnalysisState:
    """Analyzes grammar, clarity, and style."""
    print("[3/5] Running CriticAgent analysis...")
    start_time = time.time()

    prompt = GRAMMAR_AGENT_PROMPT.format(text=state["text"])
    grammar_report = grammar_agent.invoke(prompt)

    print(f"CriticAgent completed in {time.time() - start_time:.2f}s")
    print(f"   Grammar score: {grammar_report.grammar_score}/100")
    return {"grammar_report": grammar_report}


def merge_node(state: AnalysisState) -> AnalysisState:
    """Combines tone and grammar reports into unified analysis."""
    print("4/5] Merging all reports...")
    start_time = time.time()

    prompt = MERGE_PROMPT.format(
        tone=state["tone"],
        grammar_report=state["grammar_report"].model_dump_json(indent=2),
    )

    final_report = merge_agent.invoke(prompt)

    print(f"Merge completed in {time.time() - start_time:.2f}s")
    return {"final_report": final_report}


def write_report_node(state: AnalysisState) -> AnalysisState:
    """Writes the final report to a markdown file."""
    print("[5/5] Writing report to file...")
    start_time = time.time()

    report = state["final_report"]
    markdown = f"""
    # Text Critic Report

    **Tone:** {report.tone}  
    **Grammar Score:** {report.grammar_score}/100  
    **Clarity:** {report.clarity}  

    ## Issues
    {chr(10).join(f"- {i}" for i in report.issues)}

    ## Rewrite Suggestions
    {"".join(f"**Original:** {s.original}\n**Suggestion:** {s.suggestion}\n**Reason:** {s.reason}\n\n" for s in report.rewrite_suggestions)}

    ## Summary
    {report.overall_summary}
    """

    path = write_file("text_critique.md", markdown)

    print(f"Report written to {path} in {time.time() - start_time:.2f}s")
    print("Analysis process finished successfully!")
    return {"report_path": path}


def build_graph():
    """Builds and compiles the text analysis workflow graph."""
    graph = StateGraph(AnalysisState)

    # Add nodes
    graph.add_node("read_file", read_file_node)
    graph.add_node("tone_analysis", tone_analysis_node)
    graph.add_node("grammar_analysis", grammar_analysis_node)
    graph.add_node("merge", merge_node)
    graph.add_node("write_report", write_report_node)

    # Define flow
    graph.add_edge(START, "read_file")

    # Parallel execution after reading file
    graph.add_edge("read_file", "tone_analysis")
    graph.add_edge("read_file", "grammar_analysis")

    # Merge results
    graph.add_edge("tone_analysis", "merge")
    graph.add_edge("grammar_analysis", "merge")

    # Write final report
    graph.add_edge("merge", "write_report")
    graph.add_edge("write_report", END)

    return graph.compile()
