import time
from operator import add
import json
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
    """Read the contents of the file at `path`."""
    return read_file_tool(path)


@tool
def write_file(path: str, content: str) -> str:
    """Write `content` to the file at `path` and return the written path."""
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
grammar_agent = llm
merge_agent = llm

TONE_AGENT_PROMPT = """
    You are ToneAgent, an expert at analyzing emotional tone and intent.
    Analyze the emotional tone and intent of the given text in a concise, single-sentence description.

    Text to analyze:
    {text}
    """

GRAMMAR_AGENT_PROMPT = """
    You are CriticAgent, a professional writing critic.
    Evaluate the grammar, clarity, and style of the given text.

    Respond with valid JSON only, matching exactly this schema:
    {{
        "tone": "",
        "grammar_score": <integer 0-100>,
        "clarity": "<short description>",
        "issues": ["<issue1>", "<issue2>", ...],
        "rewrite_suggestions": [
            {{
                "original": "<original sentence>",
                "suggestion": "<improved sentence>",
                "reason": "<why the change helps>"
            }}
        ],
        "overall_summary": "<paragraph summary>"
    }}

    Requirements:
    - Output must be valid JSON with double-quoted keys and strings.
    - Do not include backticks or additional commentary.
    - Set "tone" to an empty string; it will be filled later.

    Text to analyze:
    {text}
    """

MERGE_PROMPT = """
    You are a report coordinator merging tone and grammar analyses.
    Combine the following into a unified report.

    Respond with valid JSON only, matching exactly this schema:
    {{
        "tone": "<tone sentence>",
        "grammar_score": <integer 0-100>,
        "clarity": "<clarity assessment>",
        "issues": ["<issue1>", "<issue2>", ...],
        "rewrite_suggestions": [
            {{
                "original": "<original sentence>",
                "suggestion": "<improved sentence>",
                "reason": "<why the change helps>"
            }}
        ],
        "overall_summary": "<paragraph summary>"
    }}

    Requirements:
    - Output must be valid JSON with double-quoted keys and strings.
    - Do not include backticks or additional commentary.

    Tone Analysis:
    {tone}

    Grammar Report JSON:
    {grammar_report_json}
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
    response = grammar_agent.invoke(prompt)
    content = response.content if hasattr(response, "content") else str(response)

    try:
        data = json.loads(content)
        grammar_report = TextAnalysisReport.model_validate(data)
    except Exception as exc:
        raise ValueError(
            f"CriticAgent returned invalid JSON:\n{content}"
        ) from exc

    print(f"CriticAgent completed in {time.time() - start_time:.2f}s")
    print(f"   Grammar score: {grammar_report.grammar_score}/100")
    return {"grammar_report": grammar_report}


def merge_node(state: AnalysisState) -> AnalysisState:
    """Combines tone and grammar reports into unified analysis."""
    print("[4/5] Merging all reports...")
    start_time = time.time()

    prompt = MERGE_PROMPT.format(
        tone=state["tone"],
        grammar_report_json=state["grammar_report"].model_dump_json(indent=2),
    )

    response = merge_agent.invoke(prompt)
    content = response.content if hasattr(response, "content") else str(response)

    try:
        data = json.loads(content)
        final_report = TextAnalysisReport.model_validate(data)
    except Exception as exc:
        raise ValueError(
            f"Merge agent returned invalid JSON:\n{content}"
        ) from exc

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

    path = write_file_tool("text_critique.md", markdown)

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
