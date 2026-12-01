import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

from ddgs import DDGS
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from pypdf import PdfReader
from scrapling.fetchers import Fetcher


@tool
def web_search(query: str) -> str:
    """search the public web and return result titles, URLs, and summaries."""
    results = DDGS().text(query, max_results=5)
    return json.dumps(results, ensure_ascii=False)


@tool
def extract_webpage(url: str) -> str:
    """fetch a public web page with Scrapling and return its readable text."""
    parsed_url = urlparse(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("Provide a complete http or https URL.")

    page = Fetcher.get(url)
    text = "\n".join(
        value.strip() for value in page.css("body *::text").getall() if value.strip()
    )
    if text:
        return text[:12000]
    else:
        return "No readable page text was found."


# read the request classifier prompt
CLASSIFIER_PATH = Path(__file__).with_name("REQUEST_CLASSIFIER.md")
CLASSIFIER_PROMPT = CLASSIFIER_PATH.read_text(encoding="utf-8").strip()

# read the research skill prompt
RESEARCH_SKILL_PATH = Path(__file__).with_name("RESEARCH_SKILL.md")
RESEARCH_SKILL = RESEARCH_SKILL_PATH.read_text(encoding="utf-8").strip()


def is_research_request(model, question: str) -> bool:
    response = model.invoke(
        [
            {
                "role": "system",
                "content": CLASSIFIER_PROMPT,
            },
            {
                "role": "user",
                "content": question,
            },
        ]
    )

    return response.content.strip().upper() == "RESEARCH"


def main() -> None:

    # connect to the local model through LM Studio
    model = ChatOpenAI(
        model="qwen/qwen3.5-9b",
        base_url="http://127.0.0.1:1234/v1",
        api_key="lm-studio",
    )

    # create the research agent
    agent = create_agent(
        model,
        [
            web_search,
            extract_webpage,
        ],
        system_prompt=RESEARCH_SKILL,
        checkpointer=InMemorySaver(),
    )

    # maintain one conversation thread throughout this CLI session
    config = {"configurable": {"thread_id": "research-session-1"}}

    while True:
        question = input("You: ").strip()

        if not question:
            continue

        if question.lower() in {"exit", "quit"}:
            break

        try:
            # validate the request before invoking the research agent
            if not is_research_request(model, question):
                print(
                    "\nAgent: I'm a specialized research assistant. Your request is out of my scope.\n"
                )
                continue

            # Execute the research request
            result = agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config=config,
            )

            print(f"\nAgent: {result['messages'][-1].content}\n")

        except Exception as exc:
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    main()
