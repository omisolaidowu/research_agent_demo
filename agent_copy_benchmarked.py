import json
import logging
import time
from pathlib import Path
from urllib.parse import urlparse

from ddgs import DDGS
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from scrapling.fetchers import Fetcher

# diagnostics go to a file so the interactive CLI output stays clean
logger = logging.getLogger("research_agent")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.FileHandler(
        Path(__file__).with_name("research_agent.log"), encoding="utf-8"
    )
    _handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(_handler)

SEARCH_ATTEMPTS = 3
MAX_PAGE_CHARS = 5000  # keeps several pages within the model's 8192-token context


@tool
def web_search(query: str) -> str:
    """search the public web and return result titles, URLs, and summaries."""
    # DDGS intermittently raises "No results found." for queries that succeed
    # on retry, so retry before reporting failure.
    error = None
    for attempt in range(1, SEARCH_ATTEMPTS + 1):
        try:
            results = DDGS().text(query, max_results=5)
            logger.info(
                "web_search ok query=%r attempt=%d results=%d",
                query,
                attempt,
                len(results),
            )
            if results:
                return json.dumps(results, ensure_ascii=False)
            error = "empty result list"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            logger.info(
                "web_search failed query=%r attempt=%d error=%s", query, attempt, error
            )
        time.sleep(attempt)

    # return the failure as a tool result so the model can rephrase the query
    # instead of aborting the whole agent run
    return (
        f"SEARCH_FAILED: the search provider returned no results for {query!r} "
        f"after {SEARCH_ATTEMPTS} attempts ({error}). This is a provider failure, "
        "not evidence that nothing exists. Retry with a differently worded query."
    )


@tool
def extract_webpage(url: str) -> str:
    """fetch a public web page with Scrapling and return its readable text."""
    parsed_url = urlparse(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        logger.info("extract_webpage invalid url=%r", url)
        return "EXTRACTION_FAILED: provide a complete http or https URL."

    try:
        page = Fetcher.get(url)
        # prefer the main article; the whole body includes scripts and menus that
        # filled the 8k context window and left no room for the answer
        text = ""
        for selector in (
            "main *::text",
            "article *::text",
            "body *:not(script):not(style):not(noscript):not(nav):not(header):not(footer)::text",
        ):
            text = "\n".join(
                v.strip() for v in page.css(selector).getall() if v.strip()
            )
            if len(text) > 500:
                break
    except Exception as exc:
        logger.info(
            "extract_webpage failed url=%s error=%s: %s", url, type(exc).__name__, exc
        )
        return f"EXTRACTION_FAILED: could not fetch {url} ({type(exc).__name__}: {exc}). Try another source."

    logger.info("extract_webpage url=%s chars=%d", url, len(text))
    if text:
        return text[:MAX_PAGE_CHARS]
    return "EXTRACTION_FAILED: no readable page text was found. Try another source."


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

    decision = response.content.strip().upper() == "RESEARCH"
    logger.info(
        "classifier raw=%r research=%s question=%r",
        response.content,
        decision,
        question,
    )
    return decision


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

            answer = result["messages"][-1].content
            if not answer:
                logger.info("empty final response for question=%r", question)
                answer = (
                    "The model returned an empty answer (likely the context window "
                    "was exhausted). Please retry or narrow the question."
                )
            print(f"\nAgent: {answer}\n")

        except Exception as exc:
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    main()
