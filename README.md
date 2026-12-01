
# Research Agent Demo

This is a small research-agent demo created for learning purposes only. It is
not production software.

## How it works

This project does **not** implement the Agent Skills standard. It loads two
named Markdown files as prompts: [REQUEST_CLASSIFIER.md](./REQUEST_CLASSIFIER.md)
classifies each request, and [RESEARCH_SKILL.md](./RESEARCH_SKILL.md) provides
the research agent's system instructions. The latter is a prompt file, not a
dynamically discovered skill.

The classifier and agent use the configured LM Studio model. The agent's
conversation state is kept in memory for the current CLI session.

## Run

After cloning the repository, start the configured model and
OpenAI-compatible server in LM Studio, then install the required Python
packages manually:

```powershell
git clone <repository-url>
cd research_agent
python -m pip install langchain langchain-openai ddgs "scrapling[fetchers]"
```

### Run the agent (no benchmarking)

```powershell
python agent.py
```

This is the standard way to use the research agent. It does not measure or
record anything. Type `exit` or `quit` to end the session.

The current agent exposes web search and page extraction tools; it does not
currently expose a local-document search tool. Web tools may access external
websites.

## Benchmark

`benchmark.py` does not run `agent.py`. It imports and runs
[agent_copy_benchmarked.py](./agent_copy_benchmarked.py), a copy of `agent.py`
that has been adapted for benchmarking. The copy keeps the same model,
prompts, classifier and tools, but adds diagnostic logging (classifier
decisions, tool calls, search result counts, extracted character counts and
failures) to `research_agent.log`, plus search retries, safer page extraction
and empty-answer handling. Because of these differences, benchmark results
describe the benchmarked copy, not `agent.py` exactly. `benchmark.py` then adds
resource and inference measurements around each request. To run it instead of
`agent.py`, install `psutil` manually
(`python -m pip install psutil`), then run:

```powershell
python benchmark.py --label baseline
```

Use it with the same LM Studio configuration for each comparison. interactively, and use `exit` or `quit` to end the session.
Use a different `--label` for each configuration. Each request
prints its own timing, system-wide CPU and RAM, and NVIDIA GPU 0 utilization
and VRAM table. Memory is reported in GiB. Resource peaks are sampled
approximately once per second; short spikes may be missed. If `nvidia-smi`
is unavailable, GPU measurements are shown as `N/A`.

The benchmark runs persistent LM Studio model and server log streams when
`lms` is available. Model input/output events and server request and timing
events are associated with the request's time window; they have no verified
request ID and may include other clients' activity. Run without concurrent
clients for more useful comparisons. Callback token usage takes precedence
over log counts, so the two are not added together. Per-call speeds are
averaged and evaluation times are summed when available; missing or incomplete
measurements show as `N/A`.

Results are appended to `benchmark_results.csv` (or the path passed with
`--csv`). The CSV includes the question, configuration label, measurements,
sources and warnings, but not the full response. Questions and errors may be
sensitive; protect the CSV accordingly. Log prompt and response content is not
saved.

For comparisons, repeat the same request and keep model and server settings,
machine load, and conversation history consistent. The in-memory checkpoint
persists conversation history during a session; restart the script between
independent runs if the baseline should start without prior messages.
