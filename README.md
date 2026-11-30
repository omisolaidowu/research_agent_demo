
# Research Agent Demo

This is a small research-agent demo created for learning purposes only. It is
not production software.

## How it works

This project does **not** implement the Agent Skills standard. It loads two
named Markdown files as prompts: `REQUEST_CLASSIFIER.md` classifies each
request, and `RESEARCH_SKILL.md` provides the research agent's system
instructions. The latter is a prompt file, not a dynamically discovered skill.

```mermaid
flowchart TD
    U[User request] --> C[Request classifier<br/>REQUEST_CLASSIFIER.md]
    C -->|OUT_OF_SCOPE| X[Out-of-scope response]
    C -->|RESEARCH| A[Research agent<br/>LM Studio + RESEARCH_SKILL.md]
    A --> W[Web search<br/>DDGS]
    A --> E[Web page extraction<br/>Scrapling]
    A --> L[Local document search<br/>documents/ PDFs, Markdown, text]
    W --> R[Research response]
    E --> R
    L --> R
```

The classifier and agent use the configured LM Studio model. The agent's
conversation state is kept in memory for the current CLI session.

## Run

Start the configured model and OpenAI-compatible server in LM Studio, then
install the required Python packages manually:

```powershell
python -m pip install langchain langchain-openai langgraph ddgs "scrapling[fetchers]" pypdf
python agent.py
```

Local documents are searched from the `documents/` directory. Web search and
page extraction may access external websites.
