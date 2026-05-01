# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository purpose

This is the companion repo for Ed Donner's **LLM Engineering** 8-week course. It is **not** a deployable application — it is a collection of teaching materials organized as Jupyter notebooks (`weekN/dayM.ipynb`) plus supporting Python modules. Work here usually means running/modifying notebooks, not building or shipping a product.

The course material was fully refreshed in December 2025. A parallel `original` branch holds the legacy videos' code (`git checkout original`).

## Environment & commands

The project uses **uv** (see `pyproject.toml` and `uv.lock`) but also ships a conda `environment.yml` and `requirements.txt` for students on different platforms. Python **>=3.11** is required.

- Install deps (uv): `uv sync`
- Install deps (pip): `pip install -r requirements.txt`
- Launch notebooks: `jupyter lab` (run from repo root so relative paths in notebooks resolve)
- Setup guide: `setup/SETUP-new.md` — point students here for env issues
- Diagnostics for a broken install: run `setup/diagnostics.ipynb` or `python setup/diagnostics.py`

There are no unit tests, no linter config, and no build step — "running it" means executing notebook cells.

## Secrets / API keys

Notebooks expect a `.env` at the repo root loaded via `python-dotenv` (`load_dotenv(override=True)`). Common keys: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `HF_TOKEN`. Ollama (`ollama run llama3.2`) is the offline alternative used throughout week 1 and referenced as a fallback elsewhere — prefer suggesting it before asking the user to spend on APIs.

Cheapest models the README tells students to use when cost-conscious: OpenAI `gpt-4.1-nano`, Anthropic `claude-3-haiku-20240307`. Keep these as defaults when editing example code unless a lesson specifically needs a larger model.

## Repo layout (big picture)

- `week1/` … `week8/` — one folder per course module. Each has `dayN.ipynb` lab notebooks, optional `solution(s)/`, and `community-contributions/` (student PRs — treat as read-only reference material, don't refactor).
- `guides/` — standalone reference notebooks (e.g. `09_ai_apis_and_ollama.ipynb` for provider alternatives).
- `setup/` — platform setup docs and the diagnostics script.
- `extras/`, `assets/` — course extras and images.
- `community-contributions/` (repo root) — cross-week student submissions.

Weeks progress from single-file API calls (week 1) → RAG and LangChain (week 5) → fine-tuning (week 7) → a multi-agent autonomous system (week 8). Only week 8 has meaningful cross-file Python architecture; everything earlier is largely self-contained per notebook.

## Week 8 agent framework (the one non-trivial architecture)

`week8/deal_agent_framework.py` orchestrates a pipeline of agents that live in `week8/agents/`. The moving parts:

- `agents/agent.py` — tiny `Agent` base class; just provides colored `log()` output keyed by `self.name`/`self.color`. Every concrete agent subclasses it.
- `PlanningAgent` coordinates the others: `ScannerAgent` (pulls RSS deals via `feedparser`) → `EnsembleAgent` (combines `FrontierAgent` + `SpecialistAgent` + `NeuralNetworkAgent` price estimates) → `MessagingAgent` (push notifications on a good deal).
- Persistent state lives in two files next to the framework: a Chroma vector store at `week8/products_vectorstore/` and `week8/memory.json` (list of `Opportunity` objects already surfaced).
- `pricer_service.py` / `pricer_service2.py` / `pricer_ephemeral.py` deploy the specialist pricing model to **Modal** (`modal.com`) — running them requires `modal` auth set up.
- Gradio UIs: `price_is_right.py` (and variants in `day*.ipynb`) wrap the framework in a browser UI.

When modifying week 8 code, remember agents are instantiated lazily by `DealAgentFramework.init_agents_as_needed()` so that notebooks can import the framework without paying the startup cost of loading embeddings/models.

## Conventions worth preserving

- Notebooks are the source of truth for lessons. If you fix a bug, fix it in the `.ipynb`, not by moving logic into `.py` files — students read the notebook top-to-bottom.
- Don't "clean up" `community-contributions/` or `solutions/` folders — they're student-owned and refactoring them hides attribution.
- Notebook cells routinely use `display(Markdown(...))` from `IPython.display` for rich output; keep that pattern rather than converting to `print`.
- `load_dotenv(override=True)` is the canonical first line of any script/notebook that needs keys — match it when adding new ones.
