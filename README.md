# Local AI Runner Experiments

An experimental local-AI runner and control-plane project for orchestrating model responses, benchmark runs, and GitHub Actions-based workers.

## Components

- `control_plane.py` — control-plane service
- `runner_agent.py` and `run_all.py` — runner orchestration
- `tests/` — automated tests
- `.github/workflows/` — manual and scheduled worker/benchmark workflows
- `SETUP_CONTROL_PLANE.md` — control-plane setup notes

## Local setup

```bash
python -m pip install -r requirements-local.txt
python -m pytest tests
```

Some workflows additionally require Ollama, GitHub credentials, and repository secrets. Copy `.env.example` to a local `.env` and fill in only your own values.

## Safety and cost

Model downloads, hosted-runner time, and API access can be costly. Run workflows manually first, scope secrets narrowly, and do not commit models, credentials, or generated runtime data.
