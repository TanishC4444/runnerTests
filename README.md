# Local AI Runner Experiments

An experimental Python project for orchestrating local AI runners, benchmark workflows, and GitHub Actions-based workers.

## Overview

The repository contains a control plane, runner agents, automated tests, and GitHub Actions workflows for experimenting with local-model execution and hosted workers.

## Features

- Control-plane orchestration
- Runner-agent workflows
- Automated tests
- GitHub Actions worker and benchmark workflows
- Local environment configuration

## Prerequisites

- Python 3
- Dependencies in `requirements-local.txt`
- Ollama for workflows that require it
- GitHub credentials/secrets for hosted workflows

## Installation

```bash
git clone https://github.com/TanishC4444/runnerTests.git
cd runnerTests
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements-local.txt
```

## Testing

```bash
python -m pytest tests
```

## Configuration

Copy `.env.example` to `.env` and supply only local values. Use GitHub Actions secrets for hosted workflows.

## Project Structure

```text
runnerTests/
├── control_plane.py
├── runner_agent.py
├── run_all.py
├── tests/
├── .github/workflows/
└── SETUP_CONTROL_PLANE.md
```

## Safety and Cost

Model downloads, hosted-runner time, and external API access can incur cost or consume significant resources. Test workflows manually first and never commit models, credentials, or runtime data.

## Status

Experimental infrastructure project.

## License

No separate license is currently specified in the repository.
