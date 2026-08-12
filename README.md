<div align="center">
<img src="https://images.unsplash.com/photo-1695668548342-c0c1ad479aee?auto=format&fit=crop&w=1800&h=600&q=82" alt="Voice and dashboard requests passing through approval gates to a cloud coordinator and parallel engineering agents" width="100%" />
<sub>Real photography by <a href="https://unsplash.com/photos/a-rack-of-servers-in-a-server-room-2JJ3wBHu4_0">Kevin Ache on Unsplash</a>.</sub>

# Runner Control
### A voice-first, approval-gated control plane for cloud-hosted open-model agents.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Coordinator](https://img.shields.io/badge/Coordinator-GPT--OSS_20B-7C3AED?style=flat-square)
![Runtime](https://img.shields.io/badge/Runtime-Ollama-111827?style=flat-square)
![Safety](https://img.shields.io/badge/Writes-Approval_Gated-D4A72C?style=flat-square)

[Architecture](#architecture) · [Safety](#approval-and-safety-boundary) · [Setup](#quick-start) · [Workflows](#workflow-fleet)
</div>

---

## Overview

Runner Control is an experimental local control plane for a voice/typed AI assistant whose main coordinator runs remotely on GitHub Actions. The local machine owns microphone input, a localhost dashboard, approval prompts, session state, and speech playback. A long-running Ollama/GPT-OSS watcher on a hosted runner handles conversation and routing, while separate background agent jobs perform bounded engineering work on reviewable branches.

The system also includes GitHub tools, a skill registry, Streamable HTTP MCP support, usage metering, model routing, parallel subtask dispatch, watcher handoff, and multiple model/hardware experiment workflows.

## Architecture

```mermaid
flowchart LR
    Voice["Microphone / typed input"] --> Local["Local dashboard + session"]
    Local --> Relay["GitHub-backed request relay"]
    Relay <--> Coordinator["GPT-OSS 20B watcher<br/>GitHub Actions + Ollama"]
    Coordinator --> Router["Skills + tool router"]
    Router --> Read["Read-only GitHub / MCP"]
    Router --> Gate{"Write or delegation?"}
    Gate -- Yes --> Approval["One-time dashboard approval"]
    Approval --> Workers["Parallel background agents"]
    Workers --> PR["New branch + pull request"]
    Coordinator --> Speech["Local response + TTS"]
```

## Core subsystems

| Module | Responsibility |
|---|---|
| `run_all.py` | Environment loading, watcher startup, microphone/TTS, localhost dashboard, response polling |
| `control_plane.py` | Sessions, usage, GitHub tools, MCP, skills, routing, approvals, delegation |
| `ollama_relay.py` | Request/response bridge to the hosted coordinator |
| `watch_and_respond.py` | Long-lived GPT-OSS watcher, completion queue, heartbeat, and watcher handoff |
| `runner_agent.py` | Bounded file/read/write/check engineering loop with checkpoints |
| `live_split_on_pauses.py` | Streaming voice segmentation |

## Approval and safety boundary

- Dashboard binds to localhost.
- Read-only tools may run directly when enabled.
- GitHub writes, MCP writes, and agent dispatch require one-time approval.
- Approvals expire after 15 minutes.
- Owner/repository allow-lists constrain GitHub reach.
- Destructive delete/force/secret/transfer actions are blocked.
- Background workers restrict paths, sizes, workflow edits, and commands.
- Engineering output goes to `agent/gpt-oss-<run id>` and a pull request—never directly to the base branch.
- Session logs exclude credentials and are gitignored.

## Quick start

```bash
git clone https://github.com/TanishC4444/runnerTests.git
cd runnerTests
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
cp .env.example .env
```

Set `GH_TOKEN` in `.env`, configure the `RUNNER_PAT` Actions secret, then:

```bash
python run_all.py
```

Open `http://127.0.0.1:8765`. A cold hosted start can take several minutes because Ollama and the ~14 GB GPT-OSS weights may need to install/download.

## Workflow fleet

| Workflow | Role |
|---|---|
| `gptoss_watcher.yml` | Long-lived conversational GPT-OSS coordinator with automatic near-timeout handoff |
| `agent_worker.yml` | Background engineering worker that pushes a branch and opens a PR |
| `bakeoff.yml` | Parallel local-model comparison |
| `deepdive.yml` | Focused model/runtime experiments |
| `measure-space.yml` | Hosted-runner disk and hardware measurement |
| `qwen_watcher.yml` | Alternative Qwen watcher experiment |

## Extensibility

Skills are JSON packages defining triggers, mode, model, tools, required context, and injected instructions. MCP servers are configured separately and only Streamable HTTP transport is implemented. The included registries discover configuration at runtime and expose enable/disable state in the dashboard.

## Repository map

```text
runnerTests/
├── control_plane.py
├── run_all.py
├── runner_agent.py
├── watch_and_respond.py
├── ollama_relay.py
├── dashboard/
├── config/
├── skills/
├── .github/workflows/
├── SETUP_CONTROL_PLANE.md
├── requirements-local.txt
└── requirements-runner.txt
```

## Engineering tradeoffs

- GitHub Actions removes the need for a local GPU/API but introduces cold starts, CPU latency, six-hour job caps, cache quotas, and repo-backed relay traffic.
- Watcher handoff extends a session beyond one job while creating state-synchronization complexity.
- Approval gates protect writes but require a responsive local user.
- The control plane is feature-rich and correspondingly large; module boundaries and automated safety tests are high-value next steps.
- A large speech-recognition model is tracked in the repository, increasing clone size.

## Skills demonstrated

Agent orchestration · voice interfaces · safety/approval systems · GitHub API automation · Ollama deployment · durable sessions · MCP/tool registries · workflow handoff · background PR agents · resource governance

## Resume-ready highlight

> Architected a voice-first AI control plane that runs a 20B open-model coordinator on GitHub Actions, routes read tools automatically, approval-gates every write/delegation, fans engineering tasks to bounded background agents, and returns all changes through reviewable pull requests.

## License

No license file is currently included.

