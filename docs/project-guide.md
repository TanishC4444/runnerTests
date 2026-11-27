> Earlier detailed notes. Current setup and checked status are in the root README.

# runnerTests — extensible voice + agent prototype

One command starts a typed/voice assistant, guarded MCP tools, web research,
background agent teams, and a local monitoring dashboard. The main Qwen chat
stays responsive while small open models run on disposable GitHub Actions
runners. Ollama and its models are never installed on this Mac.

## Start it

1. Copy `.env.example` to `.env` if needed.
2. Put your GitHub token in `GH_TOKEN` and your Groq key in `GROQ_API_KEY`.
3. Install packages with `python3 -m pip install -r requirements.txt`.
4. Push this version to `main` so GitHub can see `agent_worker.yml`.
5. Check connections with `python3 prototype.py --check`.
6. Launch with `python3 prototype.py`.
7. Open the dashboard URL printed in the terminal, normally `http://127.0.0.1:8765`.

At the prompt, type normally or press Enter on an empty line and speak. Voice
becomes text inside the same conversation; there is no separate voice mode.
Assistant replies are spoken automatically using macOS text-to-speech. Press
Enter while it is talking to interrupt it and immediately start microphone
input, or start typing a replacement request.

Useful commands:

- `/tools` — available MCP tools.
- `/mute` and `/unmute` — disable or enable spoken replies.
- `/mcps`, `/skills`, `/agents` — enabled extension definitions.
- `/run code_plan describe what to build` — start one exact team.
- `/jobs` and `/result JOB_ID` — inspect background work.
- `/quit` — stop the local app.

Natural wording also works. For example, “use coding agents in the background
to plan a Python API” selects the code-planning team. “Deep research this in
the background” selects web research, Hermes analysis, and Llama review.

## The small set of moving parts

- `prototype.py` — the unified type/voice prompt, Qwen conversation, tool selection, commands, and write approval.
- `mcp_hub.py` and `github_mcp.py` — one combined MCP catalog. GitHub has a limited read fallback; extra MCPs use Streamable HTTP.
- `runtime_registry.py` — loads and validates the three extension registries.
- `config/mcps.json` — MCP locations and names of environment variables containing their bearer tokens. It never contains secrets.
- `config/skills.json` — trigger phrases, instructions, MCP needs, and agent teams. A runtime skill is a reusable routing recipe.
- `config/agents.json` — allowlisted GitHub-hosted model profiles, roles, and output limits.
- `background_agents.py` — parallel jobs, web research, Actions dispatch, artifact collection, and local checkpoints.
- `.github/workflows/agent_worker.yml` — isolated, read-only cloud worker.
- `.github/scripts/cloud_agent.py` — bounded Ollama call used inside that worker.
- `dashboard_server.py` and `dashboard/index.html` — local, read-only monitor.
- `voice_input.py`, `speech_output.py`, and `model/` — offline speech-to-text plus interruptible macOS spoken replies.
- `runtime_data/jobs.json` — restart-safe local job history; generated and ignored by Git.

## Add an MCP

Add an enabled entry to `config/mcps.json` with a unique id, an HTTPS URL, and
optionally an `auth_env`. Put that token in `.env`, never in the JSON file.
Restart the app. Tools from an added server appear as `serverid__toolname`, so
two servers cannot collide. Tools with no MCP `readOnlyHint` are treated as
writes and require approval.

This prototype supports remote Streamable HTTP MCPs with bearer tokens. MCPs
that require a browser OAuth exchange, stdio process, or custom headers need a
small transport adapter before they can be enabled.

## Add a skill or cloud agent

Add a skill recipe to `config/skills.json`. Its `agents` must name enabled
profiles from `config/agents.json`. Add a cloud profile to `config/agents.json`,
then add the same profile id/model mapping to the workflow choice list and shell
`case`. This deliberate two-place allowlist prevents an edited request from
turning into arbitrary runner execution.

Cloud agents only analyze and return text. They cannot push code, mutate a
repository, execute user-provided shell, or call MCP tools. Repository writes
remain in the foreground Qwen/MCP loop where the exact arguments are shown and
you must approve them. This separates cheap autonomous thinking from
consequential actions.

## How one background job flows

1. Qwen/rules match the request to a skill.
2. The job manager starts the skill's independent agents in parallel.
3. Web work uses Groq Compound Mini when enabled.
4. Each model profile dispatches `agent_worker.yml` to a fresh GitHub runner.
5. The runner restores its Ollama cache, runs one bounded prompt, and uploads a three-day result artifact.
6. The local app downloads each artifact and asks Qwen to synthesize them.
7. Job state is checkpointed locally and displayed on the dashboard throughout.

## Limits you should know

- The current Groq tier still limits Qwen requests/tokens. Only the best matching MCP tool is offered per turn and responses stay short.
- Every cloud profile consumes GitHub Actions minutes. Public/private allowances depend on your GitHub plan.
- The three cached models use roughly 2 GB each. GitHub's default repository cache allowance is 10 GB, and caches unused for seven days can be evicted.
- Each cloud run is capped at 30 minutes and 1,200 generated tokens; objectives are capped at 5,000 characters. Artifacts expire after three days.
- This is a prototype orchestration runtime, not a secure multi-tenant service. The dashboard binds to localhost and exposes no credentials or mutation API.
- Background models create plans/reviews, not commits. A future code-execution worker should use a temporary branch, tests, and explicit merge approval.

The configured Ollama tags are `hermes3:3b`, `qwen2.5-coder:3b`, and
`llama3.2:3b`. They are intentionally small enough for standard GitHub-hosted
runners and the repository cache budget.
