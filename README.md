# runnerTests — simplified prototype

This is one text-and-voice assistant with GitHub MCP, current web research, and
multi-agent background work. Voice is transcribed locally with Vosk; Qwen
handles the main conversation; Groq Compound Mini searches the web; and Hermes
3 runs through Ollama only on disposable GitHub-hosted Actions runners.

## The only files you need for the prototype

- `prototype.py` — launch command, chat loop, tool selection, and write approval.
- `github_mcp.py` — GitHub MCP connection and a limited REST read fallback.
- `voice_input.py` — pause-based offline microphone transcription.
- `background_agents.py` — web researcher, local Hermes analyst, and job manager.
- `dashboard_server.py` and `dashboard/` — local read-only operations monitor.
- `.github/workflows/hermes_worker.yml` — GitHub-hosted Ollama/Hermes worker.
- `model/` — the bundled offline English speech model.
- `.env` — your two local credentials; it is ignored by Git.
- `tests/test_prototype.py` — fast tests that do not make network calls.

## Setup

1. Copy `.env.example` to `.env` if `.env` does not already exist.
2. Set `GH_TOKEN` to a GitHub token with access to the repositories you want.
3. Set `GROQ_API_KEY`.
4. Install dependencies: `python3 -m pip install -r requirements.txt`.
5. Verify the GitHub MCP connection: `python3 prototype.py --check`.
6. Start everything: `python3 prototype.py`.
7. Open the printed dashboard URL, normally `http://127.0.0.1:8765`.

Try: `List my recently updated repositories`, `Read README.md from
TanishC4444/runnerTests`, or `Show recent workflow runs for runnerTests`.

At the normal prompt, type a request or press Enter without typing to activate
the microphone. Speak and pause for about three quarters of a second. The
transcript is used in the same conversation as typed input.

Current web questions such as `search the web for today's AI news` automatically
use Groq Compound Mini web search. To start a background team naturally, say
`in the background, use multiple agents to research ...`. Check progress with
`/jobs` and read a finished answer with `/result JOB_ID`.

## Cloud Hermes agent

Nothing from Ollama is installed or downloaded on your Mac. When a background
job starts, the app dispatches `hermes_worker.yml` to GitHub Actions. The hosted
runner restores a cache for the roughly 2 GB Hermes 3B model, starts Ollama,
runs the bounded analysis, and uploads a short result artifact. On a cache miss,
GitHub downloads the model once and stores it for future runs. Qwen then
synthesizes the web and Hermes results while your main chat stays available.

The dashboard shows GitHub MCP health, voice and web status, local background
job steps, and recent cloud Hermes runs. It binds only to `127.0.0.1` and never
returns credentials to the browser.

The prototype sends only the single best-matching tool to Qwen on each model
call. This keeps the request under the current 8,000-token-per-minute Groq tier.
Read-only calls run immediately. Any MCP tool not advertised as read-only shows
its exact arguments and asks for confirmation before it runs.

## Connection behavior

The MCP endpoint is `https://api.githubcopilot.com/mcp/`. Toolsets are sent in
the `X-MCP-Toolsets` header rather than combined in the URL path. The MCP
session is reused across tool discovery and calls.

If MCP is unavailable, three basic reads (`get_me`, repository listing, and
file reading) remain available through GitHub's REST API. `--check` exits with
an error in fallback mode so an MCP failure cannot be mistaken for success.
