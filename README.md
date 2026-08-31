# runnerTests — simplified prototype

This is a small text-or-voice GitHub assistant. Qwen selects one relevant
GitHub tool, the official GitHub MCP server runs it, and the result comes back
into the conversation. Voice is transcribed locally with Vosk.

## The only files you need for the prototype

- `prototype.py` — launch command, chat loop, tool selection, and write approval.
- `github_mcp.py` — GitHub MCP connection and a limited REST read fallback.
- `voice_input.py` — pause-based offline microphone transcription.
- `model/` — the bundled offline English speech model.
- `.env` — your two local credentials; it is ignored by Git.
- `tests/test_prototype.py` — fast tests that do not make network calls.

## Setup

1. Copy `.env.example` to `.env` if `.env` does not already exist.
2. Set `GH_TOKEN` to a GitHub token with access to the repositories you want.
3. Set `GROQ_API_KEY`.
4. Install dependencies: `python3 -m pip install -r requirements.txt`.
5. Verify the GitHub MCP connection: `python3 prototype.py --check`.
6. Start the prototype: `python3 prototype.py`.
7. Or start voice input: `python3 prototype.py --voice`.

Try: `List my recently updated repositories`, `Read README.md from
TanishC4444/runnerTests`, or `Show recent workflow runs for runnerTests`.

In voice mode, wait for `Listening…`, speak, and pause for about three quarters
of a second. The transcript is printed and used exactly like typed input. This
bundled model transcribes English speech; it does not translate between
languages.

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
