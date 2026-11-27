# Voice and Agent Prototype

A typed/voice assistant experiment with guarded MCP tools, background jobs, and a local monitoring dashboard.

## Get the source

```sh
git clone --filter=blob:none https://github.com/TanishC4444/runnerTests.git
cd runnerTests
```

Use a supported Python version for the component. For virtual environments, Windows activation is `.venv\Scripts\activate`; macOS/Linux activation is `source .venv/bin/activate`.

## Run

Requires Python 3.10+, native audio libraries for PyAudio, and a Vosk speech model for voice input. On macOS, install PortAudio before the Python dependencies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python3 prototype.py --check
python3 prototype.py
```

Set the GitHub and Groq credentials described in `.env.example`. Background model work uses GitHub Actions; voice input additionally needs the local audio dependencies and speech model. Open the dashboard URL printed by the launcher, normally `http://127.0.0.1:8765`.

## Checked status

All 12 existing offline tests passed. A separate Groq authentication check succeeded, while the previously configured local GitHub token was rejected. Microphone capture, speech recognition, and cloud job dispatch remain unverified. Replace an invalid token in private settings before using remote jobs. The dashboard can be inspected independently with synthetic status data; that preview does not indicate live workers are connected.

The detailed guide explains tool approval, extension registries, and the differences between local voice work and remote inference.

[Detailed project notes](docs/project-guide.md)

![Actual local preview](docs/local-preview.jpg)
