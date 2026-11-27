# Voice and Agent Prototype

A typed/voice assistant experiment with guarded MCP tools, background jobs, and a local monitoring dashboard.

## Run

```sh
python3 -m pip install -r requirements.txt
cp .env.example .env
python3 prototype.py --check
python3 prototype.py
```

Set the GitHub and Groq credentials described in `.env.example`. Background model work uses GitHub Actions; voice input additionally needs the local audio dependencies and speech model. Open the dashboard URL printed by the launcher, normally `http://127.0.0.1:8765`.

## Checked status

All 12 existing offline tests passed. Microphone capture, speech recognition, real provider calls, and cloud job dispatch were not tested during cleanup. The dashboard can be inspected independently with synthetic status data; that preview does not indicate live workers are connected.

The detailed guide explains tool approval, extension registries, and the differences between local voice work and remote inference.

[Detailed project notes](docs/project-guide.md)

![Actual local preview](docs/local-preview.jpg)
