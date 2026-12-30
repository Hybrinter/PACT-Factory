"""Run the local model where no network exists, and answer the prompts of ask_documents.py.

ask_documents.py starts this in a sandbox. It is of no use by itself. Each line of the input is a
JSON list of two texts: what the model is to know, and what it is asked. Each line of the output is
the reply as a JSON string, or `null` if there was none. The server remembers the first text as
long as it stays the same, so many questions on the same pages are fast.

Pi carries each question to the model, without tools, extensions or a saved session. This refuses to
start if there is any network interface besides the loopback, because then the documents could leave
this computer.
"""

import http.client
import json
import os
import subprocess
import sys
import time
from pathlib import Path

INTERFACES = Path("/proc/net/dev")
HOST, PORT = "127.0.0.1", 8000
MODEL = "neutrino-2"
CONTEXT = 32768
LONGEST_REPLY = 6000
STARTS = 240
PAUSE = 0.5
PATIENCE = 180
NETWORK, NO_SERVER = 3, 4  # exit codes
SERVER = [
    *("fermion", "serve", MODEL, "--ctx", str(CONTEXT), "--parallel", "1", "--temperature", "0"),
    *("--host", HOST, "--port", str(PORT)),
]
PI = [
    *("pi", "--print", "--offline", "--no-session", "--no-tools", "--no-extensions", "--no-mcp"),
    *("--no-skills", "--no-prompt-templates", "--no-context-files", "--no-approve"),
    *("--model", f"local/{MODEL}", "--thinking", "low"),
]
PROVIDERS = {
    "providers": {
        "local": {
            "baseUrl": f"http://{HOST}:{PORT}/v1",
            "api": "openai-completions",
            "apiKey": "none",
            "models": [
                {
                    "id": MODEL,
                    "reasoning": True,
                    "contextWindow": CONTEXT,
                    "maxTokens": LONGEST_REPLY,
                }
            ],
        }
    }
}


def interfaces(listing: str) -> set[str]:
    """Name the network interfaces in the text of /proc/net/dev."""
    return {line.split(":")[0].strip() for line in listing.splitlines() if ":" in line}


def wait(server: subprocess.Popen[bytes]) -> bool:
    """Wait until the server answers; return whether it does."""
    for _ in range(STARTS):
        if server.poll() is not None:
            return False
        connection = http.client.HTTPConnection(HOST, PORT, timeout=PAUSE)
        try:
            connection.request("GET", "/v1/models")
            if connection.getresponse().status == http.client.OK:
                return True
        except (OSError, http.client.HTTPException):
            pass
        finally:
            connection.close()
        time.sleep(PAUSE)
    return False


def ask(agent: Path, knowledge: str, question: str) -> str | None:
    """Ask the model through Pi; return the reply, or nothing if there was none."""
    known = agent / "knowledge.txt"
    known.write_text(knowledge, encoding="utf-8")
    command = [*PI, "--system-prompt", str(known)]
    try:
        done = subprocess.run(
            command, input=question, capture_output=True, text=True, timeout=PATIENCE, check=False
        )
    except subprocess.TimeoutExpired:
        return None
    return done.stdout.strip() or None


def main() -> int:
    """Start the server, answer every prompt, and stop the server; return the exit code."""
    if interfaces(INTERFACES.read_text(encoding="utf-8")) != {"lo"}:
        return NETWORK
    agent = Path(os.environ["PI_CODING_AGENT_DIR"])
    agent.mkdir()
    (agent / "models.json").write_text(json.dumps(PROVIDERS), encoding="utf-8")
    with subprocess.Popen(SERVER, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
        try:
            if not wait(server):
                return NO_SERVER
            for line in sys.stdin:
                print(json.dumps(ask(agent, *json.loads(line))), flush=True)
        finally:
            server.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
