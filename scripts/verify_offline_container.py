"""Start and query the packaged server inside a container with network disabled."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request


def main():
    if not Path("/.dockerenv").exists():
        raise RuntimeError("Run this smoke check inside the built Docker image with --network none.")
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as logfile:
        process = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app",
                                    "--host", "127.0.0.1", "--port", "8000"],
                                   stdout=logfile, stderr=subprocess.STDOUT)
        try:
            for attempt in range(120):
                if process.poll() is not None:
                    raise RuntimeError("The packaged API exited during startup.")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
                        health = json.load(response)
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("The packaged API did not become healthy within 60 seconds.")
            outputs = []
            for endpoint in ("/generate_with_llm", "/generate_with_rl"):
                request = urllib.request.Request("http://127.0.0.1:8000" + endpoint,
                    data=json.dumps({"prompt": "Why is the sky blue?", "max_new_tokens": 64, "seed": 42}).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=120) as response:
                    result = json.load(response)
                assert result["model_forward_calls"] > 0
                assert result["generated_text"] == result["completion"]
                outputs.append({"endpoint": endpoint, "response": result})
            print(json.dumps({"all_passed": True, "checked_utc": datetime.now(timezone.utc).isoformat(),
                              "health": health, "responses": outputs}, ensure_ascii=False))
        except Exception:
            logfile.seek(0)
            print(logfile.read(), file=sys.stderr)
            raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
