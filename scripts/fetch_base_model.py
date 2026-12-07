"""Download a fixed public GPT-2 snapshot and verify every byte before use."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def fetch(manifest_path, output):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, expected in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError("The model manifest must contain plain filenames.")
        target = output / name
        if target.exists() and target.stat().st_size == expected["bytes"] and digest(target) == expected["sha256"]:
            print(f"VERIFIED existing {name}", flush=True)
            continue
        url = f"https://huggingface.co/{manifest['repository']}/resolve/{manifest['revision']}/{name}"
        temporary = output / (name + ".part")
        for attempt in range(1, 4):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "APAN5560-Assignment5/5.0"})
                with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as destination:
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        destination.write(block)
                if temporary.stat().st_size != expected["bytes"] or digest(temporary) != expected["sha256"]:
                    raise RuntimeError(f"Integrity check failed for {name}")
                temporary.replace(target)
                print(f"VERIFIED downloaded {name}: {expected['sha256']}", flush=True)
                break
            except Exception:
                temporary.unlink(missing_ok=True)
                if attempt == 3:
                    raise
                print(f"Retry {attempt}/3 for {name}", flush=True)
                time.sleep(attempt * 2)
    (output / "verified_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="base_model_manifest.json")
    parser.add_argument("--output", default="models/gpt2")
    args = parser.parse_args()
    fetch(args.manifest, args.output)
