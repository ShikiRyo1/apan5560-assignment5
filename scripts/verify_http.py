"""Exercise a real HTTP server and save request/response evidence; stdlib only."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import urllib.error
import urllib.request


def verify(base_url):
    records = []

    def call(name, path, body=None, expected=200, raw=None):
        payload = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        request = urllib.request.Request(base_url.rstrip("/") + path, data=payload,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                status, content = response.status, response.read()
        except urllib.error.HTTPError as exc:
            status, content = exc.code, exc.read()
        parsed = json.loads(content)
        records.append({"name": name, "path": path, "request": body,
                        "raw_request": raw.decode() if raw is not None else None,
                        "status": status, "expected_status": expected,
                        "passed": status == expected, "response": parsed})
        assert status == expected, f"{name}: expected HTTP {expected}, got {status}: {parsed}"
        return parsed

    health = call("model startup", "/health")
    assert health["status"] == "ok" and set(health["models_loaded"]) == {"sft", "rl"}
    metadata = call("checkpoint identities", "/models")
    assert metadata["base_files_verified"] == 7
    assert metadata["policies"]["sft"]["adapter_sha256"] != metadata["policies"]["rl"]["adapter_sha256"]
    assert metadata["same_prompt_template_for_both_policies"] is True
    question = "Why is the sky blue?"
    for stage, endpoint in (("sft", "/generate_with_llm"), ("rl", "/generate_with_rl")):
        body = {"prompt": question, "max_new_tokens": 64, "seed": 42}
        output = call(f"{stage} real greedy inference", endpoint, body)
        assert output["stage"] == stage
        assert output["adapter_sha256"] == metadata["policies"][stage]["adapter_sha256"]
        assert output["generated_text"] == output["completion"]
        assert 1 <= output["completion_tokens"] == len(output["generated_token_ids"]) <= 64
        assert output["model_forward_calls"] > 0
        legacy = call(f"{stage} Module 9 aliases", endpoint,
                      {"start_word": question, "length": 64, "seed": 42})
        assert output["generated_token_ids"] == legacy["generated_token_ids"]
        sampled_body = {"prompt": question, "max_new_tokens": 24, "seed": 2026,
                        "temperature": 0.8, "do_sample": True}
        sample1 = call(f"{stage} seeded sampling", endpoint, sampled_body)
        sample2 = call(f"{stage} seeded replay", endpoint, sampled_body)
        assert sample1["generated_token_ids"] == sample2["generated_token_ids"]

    invalid = [
        ("empty prompt", {"prompt": ""}),
        ("whitespace prompt", {"prompt": " \t\n"}),
        ("non-text prompt", {"prompt": 123}),
        ("too many characters", {"prompt": "x" * 2001}),
        ("zero generation length", {"prompt": "test", "max_new_tokens": 0}),
        ("oversized generation", {"prompt": "test", "max_new_tokens": 129}),
        ("boolean length", {"prompt": "test", "length": True}),
        ("fractional length", {"prompt": "test", "length": 12.5}),
        ("duplicate prompt aliases", {"prompt": "a", "start_word": "b"}),
        ("duplicate length aliases", {"prompt": "a", "length": 1, "max_new_tokens": 1}),
        ("unknown field", {"prompt": "test", "repair_format": True}),
        ("negative seed", {"prompt": "test", "seed": -1}),
        ("boolean seed", {"prompt": "test", "seed": True}),
        ("string sampling flag", {"prompt": "test", "do_sample": "false"}),
        ("zero temperature", {"prompt": "test", "temperature": 0}),
        ("context capacity", {"prompt": "🙂" * 500, "max_new_tokens": 128}),
    ]
    for name, body in invalid:
        call(name, "/generate_with_rl", body, expected=422)
    call("NaN validation remains JSON", "/generate_with_rl", expected=422,
         raw=b'{"prompt":"test","temperature":NaN}')
    call("overflow validation remains JSON", "/generate_with_rl", expected=422,
         raw=b'{"prompt":"test","temperature":1e309}')
    call("malformed JSON", "/generate_with_rl", expected=422, raw=b'{broken')
    return {"verified_utc": datetime.now(timezone.utc).isoformat(), "base_url": base_url,
            "transport": "real HTTP requests", "checks": len(records), "all_passed": True,
            "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8013")
    parser.add_argument("--output", default="results/api_http_verification.json")
    args = parser.parse_args()
    result = verify(args.base_url)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"all_passed": True, "checks": result["checks"], "output": str(path)}))
