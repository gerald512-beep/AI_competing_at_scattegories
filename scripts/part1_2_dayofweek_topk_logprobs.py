import csv
import json
import os
import time
import urllib.request
from datetime import datetime
from typing import Any, Dict, Optional, List

API_BASE = "http://localhost:11434"
GENERATE_URL = f"{API_BASE}/api/generate"
TAGS_URL = f"{API_BASE}/api/tags"

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

def normalize(s: str) -> str:
    return " ".join((s or "").strip().lower().split())

def http_json(method: str, url: str, payload: Optional[Dict[str, Any]] = None, timeout_sec: int = 60) -> Dict[str, Any]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))

def call_generate(
    model: str,
    prompt: str,
    temperature: float,
    top_k: int,
    want_logprobs: bool,
    timeout_sec: int,
    retries: int,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "top_k": int(top_k),
        },
    }

    if want_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 10

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            return http_json("POST", GENERATE_URL, payload=payload, timeout_sec=timeout_sec)
        except Exception as e:
            last_err = e
            if attempt < retries:
                print(f"[WARN] generate error attempt {attempt+1}/{retries+1}: {repr(e)}", flush=True)
                time.sleep(1.0)
            else:
                print("[ERROR] generate failed after retries", flush=True)
                print("model:", model, "temp:", temperature, "top_k:", top_k, "want_logprobs:", want_logprobs, flush=True)
                raise last_err

def main():
    model = os.environ.get("MODEL", "llama3.2:3b")
    n = int(os.environ.get("N", "500"))
    temps_str = os.environ.get("TEMPS", "0.0,0.2,0.5,0.8,1.1,1.5,2.0")
    temperatures = [float(x.strip()) for x in temps_str.split(",") if x.strip()]
    topk_str = os.environ.get("TOPKS", "7,10,20,40,100")
    topks = [int(x.strip()) for x in topk_str.split(",") if x.strip()]

    out_dir = os.environ.get("OUT_DIR", r"outputs_part1")
    os.makedirs(out_dir, exist_ok=True)

    timeout_sec = int(os.environ.get("OLLAMA_TIMEOUT_SEC", "120"))
    retries = int(os.environ.get("OLLAMA_RETRIES", "1"))
    print_every_n = int(os.environ.get("PRINT_EVERY_N", "25"))
    heartbeat_sec = int(os.environ.get("HEARTBEAT_SEC", "20"))

    prompt = (
        "Choose exactly one item from this list.\n"
        "Output only the chosen word, no punctuation, no extra text.\n"
        "List: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday"
    )

    print("=== Part I.2 Day of week, top k and logprobs attempt ===", flush=True)
    print("Repo root:", os.getcwd(), flush=True)
    print("API:", GENERATE_URL, flush=True)
    print("Model:", model, flush=True)
    print("N:", n, flush=True)
    print("Temperatures:", temperatures, flush=True)
    print("top k:", topks, flush=True)
    print("Output dir:", out_dir, flush=True)

    try:
        tags = http_json("GET", TAGS_URL, timeout_sec=30)
        models_visible = [m.get("name") for m in (tags.get("models") or [])]
        print("Models visible to server sample:", models_visible[:10], flush=True)
        if model not in models_visible:
            print("[WARN] model not visible to server, run ollama pull on this node", flush=True)
    except Exception as e:
        print("[WARN] could not read /api/tags", repr(e), flush=True)

    overall_start = time.time()
    last_heartbeat = time.time()
    total_rows = 0
    logprobs_enabled = True

    for top_k in topks:
        if top_k < 7:
            print(f"[WARN] skipping top_k={top_k} because it can block days", flush=True)
            continue

        for t in temperatures:
            out_csv = os.path.join(out_dir, f"dayofweek_topk_{top_k}_temp_{t}.csv")
            print(f"\nStarting top_k={top_k} temp={t} writing {out_csv}", flush=True)

            fieldnames = [
                "question_id","letter","category","round_idx","answer",
                "model","temperature","top_k","timestamp","raw_response",
                "is_valid_day","logprobs_available","logprobs_json",
            ]

            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()

                for i in range(n):
                    want_logprobs = logprobs_enabled
                    try:
                        resp = call_generate(model, prompt, t, top_k, want_logprobs, timeout_sec, retries)
                    except Exception:
                        if want_logprobs:
                            print("[WARN] logprobs request failed, disabling logprobs for rest of run", flush=True)
                            logprobs_enabled = False
                            resp = call_generate(model, prompt, t, top_k, False, timeout_sec, retries)
                        else:
                            raise

                    raw = (resp.get("response") or "").strip()
                    first_line = raw.splitlines()[0] if raw else ""
                    ans = normalize(first_line)
                    is_valid = 1 if ans in DAYS else 0

                    lp = resp.get("logprobs")
                    logprobs_available = 1 if lp is not None else 0

                    w.writerow({
                        "question_id": "day_of_week",
                        "letter": "",
                        "category": "Name a day of the week",
                        "round_idx": i,
                        "answer": ans,
                        "model": model,
                        "temperature": t,
                        "top_k": top_k,
                        "timestamp": datetime.utcnow().isoformat(),
                        "raw_response": raw,
                        "is_valid_day": is_valid,
                        "logprobs_available": logprobs_available,
                        "logprobs_json": json.dumps(lp) if lp is not None else "",
                    })

                    total_rows += 1
                    now = time.time()

                    if now - last_heartbeat >= heartbeat_sec:
                        elapsed = int(now - overall_start)
                        print(f"[HEARTBEAT] rows={total_rows} elapsed_sec={elapsed} logprobs_enabled={logprobs_enabled}", flush=True)
                        last_heartbeat = now

                    if (i + 1) % print_every_n == 0 or (i + 1) == n:
                        print(f"top_k={top_k} temp={t} progress {i+1}/{n}", flush=True)

            print(f"Finished top_k={top_k} temp={t}", flush=True)

    print("\nDone Part I.2", flush=True)
    print("If logprobs_available stays 0, document that Ollama did not expose logprobs in your environment.", flush=True)

if __name__ == "__main__":
    main()