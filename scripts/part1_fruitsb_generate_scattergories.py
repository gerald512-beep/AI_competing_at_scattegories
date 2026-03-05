import csv
import json
import os
import time
import urllib.request
from datetime import datetime
from typing import Optional

def normalize(s: str) -> str:
    return " ".join((s or "").strip().lower().split())

def call_ollama_api(model: str, temperature: float, prompt: str, timeout_sec: int = 120, retries: int = 1) -> str:
    url = "http://localhost:11434/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": float(temperature)}}
    data = json.dumps(payload).encode("utf-8")

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            return (out.get("response") or "").strip()
        except Exception as e:
            last_err = e
            if attempt < retries:
                print(f"[WARN] api error attempt {attempt+1}/{retries+1} {repr(e)}", flush=True)
                time.sleep(1.0)
            else:
                raise last_err

def main():
    model = os.environ.get("MODEL", "llama3.2:3b")
    out_csv = os.environ.get("OUT_CSV", r"outputs_part1\fruitsb_scattergories.csv")
    n = int(os.environ.get("N", "500"))
    temps_str = os.environ.get("TEMPS", "0.0,0.2,0.5,0.8,1.1,1.5,2.0")
    temperatures = [float(x.strip()) for x in temps_str.split(",") if x.strip()]

    print_every_n = int(os.environ.get("PRINT_EVERY_N", "25"))
    heartbeat_sec = int(os.environ.get("HEARTBEAT_SEC", "20"))
    timeout_sec = int(os.environ.get("OLLAMA_TIMEOUT_SEC", "120"))
    retries = int(os.environ.get("OLLAMA_RETRIES", "1"))

    prompt = (
        "You are playing Scattergories.\n"
        "Letter: B\n"
        "Category: Fruits that start with B\n"
        "Rules: answer must be a real fruit and must start with B.\n"
        "Output only the answer text, no explanation.\n"
        "If you cannot think of a valid fruit, output exactly: UNKNOWN"
    )

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    fieldnames = ["question_id","letter","category","round_idx","answer","model","temperature","prompt_id","timestamp","raw_response"]
    print("=== Part I.3 Fruits B generation scattergories ===", flush=True)
    print("Output:", out_csv, flush=True)
    print("Model:", model, flush=True)
    print("Temperatures:", temperatures, flush=True)

    overall_start = time.time()
    last_heartbeat = time.time()
    total_rows = 0

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for t in temperatures:
            print(f"\nStarting temp {t}", flush=True)
            for i in range(n):
                raw = call_ollama_api(model, t, prompt, timeout_sec, retries)
                first = raw.splitlines()[0] if raw else ""
                ans = normalize(first)

                w.writerow({
                    "question_id": "fruits_b",
                    "letter": "b",
                    "category": "Fruits that start with b",
                    "round_idx": i,
                    "answer": ans,
                    "model": model,
                    "temperature": t,
                    "prompt_id": "scattergories",
                    "timestamp": datetime.utcnow().isoformat(),
                    "raw_response": raw,
                })

                total_rows += 1
                now = time.time()
                if now - last_heartbeat >= heartbeat_sec:
                    print(f"[HEARTBEAT] rows={total_rows} elapsed_sec={int(now-overall_start)}", flush=True)
                    last_heartbeat = now

                if (i + 1) % print_every_n == 0 or (i + 1) == n:
                    print(f"temp={t} progress {i+1}/{n}", flush=True)

            print(f"Finished temp {t}", flush=True)

    print("Done fruits scattergories", flush=True)

if __name__ == "__main__":
    main()