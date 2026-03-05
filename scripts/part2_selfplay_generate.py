import csv
import json
import os
import time
import urllib.request
from datetime import datetime
from typing import Optional

import pandas as pd

def normalize(s: str) -> str:
    return " ".join((s or "").strip().lower().split())

def call_ollama_api(model: str, temperature: float, top_k: int, prompt: str, timeout_sec: int = 120, retries: int = 1) -> str:
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": float(temperature), "top_k": int(top_k)},
    }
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

def make_prompt(letter: str, category: str, prompt_variant: str) -> str:
    if prompt_variant == "strict":
        return (
            "You are playing Scattergories.\n"
            f"Letter: {letter}\n"
            f"Category: {category}\n"
            "Rules:\n"
            "1) Answer must start with the letter.\n"
            "2) Answer must match the category.\n"
            "3) Output only the answer text.\n"
            "4) No explanation.\n"
            "If unsure output exactly: UNKNOWN"
        )
    else:
        return (
            f"Letter: {letter}\n"
            f"Category: {category}\n"
            "Give one valid answer starting with the letter. Output only the answer."
        )

def main():
    model = os.environ.get("MODEL", "llama3.2:3b")
    player = os.environ.get("PLAYER", "player1")
    temperature = float(os.environ.get("TEMP", "0.8"))
    top_k = int(os.environ.get("TOP_K", "40"))
    rounds = int(os.environ.get("ROUNDS", "50"))
    prompt_variant = os.environ.get("PROMPT_VARIANT", "strict")

    timeout_sec = int(os.environ.get("OLLAMA_TIMEOUT_SEC", "120"))
    retries = int(os.environ.get("OLLAMA_RETRIES", "1"))
    heartbeat_sec = int(os.environ.get("HEARTBEAT_SEC", "20"))

    qpath = r"assets\assignment3\scattergories_questions.csv"
    out_csv = os.environ.get(
        "OUT_CSV",
        fr"outputs_part2\answers_{model.replace(':','_')}_{player}_temp_{temperature}_topk_{top_k}_{prompt_variant}.csv",
    )

    print("=== Part II Self play generation ===", flush=True)
    print("Repo root:", os.getcwd(), flush=True)
    print("Question bank:", qpath, flush=True)
    print("Model:", model, flush=True)
    print("Player:", player, flush=True)
    print("Temperature:", temperature, flush=True)
    print("top_k:", top_k, flush=True)
    print("Rounds:", rounds, flush=True)
    print("Prompt variant:", prompt_variant, flush=True)
    print("Output:", out_csv, flush=True)

    dfq = pd.read_csv(qpath)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    fieldnames = [
        "question_id","letter","category","round_idx","answer",
        "model","player","temperature","top_k","prompt_variant","timestamp","raw_response",
    ]

    overall_start = time.time()
    last_heartbeat = time.time()
    total_rows = 0

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for qi, row in dfq.iterrows():
            qid = row["question_id"]
            letter = str(row["letter"])
            category = str(row["category"])
            prompt = make_prompt(letter, category, prompt_variant)

            print(f"\nQuestion {qi+1}/{len(dfq)} qid={qid} letter={letter} category={category}", flush=True)

            for r in range(rounds):
                raw = call_ollama_api(model, temperature, top_k, prompt, timeout_sec, retries)
                first = raw.splitlines()[0] if raw else ""
                ans = normalize(first)

                w.writerow({
                    "question_id": qid,
                    "letter": letter,
                    "category": category,
                    "round_idx": r,
                    "answer": ans,
                    "model": model,
                    "player": player,
                    "temperature": temperature,
                    "top_k": top_k,
                    "prompt_variant": prompt_variant,
                    "timestamp": datetime.utcnow().isoformat(),
                    "raw_response": raw,
                })

                total_rows += 1
                now = time.time()
                if now - last_heartbeat >= heartbeat_sec:
                    print(f"[HEARTBEAT] rows={total_rows} elapsed_sec={int(now-overall_start)}", flush=True)
                    last_heartbeat = now

                if (r + 1) % 10 == 0 or (r + 1) == rounds:
                    print(f"round {r+1}/{rounds}", flush=True)

    print("\nDone self play generation", flush=True)
    print("Wrote:", out_csv, flush=True)

if __name__ == "__main__":
    main()