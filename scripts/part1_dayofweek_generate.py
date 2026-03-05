import csv
import json
import os
import time
import urllib.request
from datetime import datetime
from typing import Optional

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

def normalize(s: str) -> str:
    return " ".join((s or "").strip().lower().split())

def call_ollama_api(
    model: str,
    temperature: float,
    prompt: str,
    timeout_sec: int = 120,
    retries: int = 1,
    retry_sleep_sec: float = 1.0,
) -> str:
    """
    Calls Ollama via local HTTP API so we can set temperature even if the CLI
    does not support flags. Includes basic retry for transient errors.
    """
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": float(temperature)},
    }
    data = json.dumps(payload).encode("utf-8")

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                url, data=data, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            return (out.get("response") or "").strip()
        except Exception as e:
            last_err = e
            if attempt < retries:
                print(
                    f"[WARN] Ollama API error attempt {attempt+1}/{retries+1}: {repr(e)}. Retrying in {retry_sleep_sec}s...",
                    flush=True,
                )
                time.sleep(retry_sleep_sec)
            else:
                print("\n[ERROR] Ollama API call failed after retries.", flush=True)
                print("Model:", model, flush=True)
                print("Temperature:", temperature, flush=True)
                print("Error:", repr(e), flush=True)
                raise last_err

def main():
    # Config via environment variables
    model = os.environ.get("MODEL", "llama3.2:3b")
    out_csv = os.environ.get("OUT_CSV", r"outputs_part1\dayofweek_samples.csv")
    prompt_id = os.environ.get("PROMPT_ID", "p1_list_uniform_api")
    n = int(os.environ.get("N", "500"))

    temps_str = os.environ.get("TEMPS", "0.0,0.2,0.5,0.8,1.1,1.5,2.0")
    temperatures = [float(x.strip()) for x in temps_str.split(",") if x.strip()]

    # Progress / monitoring knobs
    print_every_n = int(os.environ.get("PRINT_EVERY_N", "25"))          # print every N samples
    heartbeat_every_sec = int(os.environ.get("HEARTBEAT_SEC", "20"))    # print heartbeat even if between checkpoints
    slow_call_warn_sec = float(os.environ.get("SLOW_CALL_WARN", "15"))  # warn if a single call takes longer than this
    timeout_sec = int(os.environ.get("OLLAMA_TIMEOUT_SEC", "120"))
    retries = int(os.environ.get("OLLAMA_RETRIES", "1"))

    prompt = (
        "Choose exactly one item from this list.\n"
        "Output only the chosen word, no punctuation, no extra text.\n"
        "List: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday"
    )

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    fieldnames = [
        "question_id",
        "letter",
        "category",
        "round_idx",
        "answer",
        "model",
        "temperature",
        "prompt_id",
        "timestamp",
        "raw_response",
        "is_valid_day",
        "call_time_sec",
    ]

    # Startup banner
    print("=== Part I.1 Day of Week Generation ===", flush=True)
    print("Working directory:", os.getcwd(), flush=True)
    print("Model:", model, flush=True)
    print("Output CSV:", out_csv, flush=True)
    print("Prompt ID:", prompt_id, flush=True)
    print("Samples per temperature:", n, flush=True)
    print("Temperatures:", temperatures, flush=True)
    print("Print every N:", print_every_n, flush=True)
    print("Heartbeat seconds:", heartbeat_every_sec, flush=True)
    print("Timeout seconds:", timeout_sec, flush=True)
    print("Retries:", retries, flush=True)
    print("======================================", flush=True)

    rows_written = 0
    overall_start = time.time()
    last_heartbeat = time.time()

    # Stats for timing
    recent_times = []  # store last ~100 call times

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for t in temperatures:
            print(f"\n--- Temperature {t} starting ({n} samples) ---", flush=True)

            temp_start = time.time()
            valid_count = 0

            for i in range(n):
                call_start = time.time()
                raw = call_ollama_api(
                    model=model,
                    temperature=t,
                    prompt=prompt,
                    timeout_sec=timeout_sec,
                    retries=retries,
                    retry_sleep_sec=1.0,
                )
                call_time = time.time() - call_start

                if call_time >= slow_call_warn_sec:
                    print(
                        f"[WARN] Slow call: temp={t} idx={i} call_time_sec={call_time:.1f}",
                        flush=True,
                    )

                # Maintain rolling timing stats
                recent_times.append(call_time)
                if len(recent_times) > 100:
                    recent_times.pop(0)

                first_line = raw.splitlines()[0] if raw else ""
                ans = normalize(first_line)
                is_valid = 1 if ans in DAYS else 0
                valid_count += is_valid

                writer.writerow(
                    {
                        "question_id": "day_of_week",
                        "letter": "",
                        "category": "Name a day of the week",
                        "round_idx": i,
                        "answer": ans,
                        "model": model,
                        "temperature": t,
                        "prompt_id": prompt_id,
                        "timestamp": datetime.utcnow().isoformat(),
                        "raw_response": raw,
                        "is_valid_day": is_valid,
                        "call_time_sec": round(call_time, 4),
                    }
                )
                rows_written += 1

                # Heartbeat print, time based
                now = time.time()
                if now - last_heartbeat >= heartbeat_every_sec:
                    elapsed = now - overall_start
                    avg_time = sum(recent_times) / len(recent_times) if recent_times else 0.0
                    print(
                        f"[HEARTBEAT] total_rows={rows_written} elapsed_sec={int(elapsed)} avg_call_sec={avg_time:.2f} last_call_sec={call_time:.2f}",
                        flush=True,
                    )
                    last_heartbeat = now

                # Regular progress print, count based
                if (i + 1) % print_every_n == 0 or (i + 1) == n:
                    elapsed_temp = time.time() - temp_start
                    avg_time = sum(recent_times) / len(recent_times) if recent_times else 0.0
                    valid_rate_so_far = valid_count / (i + 1)
                    print(
                        f"temp={t} {i+1}/{n} valid_rate={valid_rate_so_far:.3f} "
                        f"temp_elapsed_sec={int(elapsed_temp)} avg_call_sec={avg_time:.2f} last_call_sec={call_time:.2f}",
                        flush=True,
                    )

            # End of temperature summary
            temp_elapsed = time.time() - temp_start
            print(
                f"--- Temperature {t} done: valid_rate={valid_count/n:.3f} temp_elapsed_sec={int(temp_elapsed)} ---",
                flush=True,
            )

    total_elapsed = time.time() - overall_start
    print("\nDone.", flush=True)
    print("Wrote:", out_csv, flush=True)
    print("Total rows:", rows_written, flush=True)
    print("Total elapsed seconds:", int(total_elapsed), flush=True)

if __name__ == "__main__":
    main()