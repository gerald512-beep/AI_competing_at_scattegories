import asyncio
import csv
import json
import os
import time
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, Set

import pandas as pd
import aiohttp

API_URL = "http://localhost:11434/api/generate"

def normalize(s: str) -> str:
    return " ".join((s or "").strip().lower().split())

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
    return (
        f"Letter: {letter}\n"
        f"Category: {category}\n"
        "Give one valid answer starting with the letter. Output only the answer."
    )

async def ollama_generate(
    session: aiohttp.ClientSession,
    model: str,
    temperature: float,
    top_k: int,
    num_predict: int,
    keep_alive: str,
    prompt: str,
    timeout_sec: int,
    retries: int,
) -> str:
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": float(temperature),
            "top_k": int(top_k),
            "num_predict": int(num_predict),
        },
    }

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            async with session.post(API_URL, json=payload, timeout=timeout_sec) as resp:
                text = await resp.text()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} {text}")
                data = json.loads(text)
                return (data.get("response") or "").strip()
        except Exception as e:
            last_err = e
            if attempt < retries:
                await asyncio.sleep(0.5)
            else:
                raise last_err

def load_done_pairs_if_resume(out_csv: str) -> Set[Tuple[str, int]]:
    done: Set[Tuple[str, int]] = set()
    if not os.path.exists(out_csv):
        return done
    try:
        df = pd.read_csv(out_csv)
        if "question_id" in df.columns and "round_idx" in df.columns:
            for qid, r in zip(df["question_id"].astype(str), df["round_idx"].astype(int)):
                done.add((qid, int(r)))
    except Exception:
        return done
    return done

async def worker_task(
    sem: asyncio.Semaphore,
    session: aiohttp.ClientSession,
    model: str,
    temperature: float,
    top_k: int,
    num_predict: int,
    keep_alive: str,
    timeout_sec: int,
    retries: int,
    qid: str,
    letter: str,
    category: str,
    round_idx: int,
    prompt_variant: str,
) -> Dict[str, Any]:
    prompt = make_prompt(letter, category, prompt_variant)
    async with sem:
        t0 = time.time()
        raw = await ollama_generate(
            session=session,
            model=model,
            temperature=temperature,
            top_k=top_k,
            num_predict=num_predict,
            keep_alive=keep_alive,
            prompt=prompt,
            timeout_sec=timeout_sec,
            retries=retries,
        )
        dt = time.time() - t0

    first_line = raw.splitlines()[0] if raw else ""
    ans = normalize(first_line)

    return {
        "question_id": qid,
        "letter": letter,
        "category": category,
        "round_idx": round_idx,
        "answer": ans,
        "model": model,
        "temperature": temperature,
        "top_k": top_k,
        "num_predict": num_predict,
        "prompt_variant": prompt_variant,
        "timestamp": datetime.utcnow().isoformat(),
        "raw_response": raw,
        "call_time_sec": round(dt, 4),
    }

async def main_async():
    model = os.environ.get("MODEL", "llama3.2:3b")
    player = os.environ.get("PLAYER", "player1")
    temperature = float(os.environ.get("TEMP", "0.8"))
    top_k = int(os.environ.get("TOP_K", "40"))
    num_predict = int(os.environ.get("NUM_PREDICT", "12"))
    rounds = int(os.environ.get("ROUNDS", "50"))
    prompt_variant = os.environ.get("PROMPT_VARIANT", "strict")

    workers = int(os.environ.get("WORKERS", "12"))
    timeout_sec = int(os.environ.get("OLLAMA_TIMEOUT_SEC", "120"))
    retries = int(os.environ.get("OLLAMA_RETRIES", "1"))
    keep_alive = os.environ.get("KEEP_ALIVE", "10m")

    heartbeat_sec = int(os.environ.get("HEARTBEAT_SEC", "10"))
    qpath = r"assets\assignment3\scattergories_questions.csv"

    out_csv = os.environ.get(
        "OUT_CSV",
        fr"outputs_part2\answers_{model.replace(':','_')}_{player}_temp_{temperature}_topk_{top_k}_np_{num_predict}_{prompt_variant}.csv",
    )

    resume = os.environ.get("RESUME", "0") == "1"

    print("=== Part II Self play generation async ===", flush=True)
    print("Repo root:", os.getcwd(), flush=True)
    print("Question bank:", qpath, flush=True)
    print("Model:", model, flush=True)
    print("Player:", player, flush=True)
    print("Temperature:", temperature, flush=True)
    print("top_k:", top_k, flush=True)
    print("num_predict:", num_predict, flush=True)
    print("Rounds:", rounds, flush=True)
    print("Prompt variant:", prompt_variant, flush=True)
    print("Workers:", workers, flush=True)
    print("Keep alive:", keep_alive, flush=True)
    print("Output:", out_csv, flush=True)
    print("Resume:", resume, flush=True)
    print("API:", API_URL, flush=True)

    dfq = pd.read_csv(qpath)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    done_pairs: Set[Tuple[str, int]] = set()
    if resume:
        done_pairs = load_done_pairs_if_resume(out_csv)
        print("Resume loaded, already have rows:", len(done_pairs), flush=True)

    fieldnames = [
        "question_id",
        "letter",
        "category",
        "round_idx",
        "answer",
        "model",
        "temperature",
        "top_k",
        "num_predict",
        "prompt_variant",
        "player",
        "timestamp",
        "raw_response",
        "call_time_sec",
    ]

    file_exists = os.path.exists(out_csv)
    out_f = open(out_csv, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    if not file_exists:
        writer.writeheader()

    sem = asyncio.Semaphore(workers)

    overall_start = time.time()
    last_heartbeat = time.time()
    completed = 0
    scheduled = 0

    connector = aiohttp.TCPConnector(limit=workers)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = []

        for _, row in dfq.iterrows():
            qid = str(row["question_id"])
            letter = str(row["letter"])
            category = str(row["category"])
            for r in range(rounds):
                if resume and (qid, r) in done_pairs:
                    continue
                scheduled += 1
                tasks.append(
                    asyncio.create_task(
                        worker_task(
                            sem=sem,
                            session=session,
                            model=model,
                            temperature=temperature,
                            top_k=top_k,
                            num_predict=num_predict,
                            keep_alive=keep_alive,
                            timeout_sec=timeout_sec,
                            retries=retries,
                            qid=qid,
                            letter=letter,
                            category=category,
                            round_idx=r,
                            prompt_variant=prompt_variant,
                        )
                    )
                )

        total = len(tasks)
        print("Total tasks scheduled:", total, flush=True)

        for fut in asyncio.as_completed(tasks):
            row_out = await fut
            row_out["player"] = player
            writer.writerow(row_out)
            completed += 1

            now = time.time()
            if now - last_heartbeat >= heartbeat_sec:
                elapsed = int(now - overall_start)
                rate = completed / max(1, (now - overall_start))
                print(f"[HEARTBEAT] completed={completed}/{total} elapsed_sec={elapsed} rows_per_sec={rate:.2f}", flush=True)
                last_heartbeat = now

            if completed % 50 == 0 or completed == total:
                out_f.flush()
                print(f"Progress saved: {completed}/{total}", flush=True)

    out_f.flush()
    out_f.close()

    total_elapsed = int(time.time() - overall_start)
    print("Done.", flush=True)
    print("Wrote:", out_csv, flush=True)
    print("Elapsed seconds:", total_elapsed, flush=True)

def main():
    asyncio.run(main_async())

if __name__ == "__main__":
    main()