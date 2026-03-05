#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
REQUIRED_COLUMNS = ["question_id", "letter", "category", "round_idx", "answer"]
TOKEN_LIMIT_ERROR_SNIPPETS = (
    "max_tokens or model output limit was reached",
    "try again with higher max_tokens",
)


def safe_print(*args: Any, **kwargs: Any) -> None:
    try:
        print(*args, **kwargs)
    except OSError:
        # Avoid crashing if the parent process closes stdout/stderr during long runs.
        pass


def is_token_limit_error(body: str) -> bool:
    text = str(body or "").lower()
    return any(snippet in text for snippet in TOKEN_LIMIT_ERROR_SNIPPETS)


def load_dotenv_if_present(dotenv_path: Path = Path(".env")) -> None:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=dotenv_path, override=False)
    except Exception:
        pass

    if os.getenv("OPENAI_API_KEY"):
        return
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value and value[0] in ("'", '"') and value[-1] == value[0]:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def normalize_answer(text: str) -> str:
    cleaned = str(text or "").strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", cleaned)
    return cleaned


def first_alnum(text: str) -> str:
    for ch in text:
        if ch.isalnum():
            return ch.lower()
    return ""


@dataclass
class AnswerRow:
    source_file: str
    player_id: str
    question_id: str
    letter: str
    category: str
    round_idx: str
    answer_raw: str
    answer_norm: str


class JudgeCache:
    def __init__(self, path: Path, debug: bool = False):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.calls = 0
        self.debug = debug
        self.data: dict[str, bool] = {}

        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data = {str(k): bool(v) for k, v in loaded.items()}
                else:
                    safe_print(f"[WARN] cache file is not a JSON object: {self.path}")
            except json.JSONDecodeError:
                safe_print(f"[WARN] cache file is malformed JSON, starting fresh: {self.path}")

    def _key(self, letter: str, category: str, answer_norm: str) -> str:
        return json.dumps([letter.lower(), category.lower(), answer_norm], ensure_ascii=True)

    def get(self, letter: str, category: str, answer_norm: str) -> Optional[bool]:
        key = self._key(letter, category, answer_norm)
        if key in self.data:
            self.hits += 1
            return bool(self.data[key])
        return None

    def put(self, letter: str, category: str, answer_norm: str, value: bool) -> None:
        key = self._key(letter, category, answer_norm)
        self.data[key] = bool(value)

    def save(self) -> None:
        tmp_path = self.path.with_name(f"{self.path.name}.tmp")
        tmp_path.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")
        tmp_path.replace(self.path)


class HTTPStatusError(Exception):
    def __init__(self, status_code: int, body: str):
        self.status_code = int(status_code)
        self.body = body
        super().__init__(f"HTTP {self.status_code}: {body[:300]}")


class OpenAIJudge:
    def __init__(
        self,
        model: str,
        cache: JudgeCache,
        max_completion_tokens: int,
        retry_max_completion_tokens: int,
        timeout_s: int,
        retries: int,
        backoff_s: float,
        debug: bool,
        omit_temperature: bool,
    ):
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set.")

        self.model = model
        self.cache = cache
        self.max_completion_tokens = int(max_completion_tokens)
        self.retry_max_completion_tokens = int(retry_max_completion_tokens)
        self.timeout_s = int(timeout_s)
        self.retries = int(retries)
        self.backoff_s = float(backoff_s)
        self.debug = bool(debug)
        self.omit_temperature = bool(omit_temperature)

    def _precheck(self, letter: str, answer_norm: str) -> Optional[bool]:
        if not answer_norm:
            return False
        if answer_norm == "unknown":
            return False

        l = first_alnum(letter.strip().lower())
        a0 = first_alnum(answer_norm)
        if l and a0 and a0 != l:
            return False
        return None

    def _build_payload(self, letter: str, category: str, answer_norm: str, token_limit: int) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Judge Scattergories-style answers. Reply with exactly one token: yes or no.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Letter: {letter}\n"
                        f"Category: {category}\n"
                        f"Answer: {answer_norm}\n"
                        "Is this answer valid? Reply yes or no."
                    ),
                },
            ],
            "max_completion_tokens": int(token_limit),
        }
        if not self.omit_temperature:
            payload["temperature"] = 1
        return payload

    def _openai_call(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            OPENAI_CHAT_URL,
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
            return json.loads(raw)
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                body = "<unable to read body>"

            if e.code == 400:
                if is_token_limit_error(body):
                    if self.debug:
                        safe_print("[DEBUG] token-limit HTTP 400 (will be retried)", flush=True)
                else:
                    safe_print(f"[HTTP 400] {body[:4000]}", flush=True)
            elif self.debug:
                safe_print(f"[HTTP {e.code}] {body[:4000]}", flush=True)

            raise HTTPStatusError(e.code, body)

    def _extract_content_and_finish_reason(self, data: dict[str, Any]) -> tuple[str, str]:
        choice = (data.get("choices") or [{}])[0]
        finish_reason = str(choice.get("finish_reason") or "")
        msg = choice.get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip().lower(), finish_reason
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            return " ".join(parts).strip().lower(), finish_reason
        return "", finish_reason

    def _parse_yes_no(self, content: str) -> Optional[bool]:
        text = (content or "").strip().lower()
        if not text:
            return None
        if text.startswith("yes") or text == "y":
            return True
        if text.startswith("no") or text == "n":
            return False
        return None

    def _judge_with_limit(self, letter: str, category: str, answer_norm: str, token_limit: int) -> tuple[str, Optional[bool]]:
        for attempt in range(self.retries + 1):
            self.cache.calls += 1
            try:
                payload = self._build_payload(letter, category, answer_norm, token_limit)
                data = self._openai_call(payload)
                content, finish_reason = self._extract_content_and_finish_reason(data)

                if not content:
                    if self.debug:
                        safe_print(
                            f"[DEBUG] empty content finish_reason={finish_reason!r} token_limit={token_limit}",
                            flush=True,
                        )
                    if finish_reason == "length":
                        return "blank_length", None
                    return "blank", None

                verdict = self._parse_yes_no(content)
                if verdict is None:
                    if self.debug:
                        safe_print(f"[DEBUG] malformed judge output: {content[:200]!r}", flush=True)
                    return "malformed", None
                return "ok", verdict
            except (HTTPStatusError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                if isinstance(e, HTTPStatusError) and e.status_code == 400 and is_token_limit_error(e.body):
                    if self.debug:
                        safe_print(
                            f"[DEBUG] token-limit HTTP 400 detected, token_limit={token_limit}",
                            flush=True,
                        )
                    return "blank_length", None
                if self.debug:
                    safe_print(f"[DEBUG] judge call failure attempt={attempt+1}: {repr(e)}", flush=True)
                if attempt < self.retries:
                    sleep_s = self.backoff_s * (2 ** attempt)
                    time.sleep(sleep_s)
                    continue
                return "error", None
        return "error", None

    def is_valid(self, letter: str, category: str, answer_norm: str) -> tuple[bool, int]:
        pre = self._precheck(letter, answer_norm)
        if pre is not None:
            return bool(pre), 0

        cached = self.cache.get(letter, category, answer_norm)
        if cached is not None:
            return bool(cached), 0

        status, verdict = self._judge_with_limit(letter, category, answer_norm, self.max_completion_tokens)
        if status == "ok" and verdict is not None:
            self.cache.put(letter, category, answer_norm, bool(verdict))
            return bool(verdict), 0

        if status == "blank_length" and self.retry_max_completion_tokens > self.max_completion_tokens:
            if self.debug:
                safe_print(
                    f"[DEBUG] retrying with larger max_completion_tokens={self.retry_max_completion_tokens}",
                    flush=True,
                )
            status2, verdict2 = self._judge_with_limit(
                letter, category, answer_norm, self.retry_max_completion_tokens
            )
            if status2 == "ok" and verdict2 is not None:
                self.cache.put(letter, category, answer_norm, bool(verdict2))
                return bool(verdict2), 0
            return False, 1

        return False, 1


def load_answers(paths: list[str]) -> list[AnswerRow]:
    rows: list[AnswerRow] = []
    for path in paths:
        p = Path(path)
        player_id = p.stem
        with p.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{path} missing required columns: {missing}")
            for row in reader:
                raw_answer = str(row.get("answer", ""))
                rows.append(
                    AnswerRow(
                        source_file=str(p),
                        player_id=player_id,
                        question_id=str(row.get("question_id", "")),
                        letter=str(row.get("letter", "")),
                        category=str(row.get("category", "")),
                        round_idx=str(row.get("round_idx", "")),
                        answer_raw=raw_answer,
                        answer_norm=normalize_answer(raw_answer),
                    )
                )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def compute_collisions_and_scores(rows: list[dict[str, Any]]) -> None:
    groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        if int(row["valid"]) == 1:
            key = (str(row["question_id"]), str(row["round_idx"]), str(row["answer_norm"]))
            groups[key].append(idx)

    for row in rows:
        row["collision"] = 0
        row["score"] = 0

    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        source_files = {str(rows[i]["source_file"]) for i in idxs}
        if len(source_files) < 2:
            continue
        for i in idxs:
            rows[i]["collision"] = 1

    for row in rows:
        row["score"] = 1 if int(row["valid"]) == 1 and int(row["collision"]) == 0 else 0


def summarize_scores(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_player: dict[str, dict[str, Any]] = {}
    for row in rows:
        pid = str(row["player_id"])
        if pid not in by_player:
            by_player[pid] = {
                "player_id": pid,
                "total_rows": 0,
                "valid_rows": 0,
                "blank_rows": 0,
                "collision_rows": 0,
                "score_sum": 0,
            }
        s = by_player[pid]
        s["total_rows"] += 1
        s["valid_rows"] += int(row["valid"])
        s["blank_rows"] += int(row["judge_blank"])
        s["collision_rows"] += int(row["collision"])
        s["score_sum"] += int(row["score"])

    out: list[dict[str, Any]] = []
    for pid in sorted(by_player):
        s = by_player[pid]
        total = max(1, int(s["total_rows"]))
        out.append(
            {
                "player_id": s["player_id"],
                "total_rows": s["total_rows"],
                "valid_rows": s["valid_rows"],
                "blank_rows": s["blank_rows"],
                "collision_rows": s["collision_rows"],
                "score_sum": s["score_sum"],
                "valid_rate": f"{s['valid_rows'] / total:.6f}",
                "blank_rate": f"{s['blank_rows'] / total:.6f}",
                "collision_rate": f"{s['collision_rows'] / total:.6f}",
                "score_rate": f"{s['score_sum'] / total:.6f}",
            }
        )

    total_rows = len(rows)
    valid_rows = sum(int(r["valid"]) for r in rows)
    blank_rows = sum(int(r["judge_blank"]) for r in rows)
    collision_rows = sum(int(r["collision"]) for r in rows)
    score_sum = sum(int(r["score"]) for r in rows)
    denom = max(1, total_rows)
    out.append(
        {
            "player_id": "__overall__",
            "total_rows": total_rows,
            "valid_rows": valid_rows,
            "blank_rows": blank_rows,
            "collision_rows": collision_rows,
            "score_sum": score_sum,
            "valid_rate": f"{valid_rows / denom:.6f}",
            "blank_rate": f"{blank_rows / denom:.6f}",
            "collision_rate": f"{collision_rows / denom:.6f}",
            "score_rate": f"{score_sum / denom:.6f}",
        }
    )
    return out


def build_analysis_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    overall: dict[str, dict[str, int]] = {}
    per_q: dict[tuple[str, str], dict[str, int]] = {}

    for row in rows:
        pid = str(row["player_id"])
        qid = str(row["question_id"])
        valid = int(row["valid"])
        score = int(row["score"])

        if pid not in overall:
            overall[pid] = {"rows": 0, "valid_sum": 0, "score_sum": 0}
        overall[pid]["rows"] += 1
        overall[pid]["valid_sum"] += valid
        overall[pid]["score_sum"] += score

        key = (pid, qid)
        if key not in per_q:
            per_q[key] = {"rows": 0, "valid_sum": 0, "score_sum": 0}
        per_q[key]["rows"] += 1
        per_q[key]["valid_sum"] += valid
        per_q[key]["score_sum"] += score

    out: list[dict[str, Any]] = []
    for pid, qid in sorted(per_q.keys()):
        q = per_q[(pid, qid)]
        o = overall[pid]
        q_rows = max(1, int(q["rows"]))
        o_rows = max(1, int(o["rows"]))
        out.append(
            {
                "player_id": pid,
                "question_id": qid,
                "rows": q["rows"],
                "valid_rate_per_q": f"{q['valid_sum'] / q_rows:.6f}",
                "avg_score_per_q": f"{q['score_sum'] / q_rows:.6f}",
                "valid_rate_overall": f"{o['valid_sum'] / o_rows:.6f}",
                "avg_score_overall": f"{o['score_sum'] / o_rows:.6f}",
            }
        )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge Scattergories answers with OpenAI Chat Completions.")
    parser.add_argument("inputs", nargs="+", help="Input answer CSV files.")
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_JUDGE_MODEL") or os.getenv("OPENAI_MODEL") or "o4-mini",
        help="Model name for Chat Completions.",
    )
    parser.add_argument("--cache", default=".judge_cache_llama_selfplay.json", help="JSON cache path.")
    parser.add_argument(
        "--details",
        default="outputs_judged/judged_rows_llama3.2_selfplay.csv",
        help="Per-row judged output CSV.",
    )
    parser.add_argument(
        "--out",
        default="outputs_judged/scores_llama3.2_selfplay.csv",
        help="Summary score output CSV.",
    )
    parser.add_argument(
        "--analysis",
        default="outputs_judged/analysis_llama3.2_selfplay.csv",
        help="Per-question analysis output CSV.",
    )
    parser.add_argument(
        "--no-analysis",
        action="store_true",
        help="Disable writing analysis CSV.",
    )
    parser.add_argument("--progress-every", type=int, default=200, help="Print progress every N rows.")
    parser.add_argument("--max-completion-tokens", type=int, default=256, help="Default max completion tokens.")
    parser.add_argument(
        "--retry-max-completion-tokens",
        type=int,
        default=1024,
        help="Retry token limit when finish_reason is length with empty content.",
    )
    parser.add_argument("--timeout-s", type=int, default=60, help="HTTP timeout per request.")
    parser.add_argument("--retries", type=int, default=1, help="Retries per request for transient failures.")
    parser.add_argument("--backoff-s", type=float, default=1.5, help="Backoff base in seconds.")
    parser.add_argument(
        "--cache-save-every",
        type=int,
        default=1000,
        help="Persist cache every N rows; set 0 to disable periodic saves.",
    )
    parser.add_argument(
        "--omit-temperature",
        action="store_true",
        default=True,
        help="Omit temperature in payload (default true for compatibility).",
    )
    parser.add_argument(
        "--include-temperature",
        action="store_true",
        help="Include temperature=1 in payload.",
    )
    parser.add_argument("--debug", action="store_true", help="Enable verbose logging.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.include_temperature:
        args.omit_temperature = False

    load_dotenv_if_present(Path(".env"))
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set (checked environment and .env).")

    rows = load_answers(args.inputs)
    total_rows = len(rows)
    if total_rows == 0:
        raise RuntimeError("No rows loaded from input files.")

    cache = JudgeCache(Path(args.cache), debug=args.debug)
    judge = OpenAIJudge(
        model=args.model,
        cache=cache,
        max_completion_tokens=args.max_completion_tokens,
        retry_max_completion_tokens=args.retry_max_completion_tokens,
        timeout_s=args.timeout_s,
        retries=args.retries,
        backoff_s=args.backoff_s,
        debug=args.debug,
        omit_temperature=args.omit_temperature,
    )

    start = time.time()
    judged_rows: list[dict[str, Any]] = []
    valid_count = 0
    blank_count = 0

    for idx, row in enumerate(rows, start=1):
        valid, judge_blank = judge.is_valid(row.letter, row.category, row.answer_norm)
        if valid:
            valid_count += 1
        if judge_blank:
            blank_count += 1

        judged_rows.append(
            {
                "source_file": row.source_file,
                "player_id": row.player_id,
                "question_id": row.question_id,
                "letter": row.letter,
                "category": row.category,
                "round_idx": row.round_idx,
                "answer": row.answer_raw,
                "answer_norm": row.answer_norm,
                "valid": int(valid),
                "judge_blank": int(judge_blank),
            }
        )

        if args.progress_every > 0 and idx % args.progress_every == 0:
            elapsed = time.time() - start
            blank_rate = blank_count / max(1, idx)
            safe_print(
                f"[progress] rows={idx}/{total_rows} elapsed_s={elapsed:.1f} "
                f"api_calls={cache.calls} cache_hits={cache.hits} blank_rate={blank_rate:.4f}",
                flush=True,
            )
        if args.cache_save_every > 0 and idx % args.cache_save_every == 0:
            try:
                cache.save()
            except OSError as e:
                if args.debug:
                    safe_print(f"[WARN] periodic cache save failed at row {idx}: {repr(e)}", flush=True)

    compute_collisions_and_scores(judged_rows)
    summary_rows = summarize_scores(judged_rows)
    analysis_rows = build_analysis_rows(judged_rows)

    details_path = Path(args.details)
    out_path = Path(args.out)

    write_csv(
        details_path,
        judged_rows,
        [
            "source_file",
            "player_id",
            "question_id",
            "letter",
            "category",
            "round_idx",
            "answer",
            "answer_norm",
            "valid",
            "judge_blank",
            "collision",
            "score",
        ],
    )

    write_csv(
        out_path,
        summary_rows,
        [
            "player_id",
            "total_rows",
            "valid_rows",
            "blank_rows",
            "collision_rows",
            "score_sum",
            "valid_rate",
            "blank_rate",
            "collision_rate",
            "score_rate",
        ],
    )

    if not args.no_analysis and args.analysis:
        analysis_path = Path(args.analysis)
        analysis_fields = [
            "player_id",
            "question_id",
            "rows",
            "valid_rate_per_q",
            "avg_score_per_q",
            "valid_rate_overall",
            "avg_score_overall",
        ]
        try:
            write_csv(
                analysis_path,
                analysis_rows,
                analysis_fields,
            )
        except PermissionError:
            fallback = analysis_path.with_name(f"{analysis_path.stem}.{int(time.time())}{analysis_path.suffix}")
            safe_print(
                f"[WARN] could not write analysis file (locked?): {analysis_path}. "
                f"Writing fallback: {fallback}",
                flush=True,
            )
            write_csv(
                fallback,
                analysis_rows,
                analysis_fields,
            )

    cache.save()

    valid_rate = valid_count / max(1, total_rows)
    blank_rate = blank_count / max(1, total_rows)
    safe_print(
        f"SUMMARY total_rows={total_rows} valid_rate={valid_rate:.6f} "
        f"blank_rate={blank_rate:.6f} api_calls={cache.calls} cache_hits={cache.hits}",
        flush=True,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
