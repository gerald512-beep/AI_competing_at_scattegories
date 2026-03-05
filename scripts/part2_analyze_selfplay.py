import os
import pandas as pd

def main():
    in_path = os.environ.get("IN_JUDGED", r"outputs_judged\judged_rows_llama3.2_selfplay_temp0.8_strict.csv")
    out_path = os.environ.get("OUT_SUMMARY", r"outputs_judged\analysis_llama3.2_selfplay_temp0.8_strict.csv")

    print("Reading judged rows:", in_path, flush=True)
    df = pd.read_csv(in_path)

    required = ["player_id", "question_id", "round_idx", "valid", "score"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns in judged rows: {missing}")

    overall = df.groupby("player_id").agg(
        total_rows=("score", "size"),
        valid_rate=("valid", "mean"),
        avg_score=("score", "mean"),
        blank_rate=("judge_blank", "mean") if "judge_blank" in df.columns else ("valid", lambda s: 0.0),
    ).reset_index()

    per_q = df.groupby(["player_id", "question_id"]).agg(
        rows=("score", "size"),
        valid_rate=("valid", "mean"),
        avg_score=("score", "mean"),
    ).reset_index()

    print("\nOverall by player:", flush=True)
    print(overall.to_string(index=False), flush=True)

    print("\nPer question sample (first 10 rows):", flush=True)
    print(per_q.head(10).to_string(index=False), flush=True)

    merged = per_q.merge(overall[["player_id", "valid_rate", "avg_score"]], on="player_id", suffixes=("_per_q", "_overall"))
    merged.to_csv(out_path, index=False)
    print("\nSaved per question analysis to:", out_path, flush=True)

if __name__ == "__main__":
    main()