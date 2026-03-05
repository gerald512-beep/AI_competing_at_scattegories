import os
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def entropy_from_counts(counts):
    total = sum(counts)
    if total == 0:
        return 0.0
    ps = [c / total for c in counts if c > 0]
    return float(-sum(p * np.log2(p) for p in ps))

def analyze_one(csv_path: str, out_dir: str, label: str):
    df = pd.read_csv(csv_path)
    temps = sorted(df["temperature"].unique())
    print("\nAnalyzing", label, "file", csv_path, flush=True)
    print("Temps:", temps, flush=True)

    summary = []
    for t in temps:
        sub = df[df["temperature"] == t]
        answers = sub["answer"].fillna("").astype(str).tolist()
        counts = Counter(answers)

        total = len(answers)
        nonempty = sum(1 for a in answers if a.strip() != "")
        starts_b = sum(1 for a in answers if a.strip().lower().startswith("b"))
        unknown = counts.get("unknown", 0)

        uniq = len([k for k, v in counts.items() if k.strip() != ""])
        top1 = counts.most_common(1)[0][1] / total if total else 0.0
        H = entropy_from_counts(list(counts.values()))

        print(f"temp={t} total={total} nonempty_rate={nonempty/total:.3f} starts_b_rate={starts_b/total:.3f} unknown_rate={unknown/total:.3f} unique={uniq} top1_share={top1:.3f} entropy_bits={H:.3f}", flush=True)

        top_items = counts.most_common(15)
        labels = [k if k != "" else "(empty)" for k, _ in top_items]
        values = [v for _, v in top_items]

        plt.figure()
        plt.bar(labels, values)
        plt.title(f"{label} top answers temp={t}")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        fig_path = os.path.join(out_dir, f"fruitsb_{label}_top15_temp_{t}.png")
        plt.savefig(fig_path)
        plt.close()
        print("Saved figure:", fig_path, flush=True)

        summary.append({
            "label": label,
            "temperature": t,
            "nonempty_rate": nonempty/total if total else 0.0,
            "starts_b_rate": starts_b/total if total else 0.0,
            "unknown_rate": unknown/total if total else 0.0,
            "unique_count": uniq,
            "top1_share": top1,
            "entropy_bits": H,
        })

    return pd.DataFrame(summary)

def main():
    out_dir = r"reports_figures"
    os.makedirs(out_dir, exist_ok=True)

    df1 = analyze_one(r"outputs_part1\fruitsb_scattergories.csv", out_dir, "scattergories")
    df2 = analyze_one(r"outputs_part1\fruitsb_plain.csv", out_dir, "plain")

    out_csv = os.path.join(out_dir, "fruitsb_summary.csv")
    pd.concat([df1, df2], ignore_index=True).to_csv(out_csv, index=False)
    print("\nSaved summary:", out_csv, flush=True)

if __name__ == "__main__":
    main()