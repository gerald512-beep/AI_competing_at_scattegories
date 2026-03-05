import os
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

def entropy_from_counts(counts):
    total = sum(counts)
    if total == 0:
        return 0.0
    ps = [c / total for c in counts if c > 0]
    return float(-sum(p * np.log2(p) for p in ps))

def main():
    in_csv = r"outputs_part1\dayofweek_samples.csv"
    out_dir = r"reports_figures"
    os.makedirs(out_dir, exist_ok=True)

    print("Reading:", in_csv, flush=True)
    df = pd.read_csv(in_csv)
    temps = sorted(df["temperature"].unique())
    print("Found temperatures:", temps, flush=True)

    summary_rows = []
    for t in temps:
        sub = df[df["temperature"] == t]
        counts = Counter(sub["answer"].fillna("").astype(str).tolist())

        day_counts = [counts[d] for d in DAYS]
        valid = sum(day_counts)
        total = len(sub)
        valid_rate = valid / total if total else 0.0
        H = entropy_from_counts(day_counts)

        print(f"temp={t} total={total} valid_rate={valid_rate:.3f} entropy_bits={H:.3f} counts={day_counts}", flush=True)

        plt.figure()
        plt.bar(DAYS, day_counts)
        plt.title(f"Day of week frequencies temp={t}")
        plt.xticks(rotation=45)
        plt.tight_layout()
        outpath = os.path.join(out_dir, f"dayofweek_hist_temp_{t}.png")
        plt.savefig(outpath)
        plt.close()
        print("Saved figure:", outpath, flush=True)

        summary_rows.append({"temperature": t, "valid_rate": valid_rate, "entropy_bits": H})

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(out_dir, "dayofweek_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print("Saved summary:", summary_path, flush=True)

if __name__ == "__main__":
    main()