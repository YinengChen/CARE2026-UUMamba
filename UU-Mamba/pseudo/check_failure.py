import os
import pandas as pd

# Repo root: set PROJECT_ROOT, otherwise it is derived from this file's location
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from collections import Counter

df = pd.read_csv(f"{PROJECT_ROOT}/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/pseudo_label_selection.csv")

counter = Counter()

for text in df["hard_failure_reasons"].fillna(""):
    for reason in str(text).split(" | "):
        reason = reason.strip()

        if not reason:
            continue

        # 去掉具体数值，只统计失败类型
        reason_type = reason.split(":")[0]
        counter[reason_type] += 1

failure_summary = pd.DataFrame(
    counter.most_common(),
    columns=["failure_reason", "n_cases"]
)

failure_summary["percentage"] = (
    failure_summary["n_cases"] / len(df) * 100
)

print(failure_summary.to_string(index=False))

failure_summary.to_csv(
    f"{PROJECT_ROOT}/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/hard_failure_summary.csv",
    index=False
)