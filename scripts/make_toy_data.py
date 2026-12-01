"""Generate a SYNTHETIC AG-News-shaped CSV for smoke-testing the pipeline.

The text is random words drawn from small class-specific pools plus shared filler words.
It only checks that the code runs end to end; the numbers mean nothing about real news.

    python scripts/make_toy_data.py            # -> data/raw/toy/toy_agnews.csv (2,000 rows)
"""
import os
import sys

import numpy as np
import pandas as pd

POOLS = {
    "World": "minister election troops border embassy summit refugees parliament ceasefire treaty",
    "Sports": "coach season playoff striker goal tournament injury league championship quarterback",
    "Business": "shares profit merger investors quarterly earnings retailer oil prices bank",
    "Sci/Tech": "software chip internet researchers nasa wireless browser genome satellite startup",
}
FILLER = ("the a of to in on for with new says report after over amid week year official "
          "plans first group could may sources early latest").split()


def make(n=2000, seed=42):
    rng = np.random.RandomState(seed)
    labels = list(POOLS)
    rows = []
    for i in range(n):
        y = rng.randint(4)
        own = POOLS[labels[y]].split()
        other = POOLS[labels[rng.randint(4)]].split()       # cross-class noise

        def sent(length, p_own):
            return " ".join(rng.choice(own) if rng.rand() < p_own else
                            (rng.choice(other) if rng.rand() < 0.15 else rng.choice(FILLER))
                            for _ in range(length))
        rows.append({"label": labels[y],
                     "title": sent(rng.randint(5, 10), 0.18).capitalize(),
                     "description": sent(rng.randint(18, 35), 0.25).capitalize() + "."})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    os.makedirs("data/raw/toy", exist_ok=True)
    make(n).to_csv("data/raw/toy/toy_agnews.csv", index=False)
    print(f"wrote data/raw/toy/toy_agnews.csv ({n} synthetic rows)")
