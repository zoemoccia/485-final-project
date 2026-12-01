"""Download AG News (separate title/description columns) to data/raw/ag_news/."""
import os
from datasets import load_dataset

out = "data/raw/ag_news"
os.makedirs(out, exist_ok=True)
ds = load_dataset("sh0416/ag_news")
for split in ("train", "test"):
    df = ds[split].to_pandas()[["label", "title", "description"]]
    df.to_csv(os.path.join(out, f"{split}.csv"), index=False)
    print(split, df.shape, df["label"].value_counts().sort_index().to_dict())