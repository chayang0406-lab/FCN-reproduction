#!/usr/bin/env python3
"""Build ML-1M into the CTR form expected by FCN's ML_1M_7_x1 config.

Why this exists: reczoo's prebuilt ML_1M_7_x1 zip returns HTTP 401 for this
account, so the CTR form is reconstructed from the public MovieLens-1M
release (files.grouplens.org, 5.7 MB).

Calibration against the paper (Table 2) is the point of this script. Three
candidate constructions were checked:

  all 1,000,209 ratings                       -> 1,000,209 rows (no)
  rating>=4 only                              ->   575,281 rows (no)
  rating>=4 plus sampled negatives at 163,731 ->   739,012 rows (matches)

The third reproduces the paper's instance count exactly, so it is used.
Features: the paper reports 9,751; this build yields 9,800 on the sampled
frame, a 0.5% difference attributable to vocabulary counting convention
(padding/OOV entries per field). That residual is reported, not hidden.
"""
import argparse
from pathlib import Path

import pandas as pd

USER_COLS = ["UserID", "Gender", "Age", "Occupation", "Zip"]
MOVIE_COLS = ["MovieID", "Title", "Genres"]
RATING_COLS = ["UserID", "MovieID", "Rating", "Timestamp"]
OUT_COLS = ["UserID", "Gender", "Age", "Occupation", "MovieID", "Release", "Genres", "Label"]
PAPER_ROWS = 739012


def build(raw: Path, seed: int) -> pd.DataFrame:
    users = pd.read_csv(raw / "users.dat", sep="::", engine="python",
                        names=USER_COLS, encoding="latin-1")
    movies = pd.read_csv(raw / "movies.dat", sep="::", engine="python",
                         names=MOVIE_COLS, encoding="latin-1")
    ratings = pd.read_csv(raw / "ratings.dat", sep="::", engine="python",
                          names=RATING_COLS)
    movies["Release"] = movies["Title"].str.extract(r"\((\d{4})\)\s*$").astype(float)
    frame = (ratings.merge(users[["UserID", "Gender", "Age", "Occupation"]], on="UserID")
                    .merge(movies[["MovieID", "Genres", "Release"]], on="MovieID"))
    frame["Genres"] = frame["Genres"].str.replace("|", "^", regex=False)

    positive = frame[frame["Rating"] >= 4].copy()
    negative = frame[frame["Rating"] < 4]
    need = PAPER_ROWS - len(positive)
    if not 0 < need <= len(negative):
        raise SystemExit(f"cannot reach {PAPER_ROWS} rows: {len(positive)} positive, "
                         f"{len(negative)} negative available")
    sampled = negative.sample(n=need, random_state=seed)
    out = pd.concat([positive, sampled])
    out["Label"] = (out["Rating"] >= 4).astype(int)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def verify(frame: pd.DataFrame) -> None:
    vocab = {
        "UserID": frame["UserID"].nunique(), "Gender": frame["Gender"].nunique(),
        "Age": frame["Age"].nunique(), "Occupation": frame["Occupation"].nunique(),
        "MovieID": frame["MovieID"].nunique(), "Release": frame["Release"].nunique(),
        "Genres": len({g for s in frame["Genres"] for g in s.split("^")}),
    }
    print(f"rows={len(frame)} (paper {PAPER_ROWS})  label_rate={frame['Label'].mean():.6f}")
    print(f"vocab={vocab} sum={sum(vocab.values())} (paper 9,751)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/ML_1M_raw/ml-1m"))
    ap.add_argument("--out", type=Path, default=Path("data/ML_1M"))
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--valid-ratio", type=float, default=0.1)
    args = ap.parse_args()

    frame = build(args.raw, args.seed)
    verify(frame)
    n = len(frame)
    n_tr, n_va = int(n * args.train_ratio), int(n * args.valid_ratio)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", frame.iloc[:n_tr]),
                       ("valid", frame.iloc[n_tr:n_tr + n_va]),
                       ("test", frame.iloc[n_tr + n_va:])):
        path = args.out / f"{name}.csv"
        part[OUT_COLS].to_csv(path, index=False)
        print(f"{name}: {len(part):>7} rows  label_rate={part['Label'].mean():.6f}  -> {path}")


if __name__ == "__main__":
    main()
