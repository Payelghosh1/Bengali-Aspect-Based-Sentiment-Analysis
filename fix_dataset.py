import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

base = Path("source_data/data/main")
valid_labels = {"positive", "negative", "neutral"}

def process(df, text_col, aspect_col, label_col):
    rows = []
    skipped = 0

    for _, row in df.iterrows():
        if pd.isna(row[text_col]) or pd.isna(row[aspect_col]) or pd.isna(row[label_col]):
            skipped += 1
            continue

        text = str(row[text_col]).strip()
        aspects = str(row[aspect_col]).split(",")
        labels = str(row[label_col]).lower().split(",")

        if len(aspects) != len(labels):
            skipped += 1
            continue

        for aspect, label in zip(aspects, labels):
            aspect = aspect.strip()
            label = label.strip()

            if text and aspect and label in valid_labels:
                rows.append([text, aspect, label])
            else:
                skipped += 1

    result = pd.DataFrame(
        rows, columns=["text", "aspect", "label"]
    ).drop_duplicates()

    result["text"] = result["text"].str.replace(
        r"\s+", " ", regex=True
    ).str.strip()

    result = result.drop_duplicates()

    conflicts = result.groupby(
        ["text", "aspect"]
    )["label"].transform("nunique") > 1

    print("Skipped entries:", skipped)
    print("Conflicting rows:", conflicts.sum())

    return result[~conflicts].reset_index(drop=True)


main = pd.read_csv(base / "main.csv")
official_test = pd.read_csv(base / "test_set.csv")

main = process(
    main,
    "text_content",
    "AnnotatedAspect",
    "AnnotatedSentiment"
)

test = process(
    official_test,
    "review",
    "annotated_aspect",
    "annotated_sentiment"
)

# Prevent test data leakage
main = main[~main["text"].isin(test["text"])]
main = main.reset_index(drop=True)

# Group split prevents the same review
# appearing in training and validation
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(main, groups=main["text"])
)

train = main.iloc[train_idx]
validation = main.iloc[val_idx]

Path("data").mkdir(exist_ok=True)

for name, df in [
    ("train", train),
    ("validation", validation),
    ("test", test)
]:
    assert set(df["label"]) == valid_labels, (
        f"Missing sentiment classes in {name}"
    )

    df.to_csv(f"data/{name}.csv", index=False)

    print(f"\n{name}: {len(df)} samples")
    print(df["label"].value_counts())

print("\nDataset preparation completed!")