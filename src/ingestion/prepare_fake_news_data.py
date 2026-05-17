import pandas as pd
from pathlib import Path


def prepare_fake_news_dataset():

    raw_path = Path("data/raw")
    processed_path = Path("data/processed")

    processed_path.mkdir(parents=True, exist_ok=True)

    # Load datasets
    fake_df = pd.read_csv(raw_path / "Fake.csv")
    true_df = pd.read_csv(raw_path / "True.csv")

    print("\nDatasets Loaded")
    print("Fake Shape:", fake_df.shape)
    print("True Shape:", true_df.shape)

    # Create labels
    fake_df["label"] = 0
    true_df["label"] = 1

    # Combine datasets
    df = pd.concat([fake_df, true_df], ignore_index=True)

    print("\nDatasets Combined")
    print("Final Shape:", df.shape)

    # Keep important columns
    df = df[["text", "label"]]

    # Remove null values
    df.dropna(inplace=True)

    # Shuffle dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Save processed dataset
    output_path = processed_path / "fake_news.csv"

    df.to_csv(output_path, index=False)

    print(f"\nProcessed dataset saved at: {output_path}")
    print("\nDataset Preparation Completed")


if __name__ == "__main__":
    prepare_fake_news_dataset()