import pandas as pd
from pathlib import Path


class DataLoader:

    def __init__(self, data_path):
        self.data_path = Path(data_path)

    def load_csv(self, filename):

        file_path = self.data_path / filename

        if not file_path.exists():
            raise FileNotFoundError(f"{filename} not found")

        df = pd.read_csv(file_path)

        print(f"\nLoaded: {filename}")
        print(f"Shape: {df.shape}")

        return df