import joblib
from pathlib import Path


class ModelLoader:

    def __init__(self, model_path):

        self.model_path = Path(model_path)

    def load_model(self):

        if not self.model_path.exists():

            raise FileNotFoundError(
                f"Model not found at {self.model_path}"
            )

        model = joblib.load(self.model_path)

        print("\nExisting model loaded successfully")

        return model