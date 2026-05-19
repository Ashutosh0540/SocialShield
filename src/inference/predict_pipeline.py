import joblib

from src.preprocessing.text_cleaner import TextCleaner


class PredictPipeline:

    def __init__(self):

        self.model = joblib.load(
            "models/extra_trees.pkl"
        )

        self.vectorizer = joblib.load(
            "models/tfidf_vectorizer.pkl"
        )

        self.cleaner = TextCleaner()

    def predict(self, text):

        cleaned_text = self.cleaner.clean_text(text)

        transformed_text = self.vectorizer.transform(
            [cleaned_text]
        )

        prediction = self.model.predict(
            transformed_text
        )[0]

        probability = self.model.predict_proba(
            transformed_text
        )[0]

        confidence = max(probability)

        return prediction, confidence