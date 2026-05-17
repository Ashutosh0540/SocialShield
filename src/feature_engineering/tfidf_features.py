import joblib

from sklearn.feature_extraction.text import TfidfVectorizer


class TFIDFFeatures:

    def __init__(self):

        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2)
        )

    def fit_transform(self, text_data):

        X = self.vectorizer.fit_transform(text_data)

        # Save fitted vectorizer
        joblib.dump(
            self.vectorizer,
            "models/tfidf_vectorizer.pkl"
        )

        print("\nTF-IDF Vectorizer Saved")

        return X

    def transform(self, text_data):

        return self.vectorizer.transform(text_data)