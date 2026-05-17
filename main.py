import sys
from pathlib import Path

from src.ingestion.data_loader import DataLoader
from src.preprocessing.text_cleaner import TextCleaner
from src.feature_engineering.tfidf_features import TFIDFFeatures
from src.training.train_model import ModelTrainer
from src.inference.model_loader import ModelLoader

from src.utils.logger import logger
from src.utils.custom_exception import CustomException


MODEL_PATH = "models/extra_trees.pkl"


def main():

    try:

        logger.info("SocialShield Pipeline Started")

        model_file = Path(MODEL_PATH)

        # CHECK IF MODEL EXISTS
        if model_file.exists():

            print("\nModel already exists.")

            loader = ModelLoader(MODEL_PATH)

            model = loader.load_model()

            logger.info("Existing model loaded")

            print("\nSkipping training phase.")

        else:

            print("\nNo trained model found.")
            print("Starting model training...")

            data_loader = DataLoader("data/processed")

            df = data_loader.load_csv("fake_news.csv")

            cleaner = TextCleaner()

            df['cleaned_text'] = df['text'].apply(
                cleaner.clean_text
            )

            logger.info("Text Cleaning Completed")

            tfidf = TFIDFFeatures()

            X = tfidf.fit_transform(df['cleaned_text'])

            y = df['label']

            logger.info("TF-IDF Vectorization Completed")

            trainer = ModelTrainer()

            trainer.train(X, y)

            logger.info("Training Completed")

        print("\nSocialShield Pipeline Completed")

    except Exception as e:

        logger.error("Pipeline Failed")

        raise CustomException(e, sys)


if __name__ == "__main__":

    main()