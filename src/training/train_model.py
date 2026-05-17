import sys
import joblib
import mlflow
import mlflow.sklearn

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from src.utils.logger import logger
from src.utils.custom_exception import CustomException
from src.utils.config_loader import load_config

from src.evaluation.evaluate_model import ModelEvaluator


class ModelTrainer:

    def __init__(self):

        config = load_config("src/config/config.yaml")

        self.model = ExtraTreesClassifier(
            n_estimators=config["model"]["n_estimators"],
            random_state=config["model"]["random_state"]
        )

        self.test_size = config["model"]["test_size"]

    def train(self, X, y):

        try:

            logger.info("Starting train-test split")

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.test_size,
                random_state=42
            )

            logger.info("Starting MLflow Tracking")

            with mlflow.start_run():

                logger.info("Training Extra Trees Model")

                self.model.fit(X_train, y_train)

                predictions = self.model.predict(X_test)

                probabilities = self.model.predict_proba(X_test)[:, 1]

                report = classification_report(
                    y_test,
                    predictions
                )

                print("\nClassification Report:\n")
                print(report)

                evaluator = ModelEvaluator()

                metrics = evaluator.evaluate(
                    self.model,
                    X_test,
                    y_test,
                    predictions,
                    probabilities
                )

                # Log parameters
                mlflow.log_param(
                    "n_estimators",
                    self.model.n_estimators
                )

                # Log metrics
                for key, value in metrics.items():

                    mlflow.log_metric(key, value)

                # Log model
                mlflow.sklearn.log_model(
                    self.model,
                    "extra_trees_model"
                )

                joblib.dump(
                    self.model,
                    "models/extra_trees.pkl"
                )

                logger.info("Model saved successfully")

                print("\nMLflow Tracking Completed")

        except Exception as e:

            logger.error("Error during training")

            raise CustomException(e, sys)