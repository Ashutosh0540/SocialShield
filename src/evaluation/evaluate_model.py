import os
import json
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay
)


class ModelEvaluator:

    def __init__(self):

        os.makedirs("artifacts", exist_ok=True)

    def evaluate(
        self,
        model,
        X_test,
        y_test,
        predictions,
        probabilities
    ):

        metrics = {

            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions),
            "recall": recall_score(y_test, predictions),
            "f1_score": f1_score(y_test, predictions),
            "roc_auc": roc_auc_score(y_test, probabilities)
        }

        # Save metrics
        with open("artifacts/metrics.json", "w") as file:

            json.dump(metrics, file, indent=4)

        # Confusion Matrix
        cm = confusion_matrix(y_test, predictions)

        disp = ConfusionMatrixDisplay(confusion_matrix=cm)

        disp.plot()

        plt.savefig("artifacts/confusion_matrix.png")

        plt.close()

        # ROC Curve
        RocCurveDisplay.from_predictions(
            y_test,
            probabilities
        )

        plt.savefig("artifacts/roc_curve.png")

        plt.close()

        # Feature Importance
        if hasattr(model, "feature_importances_"):

            importance = model.feature_importances_

            indices = np.argsort(importance)[-20:]

            plt.figure(figsize=(10, 8))

            plt.barh(range(len(indices)), importance[indices])

            plt.yticks(range(len(indices)), indices)

            plt.xlabel("Feature Importance")

            plt.title("Top 20 Important Features")

            plt.savefig("artifacts/feature_importance.png")

            plt.close()

        print("\nMetrics & Visualizations Saved Successfully")

        return metrics