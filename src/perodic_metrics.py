import mlflow
import random
import time

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("ML Monitoring")

batch = 0

while True:

    degradation = min(batch, 20)

    tp = random.randint(45, 48) - degradation
    tn = random.randint(45, 48) - degradation
    fp = random.randint(1, 4) + degradation
    fn = 100 - tp - tn - fp

    accuracy = (tp + tn) / 100
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1_score = 2 * precision * recall / (precision + recall)

    with mlflow.start_run():
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "num_predictions": 100,
            "num_labels_received": 100
        })

    print(
        f"Batch {batch + 1} | "
        f"Accuracy : {accuracy:.3f} | "
        f"Precision : {precision:.3f} | "
        f"Recall : {recall:.3f} | "
        f"F1-score : {f1_score:.3f}"
    )

    batch += 1

    time.sleep(10)