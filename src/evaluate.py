from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def evaluate(y_test, pred):

    print("\nEvaluation Metrics")
    print("-" * 40)

    print(f"Accuracy  : {accuracy_score(y_test, pred):.4f}")
    print(f"Precision : {precision_score(y_test, pred):.4f}")
    print(f"Recall    : {recall_score(y_test, pred):.4f}")
    print(f"F1 Score  : {f1_score(y_test, pred):.4f}")

    print("\nClassification Report")
    print("-" * 40)

    print(classification_report(y_test, pred))

    print("Confusion Matrix")
    print("-" * 40)

    print(confusion_matrix(y_test, pred))