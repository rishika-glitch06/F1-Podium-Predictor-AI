import shap
import matplotlib.pyplot as plt


def feature_importance(model, X):

    plt.figure(figsize=(8,5))

    shap_values = shap.TreeExplainer(model).shap_values(X)

    shap.summary_plot(
        shap_values,
        X,
        show=False
    )

    plt.tight_layout()

    plt.savefig("models/shap_summary.png")

    print("SHAP summary saved -> models/shap_summary.png")