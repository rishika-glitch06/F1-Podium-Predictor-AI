from src.load_data import load_data
from src.preprocess import merge_data
from src.feature_engineering import create_features
from src.train_model import train_model
from src.evaluate import evaluate
from src.explain import feature_importance

print("Loading Dataset...")
data = load_data()

print("Merging Dataset...")
df = merge_data(data)

print("Creating Features...")
df = create_features(df)

print("Training Model...")
model, X_test, y_test, pred = train_model(df)

evaluate(y_test, pred)

print("Generating SHAP Explanation...")
feature_importance(model, X_test)

print("\nEverything Completed Successfully!")