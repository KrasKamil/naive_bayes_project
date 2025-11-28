from src.naive_bayes_project.classifier import MyNaiveBayes
from src.naive_bayes_project.utils import load_dataset, evaluate_model

# Load data
X_train, X_test, y_train, y_test = load_dataset('iris')

# Train your classifier
clf = MyNaiveBayes()
clf.fit(X_train, y_train)

# Make predictions
y_pred = clf.predict(X_test)

# Evaluate
metrics = evaluate_model(y_test, y_pred)
print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"Correct: {metrics['correct']}/{metrics['total']}")