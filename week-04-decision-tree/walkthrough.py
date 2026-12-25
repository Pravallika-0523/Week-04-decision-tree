"""
Small standalone walkthrough using a self-created sample.
Note: replace these sample rows with the exact Sheet 3 inputs if your
course sheet provides a specific walkthrough dataset.
"""
from sklearn.tree import DecisionTreeClassifier

# Self-created illustrative input: [study hours, practice tests completed]
X = [[1, 0], [2, 0], [3, 1], [4, 1], [5, 2], [6, 2]]
y = ["Needs practice", "Needs practice", "Developing",
     "Developing", "Ready", "Ready"]

model = DecisionTreeClassifier(max_depth=2, random_state=42)
model.fit(X, y)

sample = [[4, 2]]
print("Walkthrough sample input:", sample)
print("Predicted category:", model.predict(sample)[0])
print("Training accuracy:", round(model.score(X, y), 3))
