import pandas as pd
from collections import Counter
from math import log2

data = {
    "Outlook": [
        "Sunny", "Sunny", "Overcast", "Rain",
        "Rain", "Rain", "Overcast", "Sunny",
        "Sunny", "Rain", "Sunny", "Overcast",
        "Overcast", "Rain"
    ],

    "Temperature": [
        "Hot", "Hot", "Hot", "Mild",
        "Cool", "Cool", "Cool", "Mild",
        "Cool", "Mild", "Mild", "Mild",
        "Hot", "Mild"
    ],

    "Humidity": [
        "High", "High", "High", "High",
        "Normal", "Normal", "Normal", "High",
        "Normal", "Normal", "Normal", "High",
        "Normal", "High"
    ],

    "Wind": [
        "Weak", "Strong", "Weak", "Weak",
        "Weak", "Strong", "Strong", "Weak",
        "Weak", "Weak", "Strong", "Strong",
        "Weak", "Strong"
    ],

    "PlayTennis": [
        "No", "No", "Yes", "Yes",
        "Yes", "No", "Yes", "No",
        "Yes", "Yes", "Yes", "Yes",
        "Yes", "No"
    ]
}

df = pd.DataFrame(data)


# Calculate Entropy
def calculate_entropy(data):

    labels = data.value_counts()
    total = len(data)

    entropy = 0

    for count in labels:
        probability = count / total
        entropy -= probability * log2(probability)

    return entropy


# Calculate Information Gain
def calculate_information_gain(df, feature, target):

    total_entropy = calculate_entropy(df[target])

    weighted_entropy = 0

    for value in df[feature].unique():

        subset = df[df[feature] == value]

        weight = len(subset) / len(df)

        weighted_entropy += weight * calculate_entropy(
            subset[target]
        )

    return total_entropy - weighted_entropy


# Build ID3 Tree
def build_tree(df, features, target):

    labels = df[target]

    # If all labels are same
    if len(labels.unique()) == 1:
        return labels.iloc[0]

    # If no features remain
    if len(features) == 0:
        return labels.mode()[0]

    # Find best feature
    gains = {}

    for feature in features:
        gains[feature] = calculate_information_gain(
            df, feature, target
        )

    best_feature = max(gains, key=gains.get)

    tree = {best_feature: {}}

    remaining_features = [
        feature for feature in features
        if feature != best_feature
    ]

    for value in df[best_feature].unique():

        subset = df[df[best_feature] == value]

        subtree = build_tree(
            subset.drop(columns=[best_feature]),
            remaining_features,
            target
        )

        tree[best_feature][value] = subtree

    return tree


# Prediction
def predict(tree, sample):

    if not isinstance(tree, dict):
        return tree

    feature = next(iter(tree))

    value = sample[feature]

    if value not in tree[feature]:
        return "Unknown"

    return predict(tree[feature][value], sample)


# Main
features = [
    "Outlook",
    "Temperature",
    "Humidity",
    "Wind"
]

target = "PlayTennis"

print("Information Gain:")

for feature in features:
    print(
        feature,
        calculate_information_gain(df, feature, target)
    )

decision_tree = build_tree(df, features, target)

print("\nDecision Tree:")
print(decision_tree)

# Test prediction
sample = {
    "Outlook": "Sunny",
    "Temperature": "Cool",
    "Humidity": "High",
    "Wind": "Strong"
}

prediction = predict(decision_tree, sample)

print("\nPrediction:", prediction)

# Training accuracy
predictions = df.apply(
    lambda row: predict(decision_tree, row),
    axis=1
)

accuracy = (predictions == df[target]).mean()

print("\nTraining Accuracy:", accuracy * 100, "%")