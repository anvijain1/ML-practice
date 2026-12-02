import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# Load dataset
data = load_breast_cancer()

X = data.data
y = data.target.reshape(-1, 1)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Activation functions
def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


# Network architecture
np.random.seed(42)

input_neurons = 30
hidden_neurons = 16
output_neurons = 1

# Initialize weights and biases
W1 = np.random.randn(
    input_neurons, hidden_neurons
) * np.sqrt(2 / input_neurons)

b1 = np.zeros((1, hidden_neurons))

W2 = np.random.randn(
    hidden_neurons, output_neurons
) * np.sqrt(2 / hidden_neurons)

b2 = np.zeros((1, output_neurons))


# Forward propagation
def forward_propagation(X):

    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)

    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)

    return Z1, A1, Z2, A2


# Binary Cross Entropy
def calculate_loss(y, y_pred):

    epsilon = 1e-9

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        y * np.log(y_pred)
        +
        (1 - y) * np.log(1 - y_pred)
    )

    return loss


# Training
learning_rate = 0.01
epochs = 2000

m = X_train.shape[0]

loss_history = []

for epoch in range(epochs):

    # Forward propagation
    Z1, A1, Z2, A2 = forward_propagation(X_train)

    # Calculate loss
    loss = calculate_loss(y_train, A2)

    loss_history.append(loss)

    # Backpropagation

    dZ2 = (A2 - y_train) / m

    dW2 = np.dot(A1.T, dZ2)
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = np.dot(dZ2, W2.T)

    dZ1 = dA1 * relu_derivative(Z1)

    dW1 = np.dot(X_train.T, dZ1)
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    # Update weights and biases
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if (epoch + 1) % 200 == 0:
        print(
            f"Epoch {epoch + 1}, Loss: {loss:.4f}"
        )


# Testing
_, _, _, predictions = forward_propagation(X_test)

y_pred = (predictions >= 0.5).astype(int)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
))


# Loss visualization
plt.plot(loss_history)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("ANN Training Loss")

plt.show()