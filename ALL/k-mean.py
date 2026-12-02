import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Dataset
data = {
    "Annual_Income": [
        15, 18, 20, 22, 25,
        30, 35, 40, 45, 50,
        55, 60, 65, 70, 75,
        80, 85, 90, 95, 100
    ],

    "Spending_Score": [
        39, 45, 42, 50, 35,
        60, 65, 55, 70, 75,
        30, 35, 40, 25, 30,
        80, 85, 75, 90, 95
    ]
}

df = pd.DataFrame(data)

X = df[["Annual_Income", "Spending_Score"]]

# Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Elbow Method
wcss = []

for i in range(1, 10):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

plt.plot(range(1, 10), wcss, marker="o")

plt.xlabel("Number of Clusters")
plt.ylabel("WCSS / Inertia")
plt.title("Elbow Method")

plt.show()

# Apply K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

print(df)

# Centroids
centroids = scaler.inverse_transform(
    kmeans.cluster_centers_
)

print("\nCentroids:")
print(centroids)

# Silhouette Score
score = silhouette_score(
    X_scaled,
    df["Cluster"]
)

print("\nSilhouette Score:", score)

# Visualization
plt.scatter(
    df["Annual_Income"],
    df["Spending_Score"],
    c=df["Cluster"],
    cmap="viridis"
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=200,
    color="red",
    label="Centroids"
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")

plt.legend()
plt.show()