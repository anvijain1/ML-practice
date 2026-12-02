import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

data = {
    "Movie": [
        "Avengers", "Iron Man", "Batman",
        "Titanic", "Notebook", "Interstellar",
        "Inception", "Joker"
    ],
    "Action": [1, 1, 1, 0, 0, 0, 1, 0],
    "Romance": [0, 0, 0, 1, 1, 0, 0, 0],
    "Drama": [0, 0, 1, 1, 1, 1, 1, 1],
    "SciFi": [1, 1, 0, 0, 0, 1, 1, 0],
    "Rating": [8.4, 7.9, 9.0, 7.8, 7.8, 8.7, 8.8, 8.4]
}

df = pd.DataFrame(data)

X = df.drop(columns=["Movie"])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

knn = NearestNeighbors(n_neighbors=4, metric="euclidean")
knn.fit(X_scaled)

movie = input("Enter movie name: ")

index = df[df["Movie"].str.lower() == movie.lower()].index

if len(index) == 0:
    print("Movie not found")
else:
    distances, indices = knn.kneighbors(
        X_scaled[index[0]].reshape(1, -1)
    )

    print("\nRecommended Movies:")

    for i in indices[0]:
        if i != index[0]:
            print(df.iloc[i]["Movie"])