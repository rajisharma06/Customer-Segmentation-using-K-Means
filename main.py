import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib, os

# Load dataset
data = pd.read_csv("data/customers.csv")
print("Data loaded successfully.")
print(data.head())

# Select features
X = data[["Age", "Annual_Income", "Spending_Score"]]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Determine optimal number of clusters using Elbow method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(6,4))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.tight_layout()
plt.show()

# Train final KMeans model (choose k=4)
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
data["Cluster"] = clusters

print("\nCluster Centers:")
print(kmeans.cluster_centers_)

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(kmeans, "models/kmeans_model.pkl")
print("Model saved to models/kmeans_model.pkl")

# Visualize clusters
plt.figure(figsize=(8,5))
plt.scatter(data["Annual_Income"], data["Spending_Score"], c=data["Cluster"], cmap="viridis", s=50)
plt.title("Customer Segments (K-Means)")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.show()
