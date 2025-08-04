import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

def find_optimal_k(X_scaled, max_k=10):
    sse = []
    for k in range(1, max_k+1):
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X_scaled)
        sse.append(kmeans.inertia_)

    plt.figure(figsize=(8,4))
    plt.plot(range(1, max_k+1), sse, marker='o')
    plt.xlabel("Number of Clusters")
    plt.ylabel("SSE (Inertia)")
    plt.title("Elbow Method For Optimal k")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def train_kmeans(X_scaled, k =4):
    model = KMeans(n_clusters=k, random_state=42)
    cluster_labels = model.fit_predict(X_scaled)
    return model, cluster_labels

def attach_clusters(df, cluster_labels):
    df = df.copy()
    df['Cluster'] = cluster_labels
    return df
