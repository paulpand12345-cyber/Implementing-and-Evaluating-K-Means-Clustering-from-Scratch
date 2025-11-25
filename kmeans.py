import numpy as np
import matplotlib.pyplot as plt

def initialize_centroids(X, k):
    idx = np.random.choice(len(X), k, replace=False)
    return X[idx]

def assign_clusters(X, centroids):
    dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
    return np.argmin(dists, axis=1)

def update_centroids(X, labels, k):
    return np.array([X[labels == i].mean(axis=0) for i in range(k)])

def kmeans(X, k, max_iters=100, tol=1e-4):
    centroids = initialize_centroids(X, k)
    for _ in range(max_iters):
        labels = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, labels, k)
        if np.linalg.norm(new_centroids - centroids) < tol:
            break
        centroids = new_centroids
    return centroids, labels

if __name__ == "__main__":
    # Example synthetic dataset
    np.random.seed(0)
    cluster1 = np.random.randn(100, 2) + np.array([2, 2])
    cluster2 = np.random.randn(100, 2) + np.array([-2, -2])
    cluster3 = np.random.randn(100, 2) + np.array([5, -3])
    X = np.vstack([cluster1, cluster2, cluster3])

    k = 3
    centroids, labels = kmeans(X, k)

    plt.scatter(X[:,0], X[:,1], c=labels)
    plt.scatter(centroids[:,0], centroids[:,1], s=200, marker='X')
    plt.title("K-Means Clustering from Scratch")
    plt.savefig("/mnt/data/kmeans_result.png")
