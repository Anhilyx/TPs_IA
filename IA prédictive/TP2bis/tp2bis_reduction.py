import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
from sklearn.datasets import load_iris, make_circles
import umap

# 1. Dataset Iris
iris = load_iris()
X, y = iris.data, iris.target
feature_names = iris.feature_names

# 2. PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print(f"Variance expliquée par composante : {pca.explained_variance_ratio_}")
print(f"Variance cumulée : {np.sum(pca.explained_variance_ratio_)}")

plt.figure(figsize=(8, 6))
for i in range(3):
    plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1], label=iris.target_names[i])
plt.title("PCA sur Iris")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.savefig('pca_iris.png')

# 3. Kernel PCA
X_circles, y_circles = make_circles(n_samples=400, factor=.3, noise=.05, random_state=42)
kpca = KernelPCA(n_components=2, kernel='rbf', gamma=10)
X_kpca = kpca.fit_transform(X_circles)

plt.figure(figsize=(8, 6))
plt.scatter(X_kpca[:, 0], X_kpca[:, 1], c=y_circles)
plt.title("Kernel PCA sur Cercles")
plt.savefig('kpca_circles.png')

# 4. t-SNE
tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)
X_tsne = tsne.fit_transform(X)

plt.figure(figsize=(8, 6))
for i in range(3):
    plt.scatter(X_tsne[y == i, 0], X_tsne[y == i, 1], label=iris.target_names[i])
plt.title("t-SNE sur Iris")
plt.legend()
plt.savefig('tsne_iris.png')

# 5. UMAP
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
X_umap = reducer.fit_transform(X)

plt.figure(figsize=(8, 6))
for i in range(3):
    plt.scatter(X_umap[y == i, 0], X_umap[y == i, 1], label=iris.target_names[i])
plt.title("UMAP sur Iris")
plt.legend()
plt.savefig('umap_iris.png')

print("\nVisualisations sauvegardées dans ")
