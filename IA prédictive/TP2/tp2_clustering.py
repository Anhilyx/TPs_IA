import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. & 2. Charger le dataset
url = "https://raw.githubusercontent.com/satishgunjal/datasets/master/Mall_Customers.csv"
df = pd.read_csv(url)
print("5 premières lignes :")
print(df.head())

# 3. Exploration
print("\nInfo :")
df.info()
print("\nStatistiques descriptives :")
print(df.describe())

# 4. Renommer les colonnes
df.rename(columns={
    'Annual Income (k$)': 'AnnualIncome',
    'Spending Score (1-100)': 'SpendingScore'
}, inplace=True)
print("\nColonnes :", df.columns.tolist())

# 5. Visualisation initiale
plt.figure(figsize=(8, 6))
plt.scatter(df['AnnualIncome'], df['SpendingScore'])
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Distribution des clients')
plt.savefig('initial_scatter.png')

# 6. Matrice X
X = df.loc[:, ["AnnualIncome", "SpendingScore"]].values

# 7. Méthode du coude
wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 6))
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Méthode du coude')
plt.xlabel('Nombre de clusters k')
plt.ylabel('Inertie')
plt.savefig('elbow_method.png')

# 8. & 9. Entraîner avec k=5
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X)
df['Cluster'] = y_kmeans

print("\nAnalyse des clusters :")
print(df.groupby('Cluster')[['AnnualIncome', 'SpendingScore']].mean())

# 10. Visualisation finale
plt.figure(figsize=(10, 8))
colors = ['red', 'blue', 'green', 'cyan', 'magenta']
for i in range(5):
    plt.scatter(X[y_kmeans == i, 0], X[y_kmeans == i, 1], s=100, c=colors[i], label=f'Cluster {i}')

plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=300, c='yellow', label='Centroids')
plt.title('Segmentation des clients (K-Means)')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.savefig('clusters_final.png')
print("\nRésultats sauvegardés dans le dossier local.")
