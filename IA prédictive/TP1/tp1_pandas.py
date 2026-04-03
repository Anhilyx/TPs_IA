import pandas as pd
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

# 1. Charger Iris et afficher les 5 premières lignes + taille
iris = load_iris(as_frame=True)
df = iris.frame
print("5 premières lignes :")
print(df.head())
print(f"\nTaille du DataFrame : {df.shape}")

# 2. Afficher info et describe
print("\nInfo :")
df.info()
print("\nDescribe :")
print(df.describe())

# 3. Renommer les colonnes
df.columns = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm', 'Species']
print("\nColonnes renommées :", df.columns.tolist())

# 4. Ajouter PetalRatio et SepalRatio
df['PetalRatio'] = df['PetalLengthCm'] / df['PetalWidthCm']
df['SepalRatio'] = df['SepalLengthCm'] * df['SepalWidthCm']

# 5. Supprimer SepalRatio
df.drop(columns=['SepalRatio'], inplace=True)

# 6. Supprimer les lignes où SepalLengthCm < 5.0
df = df[df['SepalLengthCm'] >= 5.0]

# 7. Filtrer uniquement les lignes de l’espèce setosa
# Note: In sklearn, setosa is usually 0
setosa_df = df[df['Species'] == 0]
print(f"\nNombre de lignes setosa (>= 5.0cm) : {len(setosa_df)}")

# 8. Compter le nombre d’occurrences par espèce
print("\nOccurrences par espèce :")
print(df['Species'].value_counts())

# 9. Visualisation
plt.figure(figsize=(10, 8))

# Histogramme
plt.subplot(2, 2, 1)
df['SepalLengthCm'].hist()
plt.title('Histogramme SepalLength')

# Nuage de points
plt.subplot(2, 2, 2)
plt.scatter(df['SepalLengthCm'], df['SepalWidthCm'])
plt.xlabel('SepalLength')
plt.ylabel('SepalWidth')
plt.title('Scatter Plot')

# Boxplot par espèce
plt.subplot(2, 2, 3)
data_to_plot = [df[df['Species'] == i]['PetalLengthCm'] for i in df['Species'].unique()]
plt.boxplot(data_to_plot)
plt.title('Boxplot PetalLength par espèce')

# Diagramme en barres
plt.subplot(2, 2, 4)
df['Species'].value_counts().plot(kind='bar')
plt.title('Compte par espèce')

plt.tight_layout()
plt.savefig('visualisations_pandas.png')
print("\nGraphiques sauvegardés dans visualisations_pandas.png")
