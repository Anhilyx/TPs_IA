import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Point
import geodatasets

# --- Partie 1 : Premiers pas avec GeoPandas ---
try:
    # Use geodatasets to load the naturalearth_lowres dataset reliably
    path = geodatasets.get_path("naturalearth.lowres")
    world = gpd.read_file(path)
    print("Dataset naturalearth_lowres chargé avec succès via geodatasets.")
except Exception as e:
    print(f"Erreur lors du chargement via geodatasets: {e}")
    # Fallback to a common direct URL
    url = "https://raw.githubusercontent.com/datasets/geo-boundaries-world-110m/master/countries.geojson"
    world = gpd.read_file(url)
    print("Dataset chargé via URL de secours.")

if not world.empty:
    print("5 premières lignes du monde :")
    print(world.head())

    # Exploration
    europe = world[world['continent'] == "Europe"]
    france = world[world['name'] == "France"]

    # Projection métrique (Lambert-93 pour la France)
    if not france.empty:
        france_2154 = france.to_crs(epsg=2154)
        print("France reprojetée en EPSG:2154.")

# --- Partie 4 : Création de géométries ---
data = {
    'Ville': ['Paris', 'Lyon', 'Marseille', 'Toulouse', 'Bordeaux'],
    'Longitude': [2.3522, 4.8357, 5.3698, 1.4442, -0.5792],
    'Latitude': [48.8566, 45.7640, 43.2965, 43.6047, 44.8378]
}
geometry = [Point(xy) for xy in zip(data['Longitude'], data['Latitude'])]
villes = gpd.GeoDataFrame(data, crs="EPSG:4326", geometry=geometry)

# --- Partie 8 : Cartographie ---
if not world.empty:
    fig, ax = plt.subplots(figsize=(10, 6))
    world.plot(ax=ax, color='lightgrey')
    villes.plot(ax=ax, color='red', markersize=10)
    plt.title("Carte du monde avec villes françaises")
    plt.savefig('carte_monde.png')
    print("Carte sauvegardée dans le dossier local.")
