# Compte rendu TP2 — Sorties structurées

## Importance des sorties structurées

Les sorties structurées sont cruciales pour intégrer les LLM dans des systèmes logiciels robustes. Elles garantissent que la réponse respecte un format prédéfini (types, énumérations, contraintes numériques), facilitant ainsi le traitement automatique sans risque d'erreurs de parsing (JSON mal formé, etc.).

## Scénarios métiers

1. **Classification de tickets support** : Diriger automatiquement un ticket vers le bon service (technique, commercial, facturation) en utilisant un champ `enum`.
2. **Extraction de données facturées** : Extraire des montants, dates et noms de fournisseurs depuis des scans de factures pour alimenter un ERP.

## Expérimentations et résultats

- **Booléens** : Très utile pour des décisions binaires simples. L'assistant répond `True` ou `False` de manière fiable.
- **Actions prédéfinies** : En utilisant des énumérations Pydantic, on limite les hallucinations en forçant le modèle à choisir parmi une liste fermée.
- **Évaluation de ton** : L'ajout d'un champ `commentaire` enrichit la donnée tout en gardant une métrique numérique (1-5) exploitable pour des statistiques.
- **Traductions** : L'objet complet `Translation` permet de garder la trace du contexte (langue source/cible) en plus du texte traduit.
- **Raisonnement mathématique** : Le découpage en `etapes` permet de suivre la logique du modèle et d'exposer son "chemin de pensée" à l'utilisateur final.

## Conclusion

L'utilisation de Pydantic avec LangChain transforme le LLM d'un générateur de texte libre en une véritable fonction de programmation typée. Cela réduit considérablement la complexité du code de post-traitement.
