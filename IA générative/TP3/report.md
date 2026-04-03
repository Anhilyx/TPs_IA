# Compte rendu TP3 — Systèmes RAG et bases vectorielles

## Représentation sémantique du texte

L'utilisation d'embeddings permet de passer d'une recherche par mots-clés (BoW) à une recherche par concept (sémantique). Alors que le BoW échoue face aux synonymes ou aux changements de tournure, les modèles Transformers capturent le contexte et la signification profonde des phrases, rendant la recherche beaucoup plus robuste.

## Architecture RAG (Retrieval-Augmented Generation)

Le RAG combine le pouvoir de génération des LLM avec la précision d'un système de recherche documentaire.
1. **Indexation** : Les documents sont découpés en fragments (chunks), convertis en vecteurs (embeddings) et stockés dans un Vector Store (ex: FAISS).
2. **Récupération (Retrieval)** : La question de l'utilisateur est vectorisée, et les fragments les plus proches sont extraits de la base.
3. **Génération** : Le LLM utilise ces fragments comme contexte pour formuler une réponse précise et sourcée.

## Expérimentations menées

- **BoW vs Transformers** : Observation de la supériorité des Transformers pour capturer la similarité cosinus entre des phrases partageant un sens mais pas les mêmes mots.
- **Similarité Cosinus** : Implémentation du calcul pour mesurer la distance entre vecteurs.
- **Text Splitting** : Importance du choix de `chunk_size` et `chunk_overlap` pour conserver le contexte sans dépasser les limites de tokens du modèle.
- **Vector Store** : Utilisation de FAISS pour stocker et interroger efficacement un grand nombre de vecteurs.

## Conclusion

Le RAG est la solution privilégiée pour pallier les limites des LLM (hallucinations, connaissances datées) en leur permettant de "consulter" des documents récents ou privés avant de répondre.
