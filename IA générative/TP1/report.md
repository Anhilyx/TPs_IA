# Compte rendu TP1 — Premiers pas avec la génération de texte

## Compréhension de LangChain et Mistral

LangChain est un framework puissant qui permet d'orchestrer différents modèles de langage de manière agnostique. Il facilite la création de chaînes complexes (Prompts -> Modèle -> Parsers) et l'intégration d'outils externes. Mistral AI propose des modèles performants (comme `mistral-large`) accessibles via API, offrant une alternative solide aux modèles d'OpenAI.

## Expérimentations menées

1. **Invocation simple** : Utilisation de `ChatMistralAI` pour poser des questions simples. L'inspection de `usage_metadata` a permis de voir la consommation de tokens.
2. **Paramétrage** : La modification de la `temperature` a montré une influence directe sur la créativité et la variabilité des réponses.
3. **Chaînes et Prompts** : Mise en place d'un pipeline structuré utilisant des templates de prompt. J'ai expérimenté avec des entrées dynamiques et des sorties formatées (JSON).
4. **Prompts hiérarchisés** : Utilisation de messages `system` pour définir le comportement du modèle (ex: rédacteur technique, ton humoristique).

## Coûts observés

Pour une requête typique (≈ 20 tokens en entrée, ≈ 50 tokens en sortie) :
- Input cost: 20 * $2 / 1M = $0.00004
- Output cost: 50 * $6 / 1M = $0.0003
- **Total** : ≈ $0.00034 par requête.
Ces coûts sont très faibles pour du prototypage mais doivent être surveillés pour des applications à grande échelle.

## Axes d'amélioration et applications futures

- **RAG (Retrieval Augmented Generation)** : Intégrer une base de connaissances externe pour réduire les hallucinations.
- **Agents** : Permettre au modèle d'utiliser des outils (recherche web, calculatrice) pour résoudre des problèmes complexes.
- **Optimisation des prompts** : Utiliser des techniques de Few-Shot prompting pour améliorer la précision des sorties structurées.
