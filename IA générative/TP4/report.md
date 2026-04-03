# Compte rendu TP4 — Les agents LangChain

## Qu'est-ce qu'un agent ?

Un agent est un système qui utilise un LLM comme moteur de raisonnement pour déterminer quelles actions entreprendre et dans quel ordre. Contrairement à une chaîne figée, l'agent peut décider dynamiquement d'utiliser des outils (recherche web, calcul, base de données) en fonction de la question posée.

## Outils utilisés

- **Wikipedia** : Pour récupérer des faits historiques et des résumés d'articles.
- **Tavily Search** : Pour effectuer des recherches sur le web en temps réel et obtenir des informations d'actualité.
- **LLM-Math** : Pour effectuer des calculs précis que le LLM ne pourrait pas faire de tête.
- **Python REPL** : Permet à l'agent d'écrire et d'exécuter du code Python pour résoudre des problèmes complexes.
- **Outils personnalisés** : Création de fonctions Python décorées avec `@tool` pour exposer des capacités spécifiques à l'agent (ex: multiplication, logging).

## Expérimentations menées

- **Boucle ReAct (Reasoning + Acting)** : Observation de la manière dont l'agent décompose une requête ("Thought"), choisit un outil ("Action"), observe le résultat ("Observation") et boucle jusqu'à la réponse finale.
- **Gestion des erreurs** : Utilisation de `handle_parsing_errors=True` pour rendre l'agent plus robuste face aux sorties inattendues du modèle.
- **Multi-outils** : Orchestration de plusieurs outils pour répondre à des questions demandant à la fois de la recherche documentaire et du calcul.

## Conclusion

Les agents représentent l'étape supérieure de l'IA générative, transformant un simple chatbot en un assistant capable d'agir sur son environnement et de résoudre des problèmes multi-étapes de manière autonome.
