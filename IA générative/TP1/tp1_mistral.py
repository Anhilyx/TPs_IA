import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_mistralai.chat_models import ChatMistralAI
from langchain_core.messages import HumanMessage

# Robustly load environment variables from .env file at the repository root
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=env_path)

# Securely retrieve configuration from the environment
api_key = os.getenv("MISTRAL_API_KEY")

llm = ChatMistralAI(
    model="mistral-large-2411",
    temperature=0.7,
    api_key=api_key
)

message = HumanMessage(content="Quelle est la capitale de l'Albanie ?")
try:
    response = llm.invoke([message])
    print("Réponse :")
    print(response.content)

    # Exercise 3.1: Inspect usage metadata
    if hasattr(response, 'usage_metadata'):
        print("\nMétadonnées d'utilisation :")
        print(response.usage_metadata)
except Exception as e:
    print(f"L'invocation a échoué (vérifiez votre clé MISTRAL_API_KEY) : {e}")
