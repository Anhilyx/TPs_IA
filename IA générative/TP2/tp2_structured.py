import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai.chat_models import ChatMistralAI

# Robustly load environment variables from root
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=env_path)

llm = ChatMistralAI(
    model="mistral-large-2411",
    temperature=0,
    api_key=os.getenv("MISTRAL_API_KEY")
)

# --- Étape 2 : Réponse booléenne ---
class Answer(BaseModel):
    answer: bool

prompt_bool = ChatPromptTemplate.from_messages([
    ("system", "Tu es un assistant chargé de répondre un booléen (True ou False) à la question d'un utilisateur."),
    ("human", "{question}")
])

chain_bool = prompt_bool | llm.with_structured_output(schema=Answer)

# --- Étape 3 : Choisir une action ---
tasks = ["Répondre à une nouvelle question", "Fournir plus d'éléments à la question précédente", "Demander une clarification"]
class NextTask(BaseModel):
    action: str = Field(
        ...,
        description="La prochaine action à mener",
        json_schema_extra={"enum": tasks}
    )

prompt_action = ChatPromptTemplate.from_messages([
    ("system", "Tu es un assistant chargé de classifier la demande d'un utilisateur. Détermine la prochaine action."),
    ("human", "{text}")
])
chain_action = prompt_action | llm.with_structured_output(schema=NextTask)

if __name__ == "__main__":
    print("Test de structured output with Mistral:")
    try:
        # Test bool
        print("\nTest Booléen : 'Noël est en hiver'")
        print(chain_bool.invoke({"question": "Noël est en hiver"}))

        # Test Action
        print("\nTest Action : 'Peux-tu m'en dire plus'")
        print(chain_action.invoke({"text": "Peux-tu m'en dire plus"}))
    except Exception as e:
        print(f"L'invocation a échoué (vérifiez votre clé MISTRAL_API_KEY) : {e}")
