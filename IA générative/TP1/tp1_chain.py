import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai.chat_models import ChatMistralAI

# Robustly load environment variables from .env file at the repository root
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=env_path)

model = ChatMistralAI(
    model="mistral-large-2411",
    temperature=0,
    api_key=os.getenv("MISTRAL_API_KEY")
)

prompt = ChatPromptTemplate.from_template(
    "Fais-moi une blague sur le sujet : {sujet}"
)
output_parser = StrOutputParser()

chain = prompt | model | output_parser

# Exercise 4.1: Dynamic input
user_input = "pompier, police, informatique"
sujets = [s.strip() for s in user_input.split(",") if s.strip()]

for sujet in sujets:
    print(f"Sujet : {sujet}")
    try:
        print(chain.invoke({"sujet": sujet}))
    except Exception as e:
        print(f"Erreur d'invocation : {e}")
    print("-" * 10)
