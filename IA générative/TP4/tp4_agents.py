import os
from pathlib import Path
from dotenv import load_dotenv
from langchainhub import Client
from langchain.agents import create_react_agent, AgentExecutor
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_mistralai.chat_models import ChatMistralAI

# Robustly load environment variables from root
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=env_path)

def test_react_agent():
    print("\n--- ReAct Agent with Mistral ---")
    llm = ChatMistralAI(
        model="mistral-large-2411",
        temperature=0,
        api_key=os.getenv("MISTRAL_API_KEY")
    )
    try:
        # Note: Tavily requires TAVILY_API_KEY if used
        # For this logic test, we focus on setup
        search = TavilySearchResults(max_results=2)
        tools = [search]

        hub_client = Client()
        prompt = hub_client.pull("hwchase17/react")

        agent = create_react_agent(llm, tools, prompt)
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

        print("ReAct Agent ready with Mistral.")
    except Exception as e:
        print(f"Agent setup failed: {e}")

if __name__ == "__main__":
    test_react_agent()
