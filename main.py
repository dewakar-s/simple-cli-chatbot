import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

AZURE_API_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_ENDPOINT = os.getenv("ENDPOINT_URL")
DEPLOYMENT_NAME = os.getenv("DEPLOYMENT_NAME")
API_VERSION = "2025-03-01-preview"

if not all([AZURE_API_KEY, AZURE_ENDPOINT, DEPLOYMENT_NAME]):
    print("❌ ERROR: Missing required environment variables (AZURE_OPENAI_KEY, ENDPOINT_URL, or DEPLOYMENT_NAME).")
    exit()

try:
    llm = AzureChatOpenAI(
        azure_endpoint=AZURE_ENDPOINT, 
        openai_api_key=AZURE_API_KEY,
        openai_api_version=API_VERSION,
        azure_deployment=DEPLOYMENT_NAME,
        temperature=0.7,
    )
    print("✅ AzureChatOpenAI initialized successfully.")

except Exception as e:
    print(f"❌ Error initializing AzureChatOpenAI: {e}")
    print("Hint: Please check the values of your endpoint, deployment name, and the hardcoded API_VERSION against the Azure portal.")
    exit()



conversation_history = [
    SystemMessage(content="You are a helpful and concise AI assistant."),
]

print("\n--- CLI Chat Application Started ---")
print("Type 'quit' or 'exit' to end the session.")
print("------------------------------------\n")

while True:
    user_input = input("You: ")

    if user_input.lower() in ["quit", "exit"]:
        print("\n👋 Ending chat session. Goodbye!")
        break

    if not user_input.strip():
        continue

    conversation_history.append(HumanMessage(content=user_input))

    try:
        response = llm.invoke(conversation_history)
        bot_response = response.content
        print(f"AI: {bot_response}")
        conversation_history.append(response)

    except Exception as e:
        print(f"\n❌ An error occurred during the API call: {e}")
        conversation_history.pop() 
        print("Please try your question again.")