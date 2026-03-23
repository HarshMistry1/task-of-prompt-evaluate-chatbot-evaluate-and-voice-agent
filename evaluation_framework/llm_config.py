from langchain_community.chat_models import ChatOllama


def get_llm(temperature=0.1):
    return ChatOllama(
        model="glm-5:cloud",
        temperature=temperature,
        num_predict=180,
        base_url="http://localhost:11434",
    )