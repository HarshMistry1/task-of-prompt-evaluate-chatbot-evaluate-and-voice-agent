from langchain_classic.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from llm_config import get_llm

llm = get_llm()

prompt = PromptTemplate(
    input_variables=["history", "message"],
    template="""
Conversation:
{history}

User: {message}

Reply:
- Short
- Handle objection
- Ask follow-up
"""
)

# New whatsapp function chain system
whatsapp_chain = LLMChain(llm=llm, prompt=prompt)

