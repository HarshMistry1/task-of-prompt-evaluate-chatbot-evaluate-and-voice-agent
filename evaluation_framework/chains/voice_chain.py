from langchain_classic.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from llm_config import get_llm

llm = get_llm()

prompt = PromptTemplate(
    input_variables=["transcript", "input"],
    template="""
Live sales call:

{transcript}

User: {input}

Respond:
- Max 2 sentences
- Natural tone
- Respect time
"""
)

# New voice chain function

voice_chain = LLMChain(llm=llm, prompt=prompt)

