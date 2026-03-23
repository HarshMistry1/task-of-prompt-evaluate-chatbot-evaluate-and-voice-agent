from langchain_classic.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from llm_config import get_llm

llm = get_llm(temperature=0.7)

prompt = PromptTemplate(
    input_variables=["name", "company", "context"],
    template="""
Write a personalized cold email.

Prospect: {name}, {company}
Context: {context}

Constraints:
- Max 120 words
- Clear CTA
- No spam tone
"""
)

# New chain of mail system

email_chain = LLMChain(llm=llm, prompt=prompt)
