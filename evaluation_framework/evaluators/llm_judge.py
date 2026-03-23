from langchain_classic.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from llm_config import get_llm


llm = get_llm(temperature=0.0)

judge_prompt = PromptTemplate(
    input_variables=["criteria"],
    template="""
You are an evaluator.

{criteria}

Return ONLY a number from 1 to 5.
Do not explain.
"""
)

judge_chain = LLMChain(llm=llm, prompt=judge_prompt)


# New judge function to detect the score
def run_judge(criteria):
    response = judge_chain.run(criteria=criteria).strip()
    
    # Robust parsing
    try:
        return int(response)
    except:
        # fallback if model misbehaves
        import re
        match = re.search(r"[1-5]", response)
        return int(match.group()) if match else 3
    
    