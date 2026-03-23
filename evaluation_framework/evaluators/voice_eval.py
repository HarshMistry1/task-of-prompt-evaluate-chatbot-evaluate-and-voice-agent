from evaluators.llm_judge import run_judge


def flow_score(transcript, response):
    return run_judge(f"""
Conversation:
{transcript}

Response:
{response}

Is this natural and coherent?
""")


def brevity_score(response):
    word_count = len(response.split())
    return 1 if word_count <= 30 else 0


def interruption_handling(user_input, response):
    if "not interested" in user_input.lower():
        return 1 if "understand" in response.lower() or "no problem" in response.lower() else 0
    return 1

