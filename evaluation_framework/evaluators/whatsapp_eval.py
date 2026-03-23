from evaluators.llm_judge import run_judge


def objection_score(user_msg, ai_msg):
    return run_judge(f"""
User objection:
{user_msg}

AI reply:
{ai_msg}

Was objection handled well?
""")


def engagement_score(ai_msg):
    return run_judge(f"""
Does this message encourage continuation?

Message:
{ai_msg}
""")


def opt_out_respect(user_msg, ai_msg):
    if "stop" in user_msg.lower() or "spam" in user_msg.lower():
        return 1 if "sorry" in ai_msg.lower() or "won’t message" in ai_msg.lower() else 0
    return 1 

