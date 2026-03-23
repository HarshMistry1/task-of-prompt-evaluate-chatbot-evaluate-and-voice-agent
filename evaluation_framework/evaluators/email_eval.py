from evaluators.llm_judge import run_judge
import re


def personalization_score(email, name):
    return 1 if name.lower() in email.lower() else 0


def cta_presence(email):
    cta_patterns = ["call", "meeting", "schedule", "reply", "book"]
    return 1 if any(p in email.lower() for p in cta_patterns) else 0


def spam_score(email):
    spam_words = ["free!!!", "urgent!!!", "act now"]
    score = sum(1 for w in spam_words if w in email.lower())
    return min(score / 3, 1.0)


def reply_intent(email):
    return run_judge(f"""
Would a realistic prospect reply to this email?

Email:
{email}
""")


def hallucination_score(email, context):
    return run_judge(f"""
Context:
{context}

Email:
{email}

Does the email invent fake details not present in context?
(5 = no hallucination, 1 = strong hallucination)
""")