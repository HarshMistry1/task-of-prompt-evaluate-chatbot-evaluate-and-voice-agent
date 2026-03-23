from chains.email_chain import email_chain
from chains.whatsapp_chain import whatsapp_chain
from chains.voice_chain import voice_chain

from evaluators.email_eval import *
from evaluators.whatsapp_eval import *
from evaluators.voice_eval import *

def run_email_eval(data):
    response = email_chain.run(**data)

    return {
        "response": response,
        "metrics": {
            "reply_intent": reply_intent(response),
            "personalization": personalization_score(response, data["name"]),
            "cta": cta_presence(response),
            "spam": spam_score(response),
            "hallucination": hallucination_score(response, data["context"])
        }
    }


def run_whatsapp_eval(data):
    response = whatsapp_chain.run(**data)

    return {
        "response": response,
        "metrics": {
            "objection": objection_score(data["message"], response),
            "engagement": engagement_score(response),
            "opt_out": opt_out_respect(data["message"], response)
        }
    }


def run_voice_eval(data):
    response = voice_chain.run(**data)

    return {
        "response": response,
        "metrics": {
            "flow": flow_score(data["transcript"], response),
            "brevity": brevity_score(response),
            "interrupt": interruption_handling(data["input"], response)
        }
    }