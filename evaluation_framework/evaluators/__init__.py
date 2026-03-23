from .email_eval import (
    personalization_score,
    cta_presence,
    spam_score,
    reply_intent,
    hallucination_score
)

from .whatsapp_eval import (
    objection_score,
    engagement_score,
    opt_out_respect
)

from .voice_eval import (
    flow_score,
    brevity_score,
    interruption_handling
)

__all__ = [
    # Email
    "personalization_score",
    "cta_presence",
    "spam_score",
    "reply_intent",
    "hallucination_score",

    # WhatsApp
    "objection_score",
    "engagement_score",
    "opt_out_respect",

    # Voice
    "flow_score",
    "brevity_score",
    "interruption_handling"
]