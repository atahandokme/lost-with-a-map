"""Every prompt used in the paper (Table 6 and Appendix F.1), in one place.

Two prompt families exist. The *plain prompt* is the chat template with one system sentence and
the dialogue as the user message. The *search prompt* adds the SEARCH instruction and two more
system sentences. Version 2 of the SEARCH instruction lists the slot name ``name``; version 1 is
identical without it. Section 3 and Section 4.1 use the plain prompt, the binding behavior test
and Sections 4.2 and 5.1 use search prompt v1, and Sections 5.2 and 6 use search prompt v2.
"""
from __future__ import annotations

SYSTEM = "You are a helpful assistant for a task-oriented conversation about travel, dining and accommodation."
FORMAT = (" Reply in plain conversational sentences. Do not use markdown, lists, headings, "
          "bullet points or numbering.")
ANSWER = (" Respond with the dialogue action needed for the task and explicitly provide any "
          "attributes requested by the user when available.")
SEARCH_SYSTEM = SYSTEM + FORMAT + ANSWER      # system message of the closed-loop search prompt

DIALOGUE_PREFIX = "[DIALOGUE]\n"
SEARCH_V1 = ("\n\n[SEARCH]\nWrite the search constraints for the user's current request on one line as "
             "slot: value pairs separated by semicolons, using only what the user has told you. "
             "Begin with domain, chosen from hotel, restaurant, attraction. Then use only these slot "
             "names: area, pricerange, food, type, stars, parking, internet. Use the user's own words "
             "for the values.\n")
SEARCH_V2 = SEARCH_V1.replace("parking, internet. Use", "parking, internet, name. Use")
SEARCH = {"v1": SEARCH_V1, "v2": SEARCH_V2}
RESPONSE = "\n\n[DATABASE]\n{db}\n\n[SYSTEM RESPONSE]"

STATE = ("\n\n[STATE] Write the user's current state for the domain as one JSON object. "
         "Allowed keys: {slots}. Include key/slots and values. Output only the JSON object.")

WINDOW_LINES = 64        # dialogue lines shown to the model
QUERY_TOKENS = 40        # generation budget of a search query
RESPONSE_TOKENS = 224    # generation budget of a system response
STATE_TOKENS = 96        # generation budget of a Prompted DST state
FORCING_TOKENS = 12      # generation budget after a forced slot key
MAX_TURNS = 30

# Slot wording used in the confirmation line of the blocking and substitution experiments.
SLOT_PHRASE = {"pricerange": "price range", "area": "area", "food": "type of food", "type": "type",
               "stars": "star rating", "internet": "internet requirement",
               "parking": "parking requirement", "name": "name", "day": "day",
               "departure": "departure", "destination": "destination"}


def window(lines):
    """The last 64 dialogue lines, joined by newlines."""
    return "\n".join(lines[-WINDOW_LINES:])


def search_user_message(lines, version="v2"):
    """User message of the search prompt for a dialogue given as ``User:``/``System:`` lines."""
    return DIALOGUE_PREFIX + window(lines) + SEARCH[version]


def response_user_message(lines, db_text):
    return DIALOGUE_PREFIX + window(lines) + RESPONSE.format(db=db_text)


def confirmation_line(domain, slot):
    """Appended after the dialogue in Section 4.1; the next token is scored."""
    return f"\nSystem: To confirm, the {domain} {SLOT_PHRASE.get(slot, slot)} you asked for is"


def value_prefix(domain, slot):
    """Start of the model's turn when a value is scored given its key (emission position,
    conditional value margin)."""
    return f"domain: {domain}; {slot}:"


def forcing_suffix(slot):
    """Appended to the model's own draft in slot forcing."""
    return f"; {slot}:"


def sgd_question(service, slot):
    """Appended after the dialogue in the SGD lag analysis (Section 4.3)."""
    name = service.split("_")[0].lower()
    return (f"\n\nQuestion: in the {name} request above, what is the current "
            f"value of \"{slot.replace('_', ' ')}\"? Reply with the value only, or \"none\" if it has not been specified.\n"
            "Answer:")


def chat(tokenizer, system, user):
    """Format a system and a user message with the model's chat template and open the reply.

    Templates that reject a system message fall back to a plain concatenation, as in the paper's
    runs.
    """
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"{system}\n\n{user}\n"


QUERY_STOPS = ("\nUser:", "\nSystem:", "\n[", "User:", "System:")


def clean_generation(text):
    """Cut a generated query at the first sign of a new dialogue line, then strip."""
    for stop in QUERY_STOPS:
        i = text.find(stop)
        if i > 0:
            text = text[:i]
    return text.strip()
