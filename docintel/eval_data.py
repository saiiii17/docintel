"""Eval corpus and labeled question set for the RAGAS harness (eval.py).

The corpus has deliberate coverage GAPS, not just deliberate coverage — e.g.
shipping.txt only covers domestic shipping, security.txt never mentions data
deletion requests, contact.txt never mentions phone support. Those gaps are
what make the "partially answerable" questions below actually test the
partial-answer behavior instead of just being full questions in disguise: a
question can only exercise "answer what's covered, flag what's missing" if
something is genuinely, verifiably missing from the source material.

Questions are phrased the way a real user would type them — contractions,
indirection, occasional imprecision — not lifted from the corpus text
verbatim. A question that reuses the source document's exact wording tests
almost nothing; retrieval doesn't have to work hard to match "refund policy"
against a document titled, in effect, "refund policy."
"""

EVAL_CORPUS = {
    "billing.txt": (
        "Our refund policy allows returns within 30 days of purchase. Refunds "
        "are processed to the original payment method within 5-7 business "
        "days. Subscriptions can be cancelled anytime from the Billing page, "
        "effective at the end of the current billing cycle — there are no "
        "prorated refunds for partial months."
    ),
    "shipping.txt": (
        "Standard domestic shipping takes 3-5 business days. Express domestic "
        "shipping arrives next day if ordered before 2pm local time. Tracking "
        "numbers are emailed once your order leaves the warehouse."
    ),
    "account_help.txt": (
        "To reset your password, go to Settings then Security and click "
        "'Reset password'. You'll receive a recovery email with a link valid "
        "for 24 hours. Two-factor authentication adds an extra login step "
        "using an authenticator app."
    ),
    "errors.txt": (
        "ERR_2043 indicates a gateway timeout when the payment service takes "
        "too long to respond. Retry the request after a few seconds. If it "
        "persists across multiple attempts, it usually means the upstream "
        "payment provider is degraded, not a problem with your account."
    ),
    "security.txt": (
        "All customer data is encrypted at rest using AES-256 and in transit "
        "using TLS 1.2 or higher. Access to production data is restricted to "
        "on-call engineers and logged for audit purposes."
    ),
    "api_docs.txt": (
        "The API allows 100 requests per minute per API key. Requests above "
        "this limit receive a 429 response with a Retry-After header. "
        "Authenticate by sending your API key in the Authorization header as "
        "'Bearer <key>'."
    ),
    "loyalty.txt": (
        "The rewards program earns 1 point per $1 spent. Points can be "
        "redeemed in increments of 100 points for a $5 account credit. "
        "Points expire 12 months after the purchase that earned them."
    ),
    "contact.txt": (
        "Support is available Monday through Friday, 9am to 6pm Eastern "
        "Time, via email and live chat. Typical first-response time is under "
        "4 hours during business hours."
    ),
}


# category: "full" (fully answerable), "partial" (answerable in part — the
# corpus has a real, verifiable gap), or "out_of_scope" (nothing in the
# corpus is relevant — the refusal path should fire).
EVAL_QUESTIONS = [
    # --- fully answerable ---
    {"question": "How many days do I have to return something for a refund?",
     "ground_truth": "You have 30 days from the purchase date to return an item for a refund.",
     "category": "full"},
    {"question": "If I cancel my subscription, do I get money back for the rest of the month?",
     "ground_truth": "No — cancellation takes effect at the end of the current billing cycle, and there are no prorated refunds for partial months.",
     "category": "full"},
    {"question": "How long does standard shipping usually take?",
     "ground_truth": "Standard domestic shipping takes 3-5 business days.",
     "category": "full"},
    {"question": "Can I get my order the next day if I order in the morning?",
     "ground_truth": "Yes — express domestic shipping arrives next day if ordered before 2pm local time.",
     "category": "full"},
    {"question": "I forgot my password, how do I get back into my account?",
     "ground_truth": "Go to Settings then Security and click 'Reset password' — you'll get a recovery email with a link valid for 24 hours.",
     "category": "full"},
    {"question": "What app do I need for two-factor login?",
     "ground_truth": "Two-factor authentication uses an authenticator app for the extra login step.",
     "category": "full"},
    {"question": "My payment failed with something called ERR_2043, what does that mean?",
     "ground_truth": "ERR_2043 is a gateway timeout — the payment service took too long to respond. Retry after a few seconds; if it keeps happening, it's usually the upstream payment provider being degraded, not an account problem.",
     "category": "full"},
    {"question": "Is my data encrypted?",
     "ground_truth": "Yes — customer data is encrypted at rest with AES-256 and in transit with TLS 1.2 or higher.",
     "category": "full"},
    {"question": "How many API calls am I allowed to make per minute?",
     "ground_truth": "100 requests per minute per API key; going over that returns a 429 with a Retry-After header.",
     "category": "full"},
    {"question": "How do I authenticate to the API?",
     "ground_truth": "Send your API key in the Authorization header as 'Bearer <key>'.",
     "category": "full"},
    {"question": "How many points do I earn per dollar I spend?",
     "ground_truth": "1 point per $1 spent.",
     "category": "full"},
    {"question": "Do my reward points ever expire?",
     "ground_truth": "Yes, points expire 12 months after the purchase that earned them.",
     "category": "full"},
    {"question": "What are your support hours?",
     "ground_truth": "Monday through Friday, 9am to 6pm Eastern Time, via email and live chat.",
     "category": "full"},
    {"question": "Can I cancel my subscription anytime, and will I get a partial refund for the days I didn't use?",
     "ground_truth": "You can cancel anytime, effective at the end of the current billing cycle. There's no prorated refund for partial months.",
     "category": "full"},

    # --- partially answerable (the corpus has a real, specific gap) ---
    {"question": "What's the refund policy, and how long does international shipping take?",
     "ground_truth": "Refunds are allowed within 30 days of purchase, processed to the original payment method within 5-7 business days. International shipping time is not covered in the documentation, which only describes domestic shipping.",
     "category": "partial"},
    {"question": "How do I reset my password, and does 2FA work over SMS?",
     "ground_truth": "Password reset is via Settings > Security > Reset password, with a 24-hour recovery link. Whether 2FA supports SMS isn't specified — the documentation only describes an authenticator app.",
     "category": "partial"},
    {"question": "What's the API rate limit, and is there a higher limit for enterprise customers?",
     "ground_truth": "The rate limit is 100 requests per minute per API key. Whether enterprise customers get a higher limit isn't specified in the documentation.",
     "category": "partial"},
    {"question": "Is my data encrypted, and can I request my data be deleted?",
     "ground_truth": "Data is encrypted at rest (AES-256) and in transit (TLS 1.2+). The documentation doesn't say anything about requesting data deletion.",
     "category": "partial"},
    {"question": "What's your support email response time, and do you offer phone support?",
     "ground_truth": "Typical first-response time is under 4 hours during business hours (Mon-Fri, 9am-6pm ET) via email and chat. Phone support isn't mentioned in the documentation.",
     "category": "partial"},
    {"question": "How do reward points get redeemed, and can they be transferred to another account?",
     "ground_truth": "Points redeem in increments of 100 for a $5 account credit. Whether points can be transferred to another account isn't specified.",
     "category": "partial"},
    {"question": "What causes a gateway timeout error, and is there a way to get notified automatically when it happens?",
     "ground_truth": "A gateway timeout (ERR_2043) happens when the payment service is slow to respond, usually due to the upstream provider being degraded. The documentation doesn't mention any automatic notification option.",
     "category": "partial"},

    # --- out of scope: nothing in the corpus is relevant ---
    {"question": "Who is the CEO of this company?",
     "ground_truth": "I don't have that information in the documents.",
     "category": "out_of_scope"},
    {"question": "Can I pay my subscription in Bitcoin?",
     "ground_truth": "I don't have that information in the documents.",
     "category": "out_of_scope"},
    {"question": "What's the weather like where your headquarters is?",
     "ground_truth": "I don't have that information in the documents.",
     "category": "out_of_scope"},
    {"question": "Do you have a mobile app for iPad?",
     "ground_truth": "I don't have that information in the documents.",
     "category": "out_of_scope"},
    {"question": "What's your company's stock ticker symbol?",
     "ground_truth": "I don't have that information in the documents.",
     "category": "out_of_scope"},
    {"question": "Can you recommend a good recipe for banana bread?",
     "ground_truth": "I don't have that information in the documents.",
     "category": "out_of_scope"},
]
