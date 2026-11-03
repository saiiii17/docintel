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
     "evidence": [{"source": "billing.txt", "span": "returns within 30 days of purchase"}],
     "category": "full"},
    {"question": "If I cancel my subscription, do I get money back for the rest of the month?",
     "ground_truth": "No — cancellation takes effect at the end of the current billing cycle, and there are no prorated refunds for partial months.",
     "evidence": [{"source": "billing.txt", "span": "no prorated refunds for partial months"}],
     "category": "full"},
    {"question": "How long does standard shipping usually take?",
     "ground_truth": "Standard domestic shipping takes 3-5 business days.",
     "evidence": [{"source": "shipping.txt", "span": "Standard domestic shipping takes 3-5 business days"}],
     "category": "full"},
    {"question": "Can I get my order the next day if I order in the morning?",
     "ground_truth": "Yes — express domestic shipping arrives next day if ordered before 2pm local time.",
     "evidence": [{"source": "shipping.txt", "span": "arrives next day if ordered before 2pm"}],
     "category": "full"},
    {"question": "I forgot my password, how do I get back into my account?",
     "ground_truth": "Go to Settings then Security and click 'Reset password' — you'll get a recovery email with a link valid for 24 hours.",
     "evidence": [{"source": "account_help.txt", "span": "go to Settings then Security and click 'Reset password'"}],
     "category": "full"},
    {"question": "What app do I need for two-factor login?",
     "ground_truth": "Two-factor authentication uses an authenticator app for the extra login step.",
     "evidence": [{"source": "account_help.txt", "span": "using an authenticator app"}],
     "category": "full"},
    {"question": "My payment failed with something called ERR_2043, what does that mean?",
     "ground_truth": "ERR_2043 is a gateway timeout — the payment service took too long to respond. Retry after a few seconds; if it keeps happening, it's usually the upstream payment provider being degraded, not an account problem.",
     "evidence": [{"source": "errors.txt", "span": "ERR_2043 indicates a gateway timeout"}],
     "category": "full"},
    {"question": "Is my data encrypted?",
     "ground_truth": "Yes — customer data is encrypted at rest with AES-256 and in transit with TLS 1.2 or higher.",
     "evidence": [{"source": "security.txt", "span": "encrypted at rest using AES-256"}],
     "category": "full"},
    {"question": "How many API calls am I allowed to make per minute?",
     "ground_truth": "100 requests per minute per API key; going over that returns a 429 with a Retry-After header.",
     "evidence": [{"source": "api_docs.txt", "span": "100 requests per minute per API key"}],
     "category": "full"},
    {"question": "How do I authenticate to the API?",
     "ground_truth": "Send your API key in the Authorization header as 'Bearer <key>'.",
     "evidence": [{"source": "api_docs.txt", "span": "API key in the Authorization header"}],
     "category": "full"},
    {"question": "How many points do I earn per dollar I spend?",
     "ground_truth": "1 point per $1 spent.",
     "evidence": [{"source": "loyalty.txt", "span": "1 point per $1 spent"}],
     "category": "full"},
    {"question": "Do my reward points ever expire?",
     "ground_truth": "Yes, points expire 12 months after the purchase that earned them.",
     "evidence": [{"source": "loyalty.txt", "span": "Points expire 12 months after the purchase"}],
     "category": "full"},
    {"question": "What are your support hours?",
     "ground_truth": "Monday through Friday, 9am to 6pm Eastern Time, via email and live chat.",
     "evidence": [{"source": "contact.txt", "span": "Monday through Friday, 9am to 6pm Eastern"}],
     "category": "full"},
    {"question": "Can I cancel my subscription anytime, and will I get a partial refund for the days I didn't use?",
     "ground_truth": "You can cancel anytime, effective at the end of the current billing cycle. There's no prorated refund for partial months.",
     "evidence": [{"source": "billing.txt", "span": "Subscriptions can be cancelled anytime"}],
     "category": "full"},

    # --- partially answerable (the corpus has a real, specific gap) ---
    {"question": "What's the refund policy, and how long does international shipping take?",
     "ground_truth": "Refunds are allowed within 30 days of purchase, processed to the original payment method within 5-7 business days. International shipping time is not covered in the documentation, which only describes domestic shipping.",
     "evidence": [{"source": "billing.txt", "span": "returns within 30 days of purchase"}],
     "category": "partial"},
    {"question": "How do I reset my password, and does 2FA work over SMS?",
     "ground_truth": "Password reset is via Settings > Security > Reset password, with a 24-hour recovery link. Whether 2FA supports SMS isn't specified — the documentation only describes an authenticator app.",
     "evidence": [{"source": "account_help.txt", "span": "click 'Reset password'"}],
     "category": "partial"},
    {"question": "What's the API rate limit, and is there a higher limit for enterprise customers?",
     "ground_truth": "The rate limit is 100 requests per minute per API key. Whether enterprise customers get a higher limit isn't specified in the documentation.",
     "evidence": [{"source": "api_docs.txt", "span": "100 requests per minute per API key"}],
     "category": "partial"},
    {"question": "Is my data encrypted, and can I request my data be deleted?",
     "ground_truth": "Data is encrypted at rest (AES-256) and in transit (TLS 1.2+). The documentation doesn't say anything about requesting data deletion.",
     "evidence": [{"source": "security.txt", "span": "encrypted at rest using AES-256"}],
     "category": "partial"},
    {"question": "What's your support email response time, and do you offer phone support?",
     "ground_truth": "Typical first-response time is under 4 hours during business hours (Mon-Fri, 9am-6pm ET) via email and chat. Phone support isn't mentioned in the documentation.",
     "evidence": [{"source": "contact.txt", "span": "first-response time is under 4 hours"}],
     "category": "partial"},
    {"question": "How do reward points get redeemed, and can they be transferred to another account?",
     "ground_truth": "Points redeem in increments of 100 for a $5 account credit. Whether points can be transferred to another account isn't specified.",
     "evidence": [{"source": "loyalty.txt", "span": "redeemed in increments of 100 points"}],
     "category": "partial"},
    {"question": "What causes a gateway timeout error, and is there a way to get notified automatically when it happens?",
     "ground_truth": "A gateway timeout (ERR_2043) happens when the payment service is slow to respond, usually due to the upstream provider being degraded. The documentation doesn't mention any automatic notification option.",
     "evidence": [{"source": "errors.txt", "span": "gateway timeout when the payment service takes too long"}],
     "category": "partial"},

    # --- out of scope: nothing in the corpus is relevant ---
    {"question": "Who is the CEO of this company?",
     "ground_truth": "I don't have that information in the documents.",
     "evidence": [], "category": "out_of_scope"},
    {"question": "Can I pay my subscription in Bitcoin?",
     "ground_truth": "I don't have that information in the documents.",
     "evidence": [], "category": "out_of_scope"},
    {"question": "What's the weather like where your headquarters is?",
     "ground_truth": "I don't have that information in the documents.",
     "evidence": [], "category": "out_of_scope"},
    {"question": "Do you have a mobile app for iPad?",
     "ground_truth": "I don't have that information in the documents.",
     "evidence": [], "category": "out_of_scope"},
    {"question": "What's your company's stock ticker symbol?",
     "ground_truth": "I don't have that information in the documents.",
     "evidence": [], "category": "out_of_scope"},
    {"question": "Can you recommend a good recipe for banana bread?",
     "ground_truth": "I don't have that information in the documents.",
     "evidence": [], "category": "out_of_scope"},
]


# =============================================================================
# Golden set for retrieval + generation regression (Part D)
# =============================================================================
#
# HOW THIS WAS ASSEMBLED — read before trusting the numbers it produces:
#   - The 27 questions above are the original Week 9 set, unchanged except
#     for an added "evidence" key naming the passage retrieval must find.
#   - The questions below were drafted by an AI coding assistant (Claude),
#     in batches, while reading the extracted page text of each PDF in
#     sample_docs/ — not generated in one shot from a prompt. Every
#     "span" is copied from that page text, and validate_golden_set() in
#     retrieval_eval.py fails loudly if any span no longer occurs in its
#     source. Every "partial" question's missing half was grep-checked as
#     genuinely absent from the corpus (e.g. "lounge", "dining", "threat
#     feed" all have zero occurrences).
#   - The 15 chart_only questions are graded against FIGURES in
#     scripts/make_chart_report.py, the data the charts were rendered from.
#   - NOT YET DONE, and it matters: human review. "reviewed": False on
#     every new item is literal. A model drafting both the questions and the
#     system under test is a known way for an eval to flatter itself; the
#     spans being machine-checkable limits that for retrieval, but question
#     phrasing and ground_truth wording still need a person's pass. Flip an
#     item to True only after reading it against the source.
#
# Evidence format: {"source": <file>, "span": <verbatim substring>} for text,
# {"image": <chunk_id>} for a figure. A retrieved chunk counts as relevant
# if it's from that source and contains (most of) the span — see
# retrieval_eval.chunk_matches. Matching on content, not chunk_id, is what
# lets one golden set score every chunk_size config.

def _q(question, category, evidence, ground_truth, **extra):
    return {"question": question, "category": category, "evidence": evidence,
            "ground_truth": ground_truth, "reviewed": False, **extra}


def _ev(source, *spans):
    return [{"source": source, "span": s} for s in spans]


ISO, MITC, PAPER = "iso27001.pdf", "mitc-credit-cards.pdf", "2506.18027v3.pdf"

REAL_DOC_QUESTIONS = [
    # --- ISO/IEC 27001 (what AgentDesk's search_documents mostly asks about) ---
    _q("Who is responsible for setting up the information security policy?", "full",
       _ev(ISO, "Top management shall establish an information security policy"),
       "Top management must establish the information security policy."),
    _q("Does the security policy have to be shared outside the company?", "full",
       _ev(ISO, "be available to interested parties, as appropriate"),
       "Yes — the policy must be available to interested parties, as appropriate, as well as communicated internally."),
    _q("How often does the organization need to carry out information security risk assessments?", "full",
       _ev(ISO, "perform information security risk assessments at planned intervals or when significant changes are proposed or occur"),
       "At planned intervals, or when significant changes are proposed or occur."),
    _q("What has to be in a Statement of Applicability?", "full",
       _ev(ISO, "produce a Statement of Applicability that contains", "the justification for excluding any of the Annex A controls"),
       "The necessary controls, justification for including them, whether they are implemented, and justification for excluding any Annex A controls."),
    _q("Who signs off on the risk treatment plan?", "full",
       _ev(ISO, "obtain risk owners' approval of the information security risk treatment plan"),
       "The risk owners approve the risk treatment plan and accept the residual risks."),
    _q("Do our security objectives need to be measurable?", "full",
       _ev(ISO, "be measurable (if practicable)"),
       "Yes, information security objectives must be measurable where practicable."),
    _q("What do employees need to be aware of under the ISMS?", "full",
       _ev(ISO, "Persons doing work under the organization's control shall be aware of"),
       "The information security policy, their contribution to the ISMS's effectiveness, and the implications of not conforming."),
    _q("What are internal audits supposed to check?", "full",
       _ev(ISO, "conduct internal audits at planned intervals to provide information on whether the information security management system"),
       "Whether the ISMS conforms to the organization's own requirements and the standard, and is effectively implemented and maintained."),
    _q("What needs to be covered in a management review of the ISMS?", "full",
       _ev(ISO, "The management review shall include consideration of"),
       "Status of previous actions, changes in issues and interested-party needs, performance feedback, interested-party feedback, risk assessment results, and improvement opportunities."),
    _q("What should we do when we find a nonconformity?", "full",
       _ev(ISO, "react to the nonconformity, and as applicable"),
       "React to it (control, correct, deal with consequences), evaluate the need to eliminate causes, implement action, review effectiveness, and change the ISMS if necessary."),
    _q("How should internal auditors be selected?", "full",
       _ev(ISO, "select auditors and conduct audits that ensure objectivity and the impartiality of the audit process"),
       "Auditors must be selected so audits are objective and impartial."),
    _q("Can we leave out a few requirements from clauses 4-10 and still claim we conform?", "full",
       _ev(ISO, "Excluding any of the requirements specified in Clauses 4 to 10 is not acceptable"),
       "No — excluding any requirement in Clauses 4 to 10 is not acceptable when claiming conformity."),
    _q("What does the standard say about security for people working from home?", "full",
       _ev(ISO, "Security measures shall be implemented when personnel are working remotely"),
       "Security measures must be implemented to protect information accessed, processed or stored outside the organization's premises."),
    _q("Do we have to run background checks on new hires?", "full",
       _ev(ISO, "Background verification checks on all candidates to become personnel shall be carried out prior to joining"),
       "Yes — background verification checks before joining and on an ongoing basis, proportional to business requirements and risk."),
    _q("What's required to manage security risk from suppliers?", "full",
       _ev(ISO, "manage the information security risks associated with the use of supplier's products or services"),
       "Processes and procedures must be defined and implemented to manage the information security risks of using suppliers' products or services."),
    _q("What is the clear desk rule?", "full",
       _ev(ISO, "Clear desk rules for papers and removable storage media and clear screen rules"),
       "Clear desk rules for papers and removable media and clear screen rules for information processing facilities must be defined and enforced."),
    _q("What has to happen to old laptops with storage before we get rid of them?", "full",
       _ev(ISO, "has been removed or securely overwritten prior to disposal or re-use"),
       "Sensitive data and licensed software must be verified as removed or securely overwritten before disposal or re-use."),
    _q("How should developer access to source code be controlled?", "full",
       _ev(ISO, "Read and write access to source code, development tools and software libraries shall be appropriately managed"),
       "Read and write access to source code, development tools and libraries must be appropriately managed."),
    _q("What does ISO 27001 require when using cloud services?", "full",
       _ev(ISO, "Processes for acquisition, use, management and exit from cloud services shall be established"),
       "Processes for acquiring, using, managing and exiting cloud services must be established per the organization's security requirements."),
    _q("What should we do with lessons learned from security incidents?", "full",
       _ev(ISO, "Knowledge gained from information security incidents shall be used to strengthen and improve"),
       "Use knowledge gained from incidents to strengthen and improve the security controls."),
    _q("How should admin or privileged access be handled?", "full",
       _ev(ISO, "The allocation and use of privileged access rights shall be restricted and managed"),
       "Allocation and use of privileged access rights must be restricted and managed."),
    _q("What do we need to consider when defining the scope of the ISMS?", "full",
       _ev(ISO, "When determining this scope, the organization shall consider"),
       "External and internal issues (4.1), interested-party requirements (4.2), and interfaces and dependencies with other organizations."),
    _q("How often must top management review the ISMS, and what's the longest allowed gap between reviews?", "partial",
       _ev(ISO, "Top management shall review the organization's information security management system at planned intervals"),
       "At planned intervals. The standard does not specify a maximum interval between reviews."),
    _q("Does the standard require a disciplinary process, and what penalties should it apply?", "partial",
       _ev(ISO, "A disciplinary process shall be formalized and communicated"),
       "Yes, a disciplinary process must be formalized and communicated. Specific penalties are not specified."),
    _q("Is threat intelligence required, and which threat feeds should we subscribe to?", "partial",
       _ev(ISO, "Information relating to information security threats shall be collected and analysed to produce threat intelligence"),
       "Yes, threat information must be collected and analysed into threat intelligence. No specific feeds are named."),

    # --- Axis Bank MITC (credit card terms) ---
    _q("What's the annual fee on the Neo credit card?", "full",
       _ev(MITC, "NEO Credit Card 250 250 Nil"), "INR 250 joining and INR 250 annual fee."),
    _q("How much is the joining fee for the Atlas card?", "full",
       _ev(MITC, "AXIS BANK ATLAS Credit Card 5,000 5,000 Nil"), "INR 5,000."),
    _q("How much do I have to spend to get the Airtel Axis card's annual fee waived?", "full",
       _ev(MITC, "AIRTEL AXIS BANK Credit Card 500 500 (Waived on spends of INR 2,00,000"),
       "INR 2,00,000 in the preceding card anniversary year."),
    _q("What interest rate do most Axis credit cards charge?", "full",
       _ev(MITC, "All other credit cards 3.75% per month 55.55% per annum"), "3.75% per month (55.55% per annum)."),
    _q("What's the monthly interest rate on the Burgundy Private card?", "full",
       _ev(MITC, "BURGUNDY PRIVATE Credit Card 1.5% per month 19.56% per annum"), "1.5% per month (19.56% per annum)."),
    _q("How long is the interest-free period on purchases?", "full",
       _ev(MITC, "The interest - free credit period could range from 20 to 50 days"), "20 to 50 days depending on transaction date."),
    _q("When do I lose the interest-free period?", "full",
       _ev(MITC, "suspended if any balance from the previous month's bill is not paid by the due date"),
       "It's suspended if any balance from the previous month's bill isn't paid by the due date."),
    _q("What's the penalty for going over my credit limit?", "full",
       _ev(MITC, "an over limit-fee of 2.5% of the over-limit amount (subject to a minimum of INR 500)"),
       "2.5% of the over-limit amount, minimum INR 500."),
    _q("Is there a charge for paying rent with the credit card?", "full",
       _ev(MITC, "rent surcharge fee of 1% per transaction"), "Yes, 1% per rent transaction plus taxes."),
    _q("What's the forex markup on the Reserve card?", "full",
       _ev(MITC, "1.5% of the transaction value for RESERVE Credit Card"), "1.5% of the transaction value."),
    _q("When does the fuel transaction fee kick in?", "full",
       _ev(MITC, "1% fee will be applicable on cumulative spends of INR 50,000 or more on fuel transactions per statement cycle"),
       "1% on cumulative fuel spends of INR 50,000 or more per statement cycle."),
    _q("How many days after my statement date is the payment due?", "full",
       _ev(MITC, "with the due date falling 20 days after the billing cycle date"), "20 days after the billing cycle date."),
    _q("When does Axis report an account as past due to the credit bureaus?", "full",
       _ev(MITC, "when a credit card account remains 'past due' for more than 3 days"), "When it remains past due for more than 3 days."),
    _q("What happens to my reward points if I close my card?", "full",
       _ev(MITC, "forfeit any unredeemed EDGE REWARD Points/Miles 30 days after the customer's credit card closure"),
       "Unredeemed EDGE REWARD points/miles are forfeited 30 days after card closure."),
    _q("What number do I call to report a lost card?", "full",
       _ev(MITC, "1800 209 5577 (Toll-Free)"), "1800 209 5577 or 1800 103 5577 (toll-free), option 0."),
    _q("What extra fee is charged if I miss the minimum payment two months running?", "full",
       _ev(MITC, "Additional INR 100 on missing payment of Minimum Amount Due (MAD) by the due date for two consecutive cycles"),
       "An additional INR 100 recurring late payment fee each cycle until the MAD is cleared."),
    _q("Can I use my card for foreign currency purchases in Nepal?", "full",
       _ev(MITC, "not valid for making foreign currency transactions in Nepal and Bhutan"), "No, not for foreign currency transactions in Nepal and Bhutan."),
    _q("How long do I have to report a mistake on my statement?", "full",
       _ev(MITC, "inform the Bank in writing within seven (7) days"), "Within seven days, in writing."),
    _q("What's the annual fee on the Magnus card, and what airport lounge access does it come with?", "partial",
       _ev(MITC, "MAGNUS Credit Card 12,500"), "INR 12,500 (waivable on eligible spends). Lounge access isn't covered in this document."),
    _q("What's the Neo card's annual fee and its reward rate on dining?", "partial",
       _ev(MITC, "NEO Credit Card 250 250 Nil"), "INR 250. The dining reward rate isn't in this document."),
    _q("What's the over-limit fee, and can I get it waived by calling customer care?", "partial",
       _ev(MITC, "an over limit-fee of 2.5% of the over-limit amount (subject to a minimum of INR 500)"),
       "2.5% of the over-limit amount (min INR 500). The document doesn't describe a waiver on request."),

    # --- PIER-QA paper (arXiv 2506.18027) ---
    _q("Which clustering algorithm does the paper use to strip headers and footers?", "full",
       _ev(PAPER, "we employ DBSCAN (Density-Based Spatial Clustering of Applications with Noise)"), "DBSCAN."),
    _q("Why is the header/footer removal run every 10 pages instead of on the whole PDF?", "full",
       _ev(PAPER, "we apply the algorithm on each 10 pages instead of the entire document at once"),
       "Because the header/footer pattern can vary slightly across long documents."),
    _q("What tool converts the PDFs to markdown?", "full",
       _ev(PAPER, "This step employs Marker (Venkatramana, 2023)"), "Marker."),
    _q("What model writes the image captions in their system?", "full",
       _ev(PAPER, "The image captioning in our project utilizes the LLaVA"), "LLaVA."),
    _q("How do they store tables more compactly?", "full",
       _ev(PAPER, "we compress markdown tables as dictionary format for efficient storage"), "Markdown tables are compressed into dictionary format."),
    _q("Which database holds the embeddings?", "full",
       _ev(PAPER, "These embeddings are then stored in a searchable database (Elasticsearch)"), "Elasticsearch."),
    _q("How long did fine-tuning take and on what GPU?", "full",
       _ev(PAPER, "The training took 8 hours on a single A100 80GB"), "8 hours on a single A100 80GB."),
    _q("What learning rate was used for the LoRA fine-tune?", "full",
       _ev(PAPER, "batch size of 8 and learning rate of 0.00008"), "0.00008 (batch size 8, 2 epochs)."),
    _q("How was the 100-question test set built?", "full",
       _ev(PAPER, "manually prompting GPT-4o to generate questions and answers based on some specific contexts, resulting in 100 question-answer pairs"),
       "By manually prompting GPT-4o to generate QA pairs from specific contexts of held-out documents."),
    _q("What similarity score did PIER-QA get with GPT-4o versus the baseline with GPT-4o?", "full",
       _ev(PAPER, "PIER-QA GPT-4o 0.8837", "Baseline GPT-4o 0.8647"), "0.8837 for PIER-QA vs 0.8647 for the baseline."),
    _q("What indexing method do they use for retrieval, and how many tree levels does it build?", "partial",
       _ev(PAPER, "we employ Recursive Abstractive Processing for Tree-Organized Retrieval (RAPTOR)"),
       "RAPTOR. The number of tree levels isn't stated."),
    _q("How many QA pairs were generated for fine-tuning, and what did generating them with GPT-4 cost?", "partial",
       _ev(PAPER, "resulting to approximately 2000 question-answer pairs"),
       "About 2000 pairs. The cost isn't mentioned."),
]

OOS_EXTRA = [
    _q("How much does it cost to buy a copy of the ISO 27001 standard?", "out_of_scope", [], "I don't have that information in the documents."),
    _q("What is Axis Bank's share price today?", "out_of_scope", [], "I don't have that information in the documents."),
    _q("Which paper won best paper at ACL 2024?", "out_of_scope", [], "I don't have that information in the documents."),
    _q("How do I set up MFA in Okta?", "out_of_scope", [], "I don't have that information in the documents."),
    _q("What was Halden Tools' net profit in FY2025?", "out_of_scope", [], "I don't have that information in the documents."),
]

# chart_only: every answer exists ONLY as pixels in a raster figure in
# halden-tools-fy2025-SYNTHETIC.pdf. `expected` is graded deterministically
# (retrieval_eval.grade_chart_answer): each check must pass —
#   {"number": v, "tol": t}  some number in the answer is within t of v
#   {"any": [...]}            the answer contains one of these (case-insensitive)
_H = "img-halden-tools-fy2025-SYNTHETIC-"
CHART_QUESTIONS = [
    _q("How much revenue did Halden make in the third quarter of FY2025?", "chart_only", [{"image": _H + "p1-0"}],
       "USD 52.3 million.", expected=[{"number": 52.3, "tol": 0.05}]),
    _q("Which FY2025 quarter brought in the most revenue, and how much?", "chart_only", [{"image": _H + "p1-0"}],
       "Q4, with USD 58.9 million.", expected=[{"any": ["Q4", "fourth quarter"]}, {"number": 58.9, "tol": 0.05}]),
    _q("About how many people were using the Halden app each month in June 2025?", "chart_only", [{"image": _H + "p1-1"}],
       "About 134 thousand monthly active users.", expected=[{"number": 134, "tol": 5}]),
    _q("In which month of 2025 did the app's active user count peak?", "chart_only", [{"image": _H + "p1-1"}],
       "October.", expected=[{"any": ["October", "Oct"]}]),
    _q("What percentage of FY2025 revenue came from Asia-Pacific?", "chart_only", [{"image": _H + "p2-0"}],
       "19%.", expected=[{"number": 19, "tol": 0}]),
    _q("Which product line had the worst customer satisfaction score?", "chart_only", [{"image": _H + "p2-1"}],
       "Sanders, at 3.7.", expected=[{"any": ["Sanders"]}]),
    _q("What CSAT score did the grinder range get in Q4?", "chart_only", [{"image": _H + "p2-1"}],
       "4.3.", expected=[{"number": 4.3, "tol": 0}]),
    _q("What was Halden's total headcount at the end of 2024?", "chart_only", [{"image": _H + "p3-0"}],
       "412.", expected=[{"number": 412, "tol": 0}]),
    _q("How many people were in Support at the end of 2025 compared with 2023?", "chart_only", [{"image": _H + "p3-0"}],
       "104 in 2025 versus 131 in 2023.", expected=[{"number": 104, "tol": 0}, {"number": 131, "tol": 0}]),
    _q("What percentage of saws sold had a warranty claim in FY2025?", "chart_only", [{"image": _H + "p3-1"}],
       "2.8%.", expected=[{"number": 2.8, "tol": 0}]),
    _q("Which product line had the highest warranty claim rate in FY2024?", "chart_only", [{"image": _H + "p3-1"}],
       "Saws, at 3.4%.", expected=[{"any": ["Saws", "Saw"]}]),
    _q("What was gross margin in the second quarter of FY2024?", "chart_only", [{"image": _H + "p4-0"}],
       "38.5%.", expected=[{"number": 38.5, "tol": 0}]),
    _q("How many percentage points did Q4 gross margin improve from FY2024 to FY2025?", "chart_only", [{"image": _H + "p4-0"}],
       "3.5 points (39.1% to 42.6%).", expected=[{"number": 3.5, "tol": 0.05}]),
    _q("How much energy did it take to produce one unit back in 2019?", "chart_only", [{"image": _H + "p4-1"}],
       "12.4 kWh per unit.", expected=[{"number": 12.4, "tol": 0}]),
    _q("How many days of stock do European distributors hold?", "chart_only", [{"image": _H + "p5-0"}],
       "47 days (from a low-confidence scanned table).", expected=[{"number": 47, "tol": 0}]),
]

GOLDEN_SET = EVAL_QUESTIONS + REAL_DOC_QUESTIONS + OOS_EXTRA + CHART_QUESTIONS

# Supplementary, added AFTER the first chart run showed caption-only scoring
# 14/15: 13 of the 15 questions above ask for values PRINTED on the chart,
# which a good captioner transcribes. That makes them a weak test of the
# "captioning throws values away" claim. These 6 ask for points that are
# NOT labeled — the value has to be read against the axis — which is where
# a caption written before the question is known actually loses information.
# Tolerances follow the gridlines: fig2 has gridlines every 10k (tol 5k);
# fig9's y-ticks are 0.5 kWh apart (tol 0.2). Kept OUT of GOLDEN_SET so the
# stored retrieval baseline (105 questions) stays comparable.
CHART_UNLABELED_QUESTIONS = [
    _q("Roughly how many monthly active users did the Halden app have in March 2025?", "chart_unlabeled",
       [{"image": _H + "p1-1"}], "About 109 thousand.", expected=[{"number": 109, "tol": 5}]),
    _q("About how many monthly active users were there in April 2025?", "chart_unlabeled",
       [{"image": _H + "p1-1"}], "About 118 thousand.", expected=[{"number": 118, "tol": 5}]),
    _q("Approximately how many app users were active in August 2025?", "chart_unlabeled",
       [{"image": _H + "p1-1"}], "About 146 thousand.", expected=[{"number": 146, "tol": 5}]),
    _q("What was the app's monthly active user count in December 2025, roughly?", "chart_unlabeled",
       [{"image": _H + "p1-1"}], "About 155 thousand.", expected=[{"number": 155, "tol": 5}]),
    _q("Roughly how much energy per unit did manufacturing use in 2021?", "chart_unlabeled",
       [{"image": _H + "p4-1"}], "About 11.6 kWh per unit.", expected=[{"number": 11.6, "tol": 0.2}]),
    _q("Approximately what was energy use per unit produced in 2023?", "chart_unlabeled",
       [{"image": _H + "p4-1"}], "About 10.9 kWh per unit.", expected=[{"number": 10.9, "tol": 0.2}]),
]
