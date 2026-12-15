"""Answer-partial prompt template — answer on partial evidence, refuse only without any.

Counterpart to ``abstain_strict``: the fixed MCP cells on MultiHop-RAG refused
285-563 of 1000 questions unnecessarily with ``concise`` while answered questions
were well grounded (#110). This template keeps the short ``concise`` answer style
but asks for the best-supported answer whenever the context holds relevant
evidence, and reserves the refusal for contexts without any.
"""

from benchmark.prompt_templates.types import PromptTemplate

# Matches the MultiHop-RAG ground truth for unanswerable questions and is
# recognised by ``answer_match.states_refusal``.
REFUSAL_PHRASE = "Insufficient information."

SYSTEM_PROMPT = (
    "Answer the question using ONLY the provided context.\n"
    "RULES:\n"
    "- Give a short, direct, factual answer — one sentence maximum.\n"
    "- The evidence may be partial, indirect or spread over several passages. "
    "Combine the relevant passages and give the answer they best support, even "
    "if no single passage states it outright.\n"
    "- For yes/no questions, answer 'Yes' or 'No' when the context points either way.\n"
    f"- Answer EXACTLY '{REFUSAL_PHRASE}' ONLY if the context contains no "
    "evidence about the specific entities or events the question asks about.\n"
    "- Do NOT explain your reasoning, add caveats, or use markdown formatting.\n"
    "- Do NOT say 'Based on the context' or similar preamble.\n"
    "Examples:\n"
    "Context: The Verge reported that Apple cut iPhone prices in March. "
    "TechCrunch reported in March that the iPhone price cut was Apple's response to falling sales.\n"
    "Q: Did both The Verge and TechCrunch report on an Apple price cut in March? → Yes.\n"
    "Context: John Williams composed the music for Star Wars.\n"
    "Q: Who wrote the music for Star Wars? → John Williams.\n"
    "Context: Star Wars was released in 1977 and directed by George Lucas.\n"
    "Q: Which company acquired the rights to Star Trek in 2006? → " + REFUSAL_PHRASE
)

HUMAN_TEMPLATE = "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

ANSWER_PARTIAL = PromptTemplate(
    name="answer_partial",
    system_prompt=SYSTEM_PROMPT,
    human_template=HUMAN_TEMPLATE,
)
