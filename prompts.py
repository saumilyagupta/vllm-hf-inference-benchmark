"""
prompts.py — Domain-categorised benchmark prompts.

Each domain is a dict with a label and a list of prompts covering
mathematics, science, philosophy, social sciences, coding & CS,
general knowledge, and creative/reasoning tasks.

Usage:
    from prompts import get_all_prompts, get_prompts_by_domain, PROMPT_DOMAINS
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────
# Prompt registry — organised by knowledge domain
# ─────────────────────────────────────────────────────────────

PROMPT_DOMAINS: dict[str, list[str]] = {
    # ── Mathematics ─────────────────────────────────────────
    "mathematics": [
        "Prove that the square root of 2 is irrational. Outline the key steps of the proof by contradiction.",
        "Explain the fundamental theorem of calculus and why it connects differentiation and integration.",
        "What is the difference between a permutation and a combination? Give a concrete counting example for each.",
        "Describe eigenvalues and eigenvectors in linear algebra. Why are they important in data science?",
        "Explain Bayes' theorem with a medical testing example, including prior probability, likelihood, and posterior.",
        "What is the difference between convergent and divergent series? Give one example of each.",
        "Explain the concept of a limit in calculus. How does the epsilon-delta definition formalise it?",
        "What is a group in abstract algebra? State the four axioms and give a simple example.",
        "Describe the traveling salesman problem. Why is it NP-hard, and what heuristics are commonly used?",
        "Explain the central limit theorem and its practical significance for statistical inference.",
    ],

    # ── Science ─────────────────────────────────────────────
    "science": [
        "Explain the Standard Model of particle physics. What are quarks, leptons, and gauge bosons?",
        "Describe the process of photosynthesis, including the light-dependent and light-independent reactions.",
        "What is the theory of general relativity? How does it differ from special relativity?",
        "Explain CRISPR-Cas9 gene editing: how does it work, and what are the ethical considerations?",
        "Describe the rock cycle, covering igneous, sedimentary, and metamorphic rocks and the transitions between them.",
        "What is quantum entanglement? Explain the EPR paradox and Bell's theorem in accessible terms.",
        "Explain the Krebs cycle (citric acid cycle) and its role in cellular respiration.",
        "What are gravitational waves? How were they first detected, and why is the discovery significant?",
        "Describe the structure of DNA, including base pairing, the double helix, and the role of hydrogen bonds.",
        "Explain the greenhouse effect and how human activity amplifies it, leading to climate change.",
    ],

    # ── Philosophy ──────────────────────────────────────────
    "philosophy": [
        "Explain the trolley problem and the key differences between utilitarian and deontological responses.",
        "What is Descartes' 'cogito ergo sum'? How does radical doubt lead to this foundational claim?",
        "Describe Plato's Allegory of the Cave and its implications for epistemology and education.",
        "What is the problem of induction as articulated by David Hume? How does Karl Popper's falsificationism respond?",
        "Explain John Rawls' 'veil of ignorance' and how it is used to derive principles of justice.",
        "What is existentialism? Compare the views of Sartre and Kierkegaard on freedom and authenticity.",
        "Describe the mind-body problem. Compare dualism, physicalism, and functionalism as proposed solutions.",
        "What is the 'is-ought' problem (Hume's guillotine), and why does it matter for moral philosophy?",
    ],

    # ── Social Sciences ─────────────────────────────────────
    "social_sciences": [
        "Explain supply and demand curves in microeconomics. What causes shifts versus movements along the curve?",
        "Describe Maslow's hierarchy of needs and critique its limitations in cross-cultural psychology.",
        "What is the prisoner's dilemma in game theory? Explain Nash equilibrium with this example.",
        "Compare democratic, authoritarian, and hybrid political regimes. What factors drive democratic backsliding?",
        "Explain Durkheim's concept of 'anomie' and its relevance to modern societies experiencing rapid social change.",
        "What is cognitive dissonance theory? Give an everyday example and explain how people resolve it.",
        "Describe the difference between GDP and HDI as measures of a country's development. What does each capture?",
        "Explain the concept of 'soft power' in international relations, as defined by Joseph Nye.",
    ],

    # ── Coding & Computer Science ───────────────────────────
    "coding": [
        "Compare and contrast Python and JavaScript in terms of type systems, common use cases, and performance.",
        "Describe the architecture of a typical transformer model, including self-attention, feed-forward layers, and positional encoding.",
        "What are the key differences between SQL and NoSQL databases? When would you choose one over the other?",
        "Explain how a convolutional neural network processes an image, from raw pixels to classification output.",
        "Describe the CAP theorem in distributed systems and explain why it matters for database design.",
        "Compare REST and GraphQL APIs in terms of flexibility, performance, caching, and developer experience.",
        "Explain the concept of database normalization, covering the first three normal forms with examples.",
        "Describe how public-key cryptography works, including public key, private key, and digital signatures.",
        "Explain the MapReduce programming model and how it enables distributed processing of large datasets.",
        "What is container orchestration? Explain how Kubernetes manages pods, services, and deployments.",
    ],

    # ── General Knowledge ───────────────────────────────────
    "general_knowledge": [
        "What is the capital of France?",
        "How many planets are in our solar system?",
        "What year did World War II end?",
        "Name the largest ocean on Earth.",
        "What does DNA stand for?",
        "Translate 'Good morning' into Japanese.",
        "What is the speed of light in vacuum?",
        "List the primary colors.",
        "What is the boiling point of water in Celsius?",
        "How many bits are in a byte?",
    ],

    # ── Creative & Reasoning ────────────────────────────────
    "creative_reasoning": [
        "Write a haiku about the ocean.",
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Explain your reasoning step by step.",
        "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly? Explain why or why not using syllogistic logic.",
        "Write a short fable (5-8 sentences) about a fox who learns the value of patience.",
        "Explain the analogy: 'Arguing on the internet is like competing in the Special Olympics.' Why is this analogy problematic, and how could the underlying point be made respectfully?",
        "Given the sequence 2, 6, 12, 20, 30, …, derive the general formula for the nth term and predict the 10th term.",
    ],
}

# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def get_all_prompts() -> list[str]:
    """Return a flat list of all prompts across every domain."""
    return [p for domain_prompts in PROMPT_DOMAINS.values() for p in domain_prompts]


def get_prompts_by_domain(domain: str) -> list[str]:
    """Return prompts for a specific domain. Raises KeyError if domain not found."""
    if domain not in PROMPT_DOMAINS:
        available = ", ".join(sorted(PROMPT_DOMAINS.keys()))
        raise KeyError(f"Unknown domain '{domain}'. Available: {available}")
    return PROMPT_DOMAINS[domain]


def get_domain_names() -> list[str]:
    """Return sorted list of all domain names."""
    return sorted(PROMPT_DOMAINS.keys())


def get_prompt_summary() -> dict[str, int]:
    """Return a dict mapping domain name → number of prompts."""
    return {name: len(prompts) for name, prompts in PROMPT_DOMAINS.items()}
