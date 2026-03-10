"""
AI Marker Patterns — Fingerprint Database

Comprehensive catalogue of AI-generated text markers used by the
Attention Pruning layer (Module 3-A) to identify and strip robotic
transitions, overused adjectives/adverbs, and structural tells.
"""

import re
from typing import Dict, List, Set

# ---------------------------------------------------------------------------
# 1. TRANSITIONAL PHRASES — high-confidence AI tells
#    Ordered roughly by detection weight (most damning first).
# ---------------------------------------------------------------------------

TRANSITION_PHRASES: List[str] = [
    # Additive transitions
    "Furthermore",
    "Moreover",
    "In addition",
    "Additionally",
    "It is worth noting that",
    "It is important to note that",
    "It's worth mentioning that",
    "It should be noted that",
    "Notably",
    "Significantly",
    # Causal / consequential
    "Consequently",
    "As a result",
    "Therefore",
    "Thus",
    "Hence",
    "Accordingly",
    "This means that",
    "This implies that",
    "This suggests that",
    # Contrastive
    "However, it is important to",
    "On the other hand",
    "Nevertheless",
    "Nonetheless",
    "Conversely",
    "In contrast",
    "Despite this",
    "Having said that",
    # Summative
    "In conclusion",
    "To summarize",
    "In summary",
    "To sum up",
    "All in all",
    "Overall",
    "Ultimately",
    "In essence",
    "At the end of the day",
    # Exemplifying
    "For instance",
    "For example",
    "To illustrate",
    "As an illustration",
    "A case in point is",
    # Epistemic hedging
    "It is crucial to understand that",
    "It is essential to recognize that",
    "One must consider",
    "It is imperative that",
    "It goes without saying that",
    "Needless to say",
    # Discourse markers
    "In today's world",
    "In the modern era",
    "In recent years",
    "Throughout history",
    "Since time immemorial",
    "In the realm of",
    "In the context of",
    "When it comes to",
    "With regard to",
    "In terms of",
    "As we delve into",
    "Let's delve into",
    "Let us explore",
    "Let's explore",
]

# Compile a single master regex (case-insensitive, word-boundary aware)
_escaped = [re.escape(p) for p in TRANSITION_PHRASES]
TRANSITION_REGEX = re.compile(
    r"\b(?:" + "|".join(_escaped) + r")[\s,]*",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 2. OVERUSED AI VERBS — statistically over-represented in LLM output
# ---------------------------------------------------------------------------

OVERUSED_VERBS: Set[str] = {
    "delve",
    "delved",
    "delving",
    "utilize",
    "utilized",
    "utilizing",
    "leverage",
    "leveraged",
    "leveraging",
    "facilitate",
    "facilitated",
    "facilitating",
    "foster",
    "fostered",
    "fostering",
    "underscore",
    "underscored",
    "underscoring",
    "navigate",
    "navigated",
    "navigating",
    "spearhead",
    "spearheaded",
    "spearheading",
    "bolster",
    "bolstered",
    "bolstering",
    "streamline",
    "streamlined",
    "streamlining",
    "revolutionize",
    "revolutionized",
    "revolutionizing",
    "harness",
    "harnessed",
    "harnessing",
    "encompass",
    "encompassed",
    "encompassing",
    "embark",
    "embarked",
    "embarking",
    "endeavor",
    "endeavored",
    "endeavoring",
    "elucidate",
    "elucidated",
    "elucidating",
    "epitomize",
    "epitomized",
    "epitomizing",
}

# ---------------------------------------------------------------------------
# 3. OVERUSED AI ADJECTIVES / ADVERBS
# ---------------------------------------------------------------------------

OVERUSED_ADJECTIVES: Set[str] = {
    "seamless",
    "seamlessly",
    "multifaceted",
    "paramount",
    "pivotal",
    "groundbreaking",
    "transformative",
    "holistic",
    "comprehensive",
    "robust",
    "dynamic",
    "innovative",
    "cutting-edge",
    "state-of-the-art",
    "nuanced",
    "intricate",
    "profound",
    "profoundly",
    "indispensable",
    "ubiquitous",
    "myriad",
    "plethora",
    "burgeoning",
    "overarching",
    "noteworthy",
    "commendable",
    "invaluable",
    "meticulous",
    "meticulously",
    "undeniably",
    "arguably",
    "inherently",
    "fundamentally",
    "intrinsically",
    "exponentially",
}

# ---------------------------------------------------------------------------
# 4. ABSTRACT HIGH-FREQUENCY NOUNS (candidates for concretization)
# ---------------------------------------------------------------------------

ABSTRACT_NOUNS: Set[str] = {
    "things",
    "aspects",
    "factors",
    "elements",
    "components",
    "challenges",
    "issues",
    "concepts",
    "approaches",
    "strategies",
    "methodologies",
    "frameworks",
    "paradigms",
    "dynamics",
    "implications",
    "ramifications",
    "considerations",
    "opportunities",
    "synergies",
    "stakeholders",
    "landscape",
    "ecosystem",
    "trajectory",
    "realm",
    "sphere",
    "arena",
    "domain",
    "dimension",
    "spectrum",
    "continuum",
}

# ---------------------------------------------------------------------------
# 5. REPLACEMENT MAPS — simple, human-sounding swaps
# ---------------------------------------------------------------------------

# Maps overused words to a list of natural alternatives.
# The transformation engine picks contextually using MLM scoring.
VERB_REPLACEMENTS: Dict[str, List[str]] = {
    "utilize": ["use", "employ", "apply", "rely on"],
    "leverage": ["use", "tap", "exploit", "build on"],
    "facilitate": ["enable", "help", "allow", "support"],
    "foster": ["build", "grow", "encourage", "support"],
    "underscore": ["stress", "highlight", "show", "reveal"],
    "navigate": ["handle", "manage", "work through", "deal with"],
    "spearhead": ["lead", "drive", "run", "champion"],
    "bolster": ["boost", "strengthen", "support", "back"],
    "streamline": ["simplify", "speed up", "cut down", "trim"],
    "harness": ["use", "tap into", "capture", "channel"],
    "encompass": ["include", "cover", "span", "take in"],
    "embark": ["start", "begin", "kick off", "launch"],
    "endeavor": ["try", "attempt", "work", "aim"],
    "elucidate": ["explain", "clarify", "spell out", "show"],
    "delve": ["dig", "look", "explore", "examine"],
}

ADJECTIVE_REPLACEMENTS: Dict[str, List[str]] = {
    "seamless": ["smooth", "clean", "easy", "fluid"],
    "multifaceted": ["complex", "layered", "varied", "mixed"],
    "paramount": ["critical", "key", "top", "vital"],
    "pivotal": ["key", "central", "core", "decisive"],
    "groundbreaking": ["new", "bold", "original", "fresh"],
    "transformative": ["radical", "major", "game-changing", "deep"],
    "holistic": ["whole", "full", "broad", "complete"],
    "robust": ["strong", "solid", "tough", "reliable"],
    "innovative": ["creative", "inventive", "novel", "original"],
    "cutting-edge": ["advanced", "modern", "leading", "top-tier"],
    "nuanced": ["subtle", "fine-grained", "detailed", "layered"],
    "intricate": ["complex", "detailed", "elaborate", "involved"],
    "profound": ["deep", "major", "serious", "powerful"],
    "indispensable": ["essential", "vital", "necessary", "required"],
    "myriad": ["many", "countless", "numerous", "varied"],
    "plethora": ["plenty", "wealth", "abundance", "range"],
    "meticulous": ["careful", "precise", "thorough", "exact"],
}

# ---------------------------------------------------------------------------
# 6. HUMAN CONJUNCTIONS — natural bridges that replace stripped transitions
# ---------------------------------------------------------------------------

HUMAN_CONJUNCTIONS: List[str] = [
    "But",
    "So",
    "And",
    "Still",
    "Yet",
    "Then",
    "Now",
    "Plus",
    "Also",
    "That said",
    "Thing is",
    "Point being",
    "",  # Empty string = hard stop / implicit transition (delete entirely)
]

# ---------------------------------------------------------------------------
# 7. SENTENCE-OPENING PATTERNS — common AI sentence starters
# ---------------------------------------------------------------------------

AI_SENTENCE_STARTERS = re.compile(
    r"^(?:"
    r"This (?:is|represents|highlights|demonstrates|underscores|illustrates)"
    r"|It (?:is|has been|should be|can be|must be) (?:noted|recognized|acknowledged|emphasized|understood)"
    r"|(?:The|A|An) (?:key|critical|important|essential|fundamental|primary) (?:aspect|factor|element|component|consideration)"
    r"|In (?:order|light of|the face of|an era of|the context of)"
    r")",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 8. GENERAL SYNONYMS — broad dictionary for concretization layer
#    Used by Module C to swap common words with varied alternatives.
# ---------------------------------------------------------------------------

GENERAL_SYNONYMS: Dict[str, List[str]] = {
    # Common verbs
    "provide": ["offer", "give", "supply", "deliver"],
    "provides": ["offers", "gives", "supplies", "delivers"],
    "provided": ["offered", "gave", "supplied", "delivered"],
    "establish": ["set up", "create", "form", "build"],
    "established": ["set up", "created", "formed", "built"],
    "demonstrate": ["show", "prove", "reveal", "display"],
    "demonstrates": ["shows", "proves", "reveals", "displays"],
    "demonstrated": ["showed", "proved", "revealed", "displayed"],
    "implement": ["carry out", "execute", "put in place", "roll out"],
    "implemented": ["carried out", "executed", "put in place", "rolled out"],
    "ensure": ["make sure", "guarantee", "confirm", "verify"],
    "ensures": ["makes sure", "guarantees", "confirms", "verifies"],
    "achieve": ["reach", "hit", "get", "pull off"],
    "achieved": ["reached", "hit", "got", "pulled off"],
    "obtain": ["get", "gain", "secure", "pick up"],
    "obtained": ["got", "gained", "secured", "picked up"],
    "require": ["need", "call for", "demand", "take"],
    "requires": ["needs", "calls for", "demands", "takes"],
    "required": ["needed", "called for", "demanded", "took"],
    "include": ["cover", "feature", "contain", "involve"],
    "includes": ["covers", "features", "contains", "involves"],
    "included": ["covered", "featured", "contained", "involved"],
    "indicate": ["suggest", "point to", "signal", "hint at"],
    "indicates": ["suggests", "points to", "signals", "hints at"],
    "indicated": ["suggested", "pointed to", "signaled", "hinted at"],
    "develop": ["build", "create", "grow", "craft"],
    "developed": ["built", "created", "grew", "crafted"],
    "maintain": ["keep", "hold", "sustain", "preserve"],
    "maintained": ["kept", "held", "sustained", "preserved"],
    "significant": ["major", "big", "notable", "real"],
    "significantly": ["greatly", "sharply", "noticeably", "a lot"],
    "important": ["key", "vital", "critical", "major"],
    "particularly": ["especially", "notably", "mainly", "chiefly"],
    "specifically": ["namely", "in particular", "precisely", "exactly"],
    "approximately": ["about", "roughly", "around", "close to"],
    "however": ["but", "still", "yet", "though"],
    "therefore": ["so", "thus", "hence", "as a result"],
    "although": ["though", "even though", "while", "even if"],
    "contribute": ["add to", "help with", "play a part in", "feed into"],
    "contributed": ["added to", "helped with", "played a part in", "fed into"],
    "consider": ["think about", "look at", "weigh", "examine"],
    "considered": ["thought about", "looked at", "weighed", "examined"],
    "numerous": ["many", "several", "a range of", "plenty of"],
    "various": ["different", "several", "a mix of", "assorted"],
    "substantial": ["large", "sizable", "hefty", "considerable"],
    "additional": ["extra", "more", "further", "added"],
    "primary": ["main", "chief", "first", "leading"],
    "crucial": ["key", "vital", "critical", "essential"],
    "essential": ["vital", "key", "needed", "core"],
    "increasingly": ["more and more", "ever more", "steadily", "gradually"],
    "typically": ["usually", "normally", "often", "as a rule"],
    "generally": ["usually", "broadly", "mostly", "on the whole"],
    "currently": ["right now", "at present", "today", "as of now"],
    "effectively": ["well", "properly", "successfully", "in practice"],
    "subsequently": ["later", "after that", "then", "next"],
    "previously": ["before", "earlier", "in the past", "formerly"],
    "ultimately": ["in the end", "finally", "at last", "eventually"],
    "immediately": ["right away", "at once", "straight away", "instantly"],
    "potential": ["possible", "likely", "prospective", "would-be"],
    "approach": ["method", "way", "strategy", "tactic"],
    "approaches": ["methods", "ways", "strategies", "tactics"],
    "process": ["method", "procedure", "system", "routine"],
    "analysis": ["review", "study", "examination", "look"],
    "environment": ["setting", "context", "surroundings", "landscape"],
    "framework": ["system", "structure", "model", "setup"],
    "perspective": ["view", "angle", "standpoint", "lens"],
    "communities": ["groups", "populations", "neighborhoods", "people"],
    "community": ["group", "population", "neighborhood", "area"],
    "individuals": ["people", "persons", "members", "citizens"],
    "comprehensive": ["thorough", "complete", "full", "wide-ranging"],
    "characteristics": ["traits", "features", "qualities", "properties"],
    "infrastructure": ["systems", "facilities", "foundations", "networks"],
    "emphasize": ["stress", "highlight", "underline", "point out"],
    "emphasized": ["stressed", "highlighted", "underlined", "pointed out"],
    "emphasizes": ["stresses", "highlights", "underlines", "points out"],
    "transformation": ["shift", "change", "overhaul", "makeover"],
    "significant": ["major", "notable", "meaningful", "marked"],
    "recognize": ["see", "notice", "acknowledge", "identify"],
    "recognized": ["seen", "noticed", "acknowledged", "identified"],
    "remarkable": ["striking", "impressive", "outstanding", "extraordinary"],
    "economic": ["financial", "fiscal", "monetary", "commercial"],
    "government": ["state", "administration", "regime", "authorities"],
    "critical": ["key", "vital", "crucial", "central"],
    "strategic": ["planned", "calculated", "deliberate", "targeted"],
    "development": ["growth", "progress", "advance", "expansion"],
    "continue": ["keep going", "carry on", "persist", "press on"],
    "continued": ["kept going", "carried on", "persisted", "pressed on"],
    "according": ["based on", "as stated by", "per", "following"],
    "creating": ["building", "forming", "making", "producing"],
    "creating": ["building", "forming", "generating", "shaping"],
    "becoming": ["turning into", "growing into", "emerging as", "evolving into"],
}


def get_all_markers() -> Set[str]:
    """Return the union of all marker word sets for quick membership testing."""
    return OVERUSED_VERBS | OVERUSED_ADJECTIVES | ABSTRACT_NOUNS


def score_ai_marker_density(text: str) -> float:
    """
    Return a 0-1 density score indicating how saturated the text is
    with known AI markers.  Used by the Discriminator to prioritize chunks.
    """
    words = text.lower().split()
    if not words:
        return 0.0
    markers = get_all_markers()
    hits = sum(1 for w in words if w.strip(".,;:!?\"'()") in markers)
    return hits / len(words)
