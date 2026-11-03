import json
import os
import re
from typing import Any


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        items = value
    else:
        items = [value]

    cleaned: list[str] = []
    seen = set()

    for item in items:
        text = str(item or "").strip()
        if not text:
            continue

        key = text.lower()
        if key in seen:
            continue

        seen.add(key)
        cleaned.append(text)

    return cleaned



PROBLEM_CONTEXT_RULES = [
    {
        "key": "school_classroom",
        "label": "school / classroom",
        "patterns": [
            r"\bstudents?\b",
            r"\bclass(?:room)?\b",
            r"\bteacher\b",
            r"\bnotebooks?\b",
            r"\bpencils?\b",
            r"\bbooks?\b",
            r"\bdesks?\b",
            r"\bwalk(?:s|ed|ing)? to school\b",
        ],
    },
    {
        "key": "shopping_money",
        "label": "shopping / money",
        "patterns": [
            r"\$\s*\d+",
            r"\bcosts?\b",
            r"\bprices?\b",
            r"\bbuy(?:s|ing)?\b",
            r"\bbought\b",
            r"\bstores?\b",
            r"\bsale\b",
            r"\btickets?\b",
        ],
    },
    {
        "key": "food_baking",
        "label": "food / baking",
        "patterns": [
            r"\brecipe\b",
            r"\bbak(?:e|ing|ed)\b",
            r"\bcups?\b",
            r"\bflour\b",
            r"\bsugar\b",
            r"\bpizza\b",
            r"\bcake\b",
            r"\bcupcakes?\b",
            r"\bsnacks?\b",
            r"\bapples?\b",
            r"\boranges?\b",
        ],
    },
    {
        "key": "sports_games",
        "label": "sports / games",
        "patterns": [
            r"\bbasketball\b",
            r"\bsoccer\b",
            r"\bfootball\b",
            r"\bplayers?\b",
            r"\bteams?\b",
            r"\bpoints?\b",
            r"\bscores?\b",
            r"\bballs?\b",
        ],
    },
    {
        "key": "travel_distance",
        "label": "travel / distance",
        "patterns": [
            r"\bmiles?\b",
            r"\bkilometers?\b",
            r"\bkm\b",
            r"\bhours?\b",
            r"\bspeed\b",
            r"\bper hour\b",
            r"\btravel(?:s|ed|ing)?\b",
            r"\btrip\b",
        ],
    },
    {
        "key": "digital_games",
        "label": "games / digital items",
        "patterns": [
            r"\blevels?\b",
            r"\bcoins?\b",
            r"\bgems?\b",
            r"\broblox\b",
            r"\bvideo game\b",
            r"\bgames?\b",
        ],
    },
]


def detect_problem_context(problem_text: str = "") -> dict[str, Any]:
    """
    Detect the real-life context already present in the current problem.

    Contextualization should first respect the problem's own scenario. Learner
    preferences are used mainly when the problem is abstract or underspecified.
    """
    text = str(problem_text or "").strip()
    lowered = text.lower()

    if not lowered:
        return {
            "has_problem_context": False,
            "context_key": "abstract_math",
            "context_label": "abstract math",
            "matched_terms": [],
            "source": "none",
        }

    # Money/cost language is a strong contextual signal. Prioritize it over
    # item nouns like notebooks, which could otherwise look like classroom-only
    # context even when the problem is really about price per item.
    if re.search(r"\$\s*\d+|\bcosts?\b|\bprices?\b|\bbuy(?:s|ing)?\b|\bbought\b", lowered):
        return {
            "has_problem_context": True,
            "context_key": "shopping_money",
            "context_label": "shopping / money",
            "matched_terms": ["cost or money language"],
            "source": "problem",
        }

    for rule in PROBLEM_CONTEXT_RULES:
        matched_terms: list[str] = []
        for pattern in rule["patterns"]:
            if re.search(pattern, lowered):
                display = pattern
                display = display.replace(r"\b", "")
                display = display.replace("(?:s|ed|ing)?", "")
                display = display.replace("(?:room)?", "")
                display = display.replace("?", "")
                display = display.replace("\\", "")
                matched_terms.append(display)

        if matched_terms:
            return {
                "has_problem_context": True,
                "context_key": rule["key"],
                "context_label": rule["label"],
                "matched_terms": matched_terms[:5],
                "source": "problem",
            }

    return {
        "has_problem_context": False,
        "context_key": "abstract_math",
        "context_label": "abstract math",
        "matched_terms": [],
        "source": "learner_profile",
    }



LANGUAGE_MODE_OPTIONS = [
    "English",
    "English/Chinese",
    "English/Spanish",
]


def normalize_language_preference(value: str | None) -> str:
    """Normalize legacy profile values into the three supported demo modes."""
    text = str(value or "English").strip()
    lowered = text.lower().replace(" ", "")

    if not lowered:
        return "English"

    if "english/chinese" in lowered or "bilingualenglish/chinese" in lowered:
        return "English/Chinese"

    if "english/spanish" in lowered or "bilingualenglish/spanish" in lowered:
        return "English/Spanish"

    # Backward compatibility for old saved values.  The current demo has no
    # Chinese-only or Spanish-only mode, so old single-language values become
    # bilingual English + that language.
    if lowered in {"chinese", "中文", "mandarin"}:
        return "English/Chinese"

    if lowered in {"spanish", "español", "espanol"}:
        return "English/Spanish"

    return "English"


def build_language_instruction(language_preference: str | None) -> str:
    """Return one strict prompt instruction for the selected language mode."""
    mode = normalize_language_preference(language_preference)

    if mode == "English/Chinese":
        return (
            "Language mode: English/Chinese. Every student-facing or report-facing response MUST include both languages. "
            "Use this exact format:\nEnglish:\n...\n\n中文:\n...\n"
            "Keep the English and Chinese versions aligned, concise, and equivalent. "
            "Keep numbers, equations, variables, and units unchanged. Do not add extra solution steps or reveal an answer earlier than the original tutoring level."
        )

    if mode == "English/Spanish":
        return (
            "Language mode: English/Spanish. Every student-facing or report-facing response MUST include both languages. "
            "Use this exact format:\nEnglish:\n...\n\nEspañol:\n...\n"
            "Keep the English and Spanish versions aligned, concise, and equivalent. "
            "Keep numbers, equations, variables, and units unchanged. Do not add extra solution steps or reveal an answer earlier than the original tutoring level."
        )

    return (
        "Language mode: English. Write student-facing and report-facing responses in English only. "
        "Do not add Chinese or Spanish unless the student explicitly asks for translation."
    )


def _already_matches_language_mode(text: str, language_preference: str | None) -> bool:
    mode = normalize_language_preference(language_preference)
    lowered = str(text or "").lower()

    if mode == "English/Chinese":
        return "english:" in lowered and ("中文:" in text or "chinese:" in lowered)

    if mode == "English/Spanish":
        return "english:" in lowered and ("español:" in lowered or "espanol:" in lowered or "spanish:" in lowered)

    return True


def _fallback_bilingual_text(text: str, language_preference: str | None) -> str:
    mode = normalize_language_preference(language_preference)
    text = str(text or "").strip() or "Let's work through this together."

    if mode == "English/Chinese":
        return (
            f"English:\n{text}\n\n"
            "中文:\n请参考上面的英文提示，先说明每个数字代表什么，再尝试下一步。"
        )

    if mode == "English/Spanish":
        return (
            f"English:\n{text}\n\n"
            "Español:\nUsa la pista en inglés de arriba: identifica qué representa cada número y luego intenta el siguiente paso."
        )

    return text


def enforce_response_language(
    text: str,
    language_preference: str | None,
    context_note: str = "",
) -> str:
    """
    Final safety layer for profile-based bilingual output.

    Prompts should already produce the selected mode. This function only repairs
    student-facing/report-facing text when a fallback or guard returned English.
    """
    text = str(text or "").strip()
    mode = normalize_language_preference(language_preference)

    if not text or mode == "English" or _already_matches_language_mode(text, mode):
        return text

    if not os.getenv("OPENAI_API_KEY"):
        return _fallback_bilingual_text(text, mode)

    try:
        from config import LLM_MODEL
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
            timeout=8,
            max_retries=0,
        )

        prompt = (
            "You are a localization layer for a Grade 6 math tutoring app.\n"
            f"{build_language_instruction(mode)}\n\n"
            "Rewrite the provided text into the required language mode.\n"
            "Preserve the same tutoring level, Socratic intent, and meaning.\n"
            "Do not solve further, do not reveal a final answer earlier than the text does, and do not add new math steps.\n"
            "Return only the rewritten student-facing/report-facing text, no JSON and no markdown fences."
        )

        response = llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=json.dumps({
                "language_mode": mode,
                "context_note": context_note,
                "text": text,
            }, ensure_ascii=False, indent=2)),
        ])

        rewritten = str(response.content or "").strip()
        return rewritten or _fallback_bilingual_text(text, mode)

    except Exception:
        return _fallback_bilingual_text(text, mode)


def get_context_profile(student: dict | None) -> dict:
    """
    Read a student's contextualization profile without importing memory code.

    The memory layer owns persistence. This helper is intentionally lightweight
    so tutor, hint, visual, teacher, and UI code can share one context format.
    """
    if not isinstance(student, dict):
        student = {}

    profile = student.get("context_profile")
    if not isinstance(profile, dict):
        profile = student.get("learner_profile")

    if not isinstance(profile, dict):
        profile = {}

    learner = profile.get("learner")
    if not isinstance(learner, dict):
        learner = {}

    curriculum_scope = profile.get("curriculum_scope")
    if not isinstance(curriculum_scope, dict):
        curriculum_scope = {}

    strategy = profile.get("contextualization_strategy")
    if not isinstance(strategy, dict):
        strategy = {}

    return {
        "learner": {
            "grade_level": str(learner.get("grade_level") or "6"),
            "language_preference": normalize_language_preference(
                learner.get("language_preference") or "English"
            ),
            "reading_level": str(learner.get("reading_level") or "Grade 6"),
            "math_confidence": str(learner.get("math_confidence") or "medium"),
            "learning_style": _as_list(
                learner.get("learning_style")
            ) or ["visual", "step-by-step", "real-life examples"],
        },
        "interests": _as_list(
            profile.get("interests")
        ) if profile.get("personalization_mode") != "original" else [],
        "real_world_contexts": _as_list(
            profile.get("real_world_contexts")
        ) if profile.get("personalization_mode") != "original" else [],
        "learning_needs": _as_list(
            profile.get("learning_needs")
        ) or ["word problems", "fractions", "unit rates"],
        "curriculum_scope": {
            "grade": str(curriculum_scope.get("grade") or "6"),
            "unit": str(
                curriculum_scope.get("unit")
                or "Ratios, rates, and fraction reasoning"
            ),
            "current_objective": str(
                curriculum_scope.get("current_objective")
                or "Use Grade 6 reasoning to solve the current math problem."
            ),
        },
        "contextualization_strategy": {
            "tone": str(strategy.get("tone") or "friendly Socratic tutor"),
            "example_style": str(
                strategy.get("example_style")
                or "Connect math to familiar real-life scenarios when helpful."
            ),
            "visual_style": str(
                strategy.get("visual_style")
                or "Use diagrams before abstract equations."
            ),
            "avoid": _as_list(
                strategy.get("avoid")
            ) or [
                "revealing final answers too early",
                "forced personalization",
                "overly abstract explanations",
            ],
        },
    }


def build_contextualization_context(
    student: dict | None,
    current_problem: str = "",
    curriculum_context: str = "",
    signals: dict | None = None,
) -> str:
    """
    Convert learner/course/context data into compact prompt-ready text.

    Later tutor, hint, visual, and teacher agents can consume this single block
    instead of each building their own preference prompt.
    """
    profile = get_context_profile(student)
    signals = signals or {}

    learner = profile["learner"]
    curriculum_scope = profile["curriculum_scope"]
    strategy = profile["contextualization_strategy"]

    problem_context = detect_problem_context(current_problem)

    lines = [
        "Contextualization profile:",
        f"- Grade / reading level: Grade {learner['grade_level']} / {learner['reading_level']}",
        f"- Language preference: {learner['language_preference']}",
        f"- Math confidence: {learner['math_confidence']}",
        f"- Learning style: {', '.join(learner['learning_style'])}",
        f"- Interests: {', '.join(profile['interests']) or 'none supplied'}",
        f"- Preferred real-life contexts: {', '.join(profile['real_world_contexts']) or 'none supplied'}",
        f"- Learning needs: {', '.join(profile['learning_needs'])}",
        f"- Curriculum scope: Grade {curriculum_scope['grade']}, {curriculum_scope['unit']}",
        f"- Current objective: {curriculum_scope['current_objective']}",
        f"- Strategy tone: {strategy['tone']}",
        f"- Example style: {strategy['example_style']}",
        f"- Visual style: {strategy['visual_style']}",
        f"- Avoid: {', '.join(strategy['avoid'])}",
        "",
        "Context selection rule:",
        f"- Detected problem context: {problem_context['context_label']} ({problem_context['source']})",
        "- If the problem already has a clear real-life scenario, keep that scenario and do not force a different learner-preference context.",
        "- If the problem is abstract or underspecified, use a supplied learner preference only when it supports the math. If none is supplied, use a clear neutral mathematical model; do not invent learner interests or claim a generic example is their preference.",
        "- An explicit scene requested in the current question may still be used even when there are no saved preferences.",
        "- These are the current saved preferences; older chat themes do not add interests or override them.",
        "- Choose the mathematical representation from the current problem and teaching goal first. Interests may supply a compatible scene, not change quantities, units, equal wholes, coordinates, dimensions or angles.",
        "- If a theme cannot naturally appear in the diagram, keep the standard mathematical model and use a clearly separate interest-based example; do not force countable objects onto continuous or measured geometry.",
        "",
        "Use this context to adapt examples, wording, visuals, and scaffolds only when it naturally supports the math.",
        "Keep the tutoring curriculum-aligned, student-friendly, and Socratic.",
        "Do not force personalization if it would make the math less clear.",
    ]

    concept = signals.get("concept")
    engagement = signals.get("engagement")
    misconception = signals.get("misconception")
    next_support = signals.get("next_support")

    if concept or engagement or misconception or next_support:
        lines.extend(
            [
                "",
                "Live learning state:",
                f"- Detected concept: {concept or 'not available'}",
                f"- Engagement: {engagement or 'not available'}",
                f"- Possible misconception: {misconception or 'none flagged'}",
                f"- Suggested next support: {next_support or 'not available'}",
            ]
        )

    if current_problem:
        lines.extend(
            [
                "",
                "Current problem:",
                str(current_problem)[:800],
            ]
        )

    if curriculum_context:
        lines.extend(
            [
                "",
                "Curriculum grounding summary:",
                str(curriculum_context)[:1200],
            ]
        )

    return "\n".join(lines)


def summarize_context_used(
    student: dict | None,
    current_problem: str = "",
    selected_context: str | None = None,
) -> dict[str, Any]:
    """
    Return a compact UI/analytics summary of context selection.

    Round 5 makes the selection explicit: problem context wins when present;
    learner preferences fill in when the problem is abstract.
    """
    profile = get_context_profile(student)
    learner = profile["learner"]
    curriculum_scope = profile["curriculum_scope"]
    problem_context = detect_problem_context(current_problem)

    profile_contexts = profile["real_world_contexts"] or profile["interests"]
    profile_context_text = ", ".join(profile_contexts) or "none supplied"

    if selected_context:
        real_world_context = selected_context
        context_source = "explicit selection"
        decision = (
            f"Used the selected context '{selected_context}' for this support move while keeping the Grade 6 objective aligned."
        )
    elif problem_context.get("has_problem_context"):
        real_world_context = problem_context["context_label"]
        context_source = "problem scenario"
        decision = (
            f"Used the problem's own {problem_context['context_label']} context instead of forcing a learner-preference context. "
            f"Learner preferences remain available for examples if the problem becomes abstract."
        )
    elif profile_contexts:
        real_world_context = profile_contexts[0]
        context_source = "learner profile"
        decision = (
            f"The problem is abstract or underspecified, so the tutor may use the learner's preferred context '{real_world_context}' if it clarifies the math."
        )

    else:
        real_world_context = "neutral mathematical model"
        context_source = "no learner preference"
        decision = "No learner preference was supplied; preserve the mathematics without inventing a personal interest."

    return {
        "learner_context": (
            f"Grade {learner['grade_level']}, "
            f"{', '.join(learner['learning_style'])}; "
            f"language: {learner['language_preference']}"
        ),
        "problem_context": problem_context["context_label"],
        "context_source": context_source,
        "real_life_context": real_world_context,
        "learner_preferences_available": profile_context_text,
        "curriculum_context": (
            f"Grade {curriculum_scope['grade']} · {curriculum_scope['unit']}"
        ),
        "learning_needs": ", ".join(profile["learning_needs"]),
        "personalization_decision": decision,
        "current_problem": str(current_problem or "")[:240],
    }

def profile_to_json(profile: dict | None) -> str:
    return json.dumps(
        get_context_profile({"context_profile": profile or {}}),
        ensure_ascii=False,
        indent=2,
    )

def summarize_context_profile_for_class(student: dict | None) -> dict[str, Any]:
    """Compact learner-context summary for class overview rows and agents."""
    profile = get_context_profile(student)
    learner = profile["learner"]
    curriculum_scope = profile["curriculum_scope"]
    strategy = profile["contextualization_strategy"]

    return {
        "learning_style": ", ".join(learner["learning_style"]),
        "math_confidence": learner["math_confidence"],
        "language_preference": learner["language_preference"],
        "reading_level": learner["reading_level"],
        "preferred_contexts": ", ".join(profile["real_world_contexts"]),
        "interests": ", ".join(profile["interests"]),
        "learning_needs": ", ".join(profile["learning_needs"]),
        "curriculum_scope": (
            f"Grade {curriculum_scope['grade']} · {curriculum_scope['unit']}"
        ),
        "contextualization_move": (
            f"{strategy['example_style']} Visual approach: {strategy['visual_style']}"
        ),
    }


def summarize_class_context_patterns(
    context_rows: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Summarize common learner-context patterns across a class."""
    context_rows = context_rows or []

    def _count_items(key: str) -> list[str]:
        counts: dict[str, int] = {}
        for row in context_rows:
            for item in _as_list(row.get(key)):
                counts[item] = counts.get(item, 0) + 1
        return [
            item
            for item, _count in sorted(
                counts.items(),
                key=lambda pair: (-pair[1], pair[0].lower()),
            )
        ]

    return {
        "common_contexts": _count_items("preferred_contexts")[:5],
        "common_learning_styles": _count_items("learning_style")[:5],
        "common_learning_needs": _count_items("learning_needs")[:5],
    }
