import re
from typing import Dict, List, Optional, Tuple

from src.schemas import GroundedAnswer, ReplyLanguage

_CONVERSATIONAL_REPLY_COPY: Dict[str, Dict[ReplyLanguage, Tuple[str, List[str]]]] = {
    "greeting": {
        "English": (
            "Hello! I am CampusMind AI for the ZIT Student Bursary & Welfare Office. How can I help you today?",
            [
                "Ask about 2026 bursary deadlines or amended rules.",
                "Check CGPA eligibility, required documents, or fee schedules.",
            ],
        ),
        "Nigerian Pidgin": (
            "Hello! Na CampusMind AI be dis for ZIT Student Bursary & Welfare Office. Wetin you wan ask today?",
            [
                "Ask about 2026 bursary closing date or notice updates.",
                "Check CGPA qualification, required papers, or fees.",
            ],
        ),
        "Hausa": (
            "Sannu! Ni ne CampusMind AI na Ofishin Tallafin Dalibai na ZIT. Ta yaya zan taimaka maka yau?",
            [
                "Tambayi wa'adin tallafin bursary na 2026 ko sabbin dokoki.",
                "Duba sharuddan CGPA, takardu da ake bukata, ko kudade.",
            ],
        ),
        "Yoruba": (
            "Pẹ̀lẹ́ o! Èmi ni CampusMind AI fún Ọ́fíìsì Búúsárì Akẹ́kọ̀ọ́ ZIT. Báwo ni mo ṣe lè ràn ọ́ lọ́wọ́ lónìí?",
            [
                "Beere nípa ọjọ́ ìparí búúsárì 2026 tàbí àtúnṣe ìkéde.",
                "Ṣàyẹ̀wò ìtóye CGPA, àwọn ìwé tó yẹ, tàbí owó ìsanwó.",
            ],
        ),
        "Igbo": (
            "Ndewo! Abụ m CampusMind AI maka Ọfịsị Bursary Ụmụakwụkwọ ZIT. Kedu ka m ga-esi nyere gị aka taa?",
            [
                "Jụọ maka ụbọchị mmechi bursary 2026 ma ọ bụ mgbanwe ọhụrụ.",
                "Lelee ntozu CGPA, akwụkwọ achọrọ, ma ọ bụ ụgwọ.",
            ],
        ),
        "French": (
            "Bonjour ! Je suis CampusMind AI pour le bureau des bourses ZIT. Comment puis-je vous aider aujourd'hui ?",
            [
                "Demandez les dates limites 2026 ou les avis modifiés.",
                "Vérifiez l'éligibilité CGPA, les documents requis ou les frais.",
            ],
        ),
    },
    "identity_help": {
        "English": (
            "I am CampusMind AI, the Zaria Institute of Technology (ZIT) Bursary assistant. I can answer grounded questions about 2026 application deadlines and amendments, level and CGPA eligibility, required documents, bank disbursement rules, audit clearance holds, and fee schedules.",
            [
                "Try: \"When does the 2026 bursary close?\"",
                "Try: \"What documents are required to apply?\"",
            ],
        ),
        "Nigerian Pidgin": (
            "I be CampusMind AI, di ZIT Student Bursary assistant. I fit answer verified questions about 2026 closing date and notice changes, CGPA and level qualification, compulsory papers, bank payout rules, clearance holds, and bursary fees.",
            [
                "Try ask: \"When 2026 bursary go close?\"",
                "Try ask: \"Which paper I need carry apply?\"",
            ],
        ),
        "Hausa": (
            "Ni ne CampusMind AI, mataimakin tallafin karatu na ZIT. Zan iya amsa tambayoyi kan wa'adin 2026, sharuddan CGPA, takardun nema, biyan kudi ta banki, da kudaden sabis.",
            [
                "Gwada: \"Yaushe tallafin bursary na 2026 zai rufe?\"",
                "Gwada: \"Wadanne takardu ake bukata don nema?\"",
            ],
        ),
        "Yoruba": (
            "Èmi ni CampusMind AI, olùrànlọ́wọ́ Búúsárì ZIT. Mo lè dáhùn ìbéèrè nípa ọjọ́ ìparí 2026, ìtóye CGPA, àwọn ìwé ìforúkọsílẹ̀, ìsanwó sí báǹkì, àti àwọn owó ìtọ́jú.",
            [
                "Gbìyànjú: \"Ìgbà wo ni búúsárì 2026 máa parí?\"",
                "Gbìyànjú: \"Àwọn ìwé wo ni a nílò fún ìforúkọsílẹ̀?\"",
            ],
        ),
        "Igbo": (
            "Abụ m CampusMind AI, onye enyemaka ZIT Bursary. Enwere m ike ịza ajụjụ gbasara ụbọchị mmechi 2026, ntozu CGPA, akwụkwọ achọrọ, ụgwọ ụlọ akụ, na ụgwọ dị iche iche.",
            [
                "Nwalee: \"Kedu mgbe bursary 2026 ga-emechi?\"",
                "Nwalee: \"Kedu akwụkwọ dị mkpa maka itinye akwụkwọ?\"",
            ],
        ),
        "French": (
            "Je suis CampusMind AI, l'assistant des bourses ZIT. Je réponds aux questions sur les dates limites 2026, l'éligibilité CGPA, les documents requis, les paiements bancaires et les frais.",
            [
                "Essayez : \"Quand clôture la bourse ZIT 2026 ?\"",
                "Essayez : \"Quels documents sont requis pour postuler ?\"",
            ],
        ),
    },
    "thanks": {
        "English": (
            "You're welcome! Let me know if you have any other ZIT bursary questions.",
            [],
        ),
        "Nigerian Pidgin": (
            "No wahala at all! If you still get any ZIT bursary question, just ask me.",
            [],
        ),
        "Hausa": (
            "Ba komai! Idan kana da wata tambaya game da tallafin ZIT, ka sake tambaya.",
            [],
        ),
        "Yoruba": (
            "Kò tọ́pẹ́! Tí o bá ní ìbéèrè mìíràn nípa búúsárì ZIT, jọ̀wọ́ béèrè.",
            [],
        ),
        "Igbo": (
            "Nnọọ! Ọ bụrụ na ị nwere ajụjụ ọzọ gbasara ZIT bursary, biko jụọ.",
            [],
        ),
        "French": (
            "Avec plaisir ! N'hésitez pas si vous avez d'autres questions sur la bourse ZIT.",
            [],
        ),
    },
    "ack": {
        "English": (
            "Got it. Feel free to ask anytime you need help with the 2026 ZIT bursary.",
            [],
        ),
        "Nigerian Pidgin": (
            "Okay, no problem. Anytime you wan ask about 2026 ZIT bursary, I dey here.",
            [],
        ),
        "Hausa": (
            "Na gane. Kana iya tambaya a kowane lokaci game da tallafin ZIT na 2026.",
            [],
        ),
        "Yoruba": (
            "Ó dáa. O lè béèrè nígbàkúgbà tí o bá nílò ìrànlọ́wọ́ nípa búúsárì ZIT 2026.",
            [],
        ),
        "Igbo": (
            "Ọ dị mma. Nwee ike ịjụ mgbe ọ bụla ịchọrọ enyemaka maka ZIT bursary 2026.",
            [],
        ),
        "French": (
            "C'est noté. Posez votre question dès que vous avez besoin d'aide sur la bourse ZIT 2026.",
            [],
        ),
    },
    "goodbye": {
        "English": (
            "Goodbye! Wishing you success with your 2026 ZIT bursary application.",
            [],
        ),
        "Nigerian Pidgin": (
            "Bye! I wish you well with your 2026 ZIT bursary application.",
            [],
        ),
        "Hausa": (
            "Sai an jima! Ina yi maka fatan alheri a neman tallafin ZIT na 2026.",
            [],
        ),
        "Yoruba": (
            "Ó dàbọ̀! Mo rọ̀ ọ́ lóríire pẹ̀lú ìforúkọsílẹ̀ búúsárì ZIT 2026 rẹ.",
            [],
        ),
        "Igbo": (
            "Ka ọ dị! Eji m obi ụtọ na-ekpe ka ZIT bursary 2026 gị gaa nke ọma.",
            [],
        ),
        "French": (
            "Au revoir ! Bonne chance pour votre candidature à la bourse ZIT 2026.",
            [],
        ),
    },
}

_GREETING_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:hello|hi+|hey+|greetings|yo|sup|howdy|bonjour|salut|bonsoir|sannu|bawo|ndewo|kedu)"
    r"(?:\s+(?:there|everyone|all|sir|ma|madam|bro|boss|friend|team|bot|assistant|campusmind(?:\s+ai)?))*"
    r"|good\s+(?:morning|afternoon|evening|day)(?:\s+(?:o+|sir|ma|madam|there|all))*"
    r"|how\s+(?:far|body|you\s+dey|are\s+you(?:\s+doing)?|is\s+it\s+going)"
    r"|una\s+well\s+done"
    r"|wetin\s+dey\s+happen"
    r"|ina\s+kwana|e\s+kaaro|e\s+kaasan|e\s+kurole"
    r"|(?:abeg|please|kindly)(?=\s*,)"
    r")(?:[\s,!.:;\-–—]+|$)",
    flags=re.IGNORECASE,
)

_THANK_PREFIX_RE = re.compile(
    r"^\s*(?:thanks(?:\s+(?:a\s+lot|so\s+much|very\s+much))?|thank\s+you(?:\s+(?:so\s+much|very\s+much))?|thx|merci|nagode|na\s+gode|eshe|daalu)(?:[\s,!.:;\-–—]+|$)",
    flags=re.IGNORECASE,
)

_EXACT_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    (
        "goodbye",
        re.compile(
            r"^(?:bye+(?:\s+bye+)?|good\s*bye|good\s*night|see\s+(?:you|ya)(?:\s+later|\s+soon)?|take\s+care|later|o\s+dabo|au\s+revoir)[!.\s]*$",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "thanks",
        re.compile(
            r"^(?:(?:ok(?:ay)?|alright)\s+)?(?:thanks?(?:\s+(?:a\s+lot|so\s+much|very\s+much|for\s+(?:your\s+)?help))?|thank\s+you(?:\s+(?:so\s+much|very\s+much|for\s+(?:your\s+)?help))?|thx|much\s+appreciated|appreciated|god\s+bless(?:\s+you)?|nagode|na\s+gode|eshe|daalu|merci(?:\s+beaucoup)?)[!.\s]*$",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "identity_help",
        re.compile(
            r"^(?:who\s+(?:are|be)\s+you|what\s+(?:are|be)\s+you|what\s+is\s+(?:your\s+name|campusmind(?:\s+ai)?)|what\s+can\s+(?:you|i)\s+(?:do|help(?:\s+with)?|ask(?:\s+you)?)|what\s+do\s+you\s+(?:do|know|cover)|how\s+can\s+you\s+help(?:\s+me)?|wetin\s+you\s+(?:fit\s+do|sabi)|help(?:\s+me)?(?:\s+please)?)[?!.\s]*$",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "ack",
        re.compile(
            r"^(?:ok(?:ay)?|alright|got\s+it|noted|understood|cool|nice|great|fine|i\s+see|makes\s+sense|sure|perfect)[!.\s]*$",
            flags=re.IGNORECASE,
        ),
    ),
)


def strip_conversational_prefix(text: str) -> str:
    current = (text or "").strip()
    for _ in range(4):
        prev = current
        current = _GREETING_PREFIX_RE.sub("", current, count=1).strip()
        if _THANK_PREFIX_RE.match(current):
            candidate = _THANK_PREFIX_RE.sub("", current, count=1).strip()
            if len(candidate) >= 4:
                current = candidate
        if current == prev:
            break
    return current


def detect_conversational_turn(text: str) -> Optional[str]:
    clean = (text or "").strip()
    if not clean:
        return None
    for intent, pattern in _EXACT_PATTERNS:
        if pattern.match(clean):
            return intent
    stripped = strip_conversational_prefix(clean)
    if not stripped:
        return "greeting"
    for intent, pattern in _EXACT_PATTERNS:
        if pattern.match(stripped):
            return intent
    return None


def build_conversational_answer(
    conv_type: str,
    reply_language: ReplyLanguage,
) -> GroundedAnswer:
    copy_map = _CONVERSATIONAL_REPLY_COPY.get(conv_type, _CONVERSATIONAL_REPLY_COPY["greeting"])
    answer, steps = copy_map.get(reply_language, copy_map["English"])
    return GroundedAnswer(
        answer=answer,
        next_steps=list(steps),
        missing_information="None",
        cited_passage_ids=[],
        citation_warnings=[],
        reply_language=reply_language,
        raw_model_output=answer,
        latency_ms=0.0,
    )

