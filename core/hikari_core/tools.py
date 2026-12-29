"""Agent tools, core side (M7): things she can do on the Mac, behind the app's safety tiers.

Requests are recognised in the user's words before the LLM sees them (English and common Hinglish), not left to the
model: a 4B local model calls tools unreliably, and a missed or invented call is worse here than a missed chat line.
Each call goes to the app as `tool.request` with a tier, and the reply gets a note so she talks about it truthfully:

- `open_app` (tier **act**): the app shows a confirm dialog; the app is opened only on `tool.confirm {approved}`.
- `timer.set` / `timer.cancel` (tier **read**: they only touch her own state, nothing on the Mac): run at once and
  logged. When a timer rings she says so herself, in a turn of her own.

Every call ends with `tool.result`, so the app's Activity log and "working" signal see the outcome. `tool.confirm
{callId: "*"}` (the panic hotkey) refuses everything still waiting.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("hikari.tools")

APP_DIRS = (
    Path("/Applications"),
    Path("/Applications/Utilities"),
    Path("/System/Applications"),
    Path("/System/Applications/Utilities"),
    Path.home() / "Applications",
)
# What people say → the app's real name (checked against what's installed).
APP_ALIASES = {
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "code": "Visual Studio Code",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "settings": "System Settings",
    "system preferences": "System Settings",
    "preferences": "System Settings",
    "mail": "Mail",
    "email": "Mail",
    "music": "Music",
    "apple music": "Music",
    "messages": "Messages",
    "imessage": "Messages",
    "facetime": "FaceTime",
    "notes": "Notes",
    "calendar": "Calendar",
    "photos": "Photos",
    "maps": "Maps",
    "finder": "Finder",
    "terminal": "Terminal",
    "iterm": "iTerm",
    "word": "Microsoft Word",
    "excel": "Microsoft Excel",
    "powerpoint": "Microsoft PowerPoint",
    "teams": "Microsoft Teams",
    "whatsapp": "WhatsApp",
    "calculator": "Calculator",
    "app store": "App Store",
}
_FINDER = "/System/Library/CoreServices/Finder.app"

_VERB = r"(?:open|launch|start|run|fire up|pull up|bring up)"
_HI_VERB = r"(?:khol(?:o|do|na|iye|ke)?|chalu karo|chala(?:o|do))"
_OPEN_EN = re.compile(
    rf"\b{_VERB}\s+(?:up\s+)?(?:the\s+|my\s+)?(?P<app>[a-z0-9][\w .+&-]{{0,40}}?)(?:\s+(?:app|application))?"
    r"(?=\s*$|\s*[.,!?]|\s+(?:and|then|please|pls|for me|now|na|yaar|real quick)\b)",
    re.IGNORECASE,
)
_OPEN_HI = re.compile(rf"(?:^|[,.!?]\s*)(?:zara\s+)?(?P<app>[a-z0-9][\w .+&-]{{0,40}}?)\s+{_HI_VERB}\b", re.IGNORECASE)
# "open Spotify" / "Hikari, can you launch Figma?": clearly asking, so a name we can't find is worth mentioning.
_ASKS_TO_OPEN = re.compile(
    r"^\W*(?:(?:hey\s+)?\w+,\s*)?(?:please\s+|pls\s+|can you\s+|could you\s+)?(?:open|launch)\b", re.I
)
_NOT_A_REQUEST = re.compile(r"\b(?:don'?t|do not|never|didn'?t|did you|have you|why did)\b", re.IGNORECASE)

_NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "twenty-five": 25, "thirty": 30, "forty": 40,
    "forty-five": 45, "sixty": 60, "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "das": 10, "pandrah": 15,
    "bees": 20, "pachees": 25, "tees": 30,
}  # fmt: skip
_N = r"(?P<n>\d+(?:\.\d+)?|" + "|".join(sorted(_NUM_WORDS, key=len, reverse=True)) + ")"
_UNIT = r"(?P<unit>sec(?:ond)?s?|min(?:ute)?s?|mins?|hours?|hrs?|ghante?|minat)"
_TIMER = [
    re.compile(rf"\b{_N}[\s-]*{_UNIT}\s+(?:(?:ka|ki|ke|long)\s+)?(?:timer|alarm)\b", re.IGNORECASE),
    re.compile(rf"\b(?:timer|alarm)\s+(?:for|of|in)\s+{_N}\s*{_UNIT}\b", re.IGNORECASE),
    re.compile(rf"\bremind me in\s+{_N}\s*{_UNIT}(?:\s+to\s+(?P<what>[^.!?]{{1,60}}))?", re.IGNORECASE),
]
_HALF_HOUR = re.compile(r"\bhalf an? hour\s+(?:timer|alarm)\b|\b(?:timer|alarm)\s+for\s+half an? hour\b", re.I)
_CANCEL_TIMER = re.compile(
    r"\b(?:cancel|stop|clear|turn off|band karo)\b.{0,30}\b(?:timer|alarm)s?\b"
    r"|\b(?:timer|alarm)s?\s+(?:band|cancel|stop|clear)\s+kar(?:o|do|\s+do)\b",
    re.I,
)
_CANCEL_ALL = re.compile(r"\b(?:all|both|every|sab|sabhi|saare|sare)\b|सारे|सभी", re.I)
_MENTIONS_TIMER = re.compile(r"\b(?:timer|alarm)s?\b|टाइमर|अलार्म", re.I)
_SET_TIMER_INTENT = re.compile(
    r"(?:"
    r"\b(?:set|start|create|add|put|make|schedule|begin)\s+(?:me\s+|up\s+|on\s+)?"
    r"(?:a\s+|an\s+|another\s+|new\s+)?(?:[\w\s-]{0,30}\s+)?(?:timer|alarm)\b"
    r"|\bremind me in\b"
    r"|\b(?:timer|alarm)\s+(?:laga(?:o|\s+do)?|set\s+kar(?:o|\s+do)?|shuru\s+kar(?:o|\s+do)?|chalu\s+kar(?:o|\s+do)?)\b"
    r"|(?:टाइमर|अलार्म)\s*(?:लगा(?:ओ|\s*दो)?|सेट\s*कर(?:ो|\s*दो)?|शुरू\s*कर(?:ो|\s*दो)?|चालू\s*कर(?:ो|\s*दो)?)"
    r"|बाद याद दिला"
    r")",
    re.I,
)
_TIMER_QUESTION = re.compile(
    r"(?:"
    r"\b(?:how|what(?:'s)?|when(?:'s)?|which|where|is|are|does|has|have|will|any)\b"
    r"|\b(?:kitna|kitni|kitne|kab|kya|kaun|konsa|konsi|koi|bacha|bachi|bache|baaki|baki|khatam)\b"
    r"|(?:कितना|कितनी|कितने|कब|क्या|कौन|कोई|बाकी|बचा|बची|बचे|खत्म|पूरा)"
    r"|\?"
    r")",
    re.I,
)
_TIMER_STATUS = re.compile(
    r"(?:"
    r"\b(?:how much time|how long|how many (?:minutes?|mins?|seconds?|secs?|hours?|hrs?)|what(?:'s| is))\s+"
    r"(?:is\s+|are\s+)?(?:left|remaining)\b.{0,40}\b(?:timer|alarm)s?\b"
    r"|\b(?:how long|how much time)\s+(?:until|till|before)\b.{0,40}\b(?:timer|alarm)s?\b"
    r"|\b(?:time|minutes?|mins?|seconds?|secs?|hours?|hrs?)\s+(?:left|remaining)\b.{0,40}\b(?:timer|alarm)s?\b"
    r"|\b(?:is|are)\s+(?:my\s+|the\s+|any\s+)?[^.!?]{0,40}\b(?:timer|alarm)s?\s+"
    r"(?:still\s+)?(?:running|going|active|left)\b"
    r"|\b(?:what|which|any)\s+(?:timers?|alarms?)\s+(?:are\s+)?(?:running|active|set|left)\b"
    r"|(?:(?<!\bto )\bcheck|\bstatus of)\s+(?:my\s+|the\s+)?[^.!?]{0,30}\b(?:timer|alarm)s?\b"
    r"|\b(?:timer|alarm)s?\s+status\b"
    r"|\b(?:timer|alarm)s?\b.{0,30}\b(?:kitna|kitni|kitne)\s+"
    r"(?:time|samay|waqt|der|min(?:ute)?s?|sec(?:ond)?s?|ghante?)\s+(?:bacha|bachi|bache|baaki|baki|reh|raha|rahi)\b"
    r"|\b(?:kitna|kitni|kitne)\s+(?:time|samay|waqt|der|min(?:ute)?s?|sec(?:ond)?s?|ghante?)\s+"
    r"(?:bacha|bachi|bache|baaki|baki)\b.{0,30}\b(?:timer|alarm)s?\b"
    r"|\b(?:timer|alarm)s?\b.{0,20}\b(?:abhi\s+)?(?:chal raha|chal rahi|chal rahe|active|bacha)\s+(?:hai|hain)\b"
    r"|(?:टाइमर|अलार्म).{0,30}(?:कितना|कितनी|कितने)\s+"
    r"(?:समय|टाइम|वक्त|देर|मिनट|सेकंड|घंटे|घंटा)\s+(?:बचा|बची|बचे|बाकी|रह)"
    r"|(?:कितना|कितनी|कितने)\s+(?:समय|टाइम|वक्त|देर|मिनट|सेकंड|घंटे|घंटा)\s+"
    r"(?:बचा|बची|बचे|बाकी).{0,30}(?:टाइमर|अलार्म)"
    r"|(?:टाइमर|अलार्म).{0,20}(?:अभी\s+)?(?:चल रहा|चल रही|चल रहे|बचा)\s+(?:है|हैं)"
    r")",
    re.I,
)


def _is_timer_status_query(text: str) -> bool:
    """True when `text` asks about a timer's status rather than asking to create one."""
    if not _MENTIONS_TIMER.search(text):
        return False
    # Explicit creation commands ("Set a timer for 10 minutes to check my alarm",
    # "Can you set a 5 minute timer?", "Remind me in 5 minutes to check the timer")
    # must never be hijacked as status queries.
    if _SET_TIMER_INTENT.search(text):
        return False
    return bool(_TIMER_STATUS.search(text) or _TIMER_QUESTION.search(text))


_LABEL_STOPWORDS = frozenset(
    {
        "a", "an", "the", "my", "our", "this", "that", "one", "running", "active", "current", "remaining",
        "still", "on", "in", "for", "of", "to", "is", "are", "left", "all", "both", "every", "any", "cancel",
        "stop", "clear", "turn", "off", "check", "status", "timer", "timers", "alarm", "alarms", "please", "pls",
        "mera", "mere", "meri", "wala", "wale", "wali", "ka", "ki", "ke", "mein", "me", "koi", "abhi",
        "sab", "sabhi", "saare", "sare", "band", "karo", "kar", "do", "kya", "hai", "hain", "chal", "raha",
        "rahi", "rahe", "kitna", "kitni", "kitne", "time", "samay", "waqt", "der", "bacha", "bachi", "bache",
        "मेरा", "मेरे", "मेरी", "वाला", "वाले", "वाली", "का", "की", "के", "में", "कोई", "अभी", "सभी", "सारे",
        "बंद", "करो", "रद्द", "कैंसल", "क्या", "है", "हैं", "चल", "रहा", "रही", "रहे", "कितना", "कितनी", "कितने",
        "समय", "टाइम", "वक्त", "देर", "बचा", "बची", "बचे", "बाकी", "टाइमर", "अलार्म",
    }
)  # fmt: skip
MAX_TIMER_S = 24 * 3600


@dataclass
class Call:
    tool: str
    tier: str  # read | act | sensitive (protocol ToolRequest.tier)
    summary: str  # exactly what the confirm dialog / Activity log shows
    args: dict
    call_id: str = field(default_factory=lambda: f"c-{uuid.uuid4().hex[:10]}")


@dataclass
class Detected:
    calls: list[Call]
    notes: list[str]  # for the LLM, with this message only (never stored)
    asks_delay: bool = False
    reply: str | None = None  # filled by the hub only after the action has an outcome


def needs_app_lookup(text: str) -> bool:
    """Keep directory scans off the normal chat path, including timer-only requests."""
    return not _NOT_A_REQUEST.search(text) and any(
        not re.search(r"\b(?:timer|alarm)\b", m.group("app"), re.I)
        for rx in (_OPEN_EN, _OPEN_HI)
        for m in rx.finditer(text)
    )


def installed_apps(dirs: tuple[Path, ...] = APP_DIRS) -> dict[str, str]:
    """lower-case name → app name, for every .app in the usual folders."""
    apps: dict[str, str] = {"finder": "Finder"}
    for d in dirs:
        try:
            for p in d.iterdir():
                if p.suffix == ".app":
                    apps.setdefault(p.stem.lower(), p.stem)
        except OSError:
            continue
    return apps


def find_app(query: str, apps: dict[str, str]) -> str | None:
    q = re.sub(r"\s+", " ", query.lower().strip(" .,!?'\"")).removesuffix(" app")
    q = re.sub(r"^(?:the|my)\s+", "", q)
    if not q or len(q) > 40:
        return None
    alias = APP_ALIASES.get(q)
    if alias and alias.lower() in apps:
        return apps[alias.lower()]
    if q in apps:
        return apps[q]
    if len(q) >= 4:  # "visual studio" → Visual Studio Code, "chrome canary" → Google Chrome Canary
        hits = sorted((n for n in apps if n.startswith(q) or f" {q}" in f" {n}"), key=len)
        if hits:
            return apps[hits[0]]
    return None


def _seconds(n: str, unit: str) -> int:
    value = float(n) if re.fullmatch(r"\d+(?:\.\d+)?", n) else _NUM_WORDS[n.lower()]
    u = unit.lower()
    mult = 1 if u.startswith("sec") else 3600 if u.startswith(("hour", "hr", "ghant")) else 60
    return int(value * mult) if value <= MAX_TIMER_S else MAX_TIMER_S + 1


def label(seconds: int) -> str:
    """25-minute, 1-hour, 90-second, 1 hour 30 minute (for "a … timer")."""
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if seconds < 60:
        return f"{s}-second"
    parts = ([f"{h}-hour"] if h else []) + ([f"{m}-minute"] if m else []) + ([f"{s}-second"] if s and not h else [])
    return " ".join(parts)


def format_remaining(remaining_s: float, *, hindi: bool = False, hinglish: bool = False) -> str:
    """Human-readable remaining time, right to the minute for >= 1 minute."""
    if remaining_s <= 0:
        return "1 मिनट से कम" if hindi else "1 minute se kam" if hinglish else "less than a minute"
    if remaining_s < 60:
        s = max(1, round(remaining_s))
        if hindi:
            return f"{s} सेकंड"
        return f"{s} second{'s' if s != 1 else ''}"
    total_min = max(1, round(remaining_s / 60))
    h, m = divmod(total_min, 60)
    if hindi:
        parts = ([f"{h} घंटे"] if h else []) + ([f"{m} मिनट"] if m else [])
        return " ".join(parts)
    parts = ([f"{h} hour{'s' if h != 1 else ''}"] if h else []) + ([f"{m} minute{'s' if m != 1 else ''}"] if m else [])
    return " ".join(parts)


def _strip_edge_stopwords(text: str) -> str:
    """Trim leading/trailing filler words without corrupting internal words like 'water the plants'."""
    words = text.strip(" .,!?।").split()
    while words and words[0].lower() in _LABEL_STOPWORDS:
        words.pop(0)
    while words and words[-1].lower() in _LABEL_STOPWORDS:
        words.pop()
    return " ".join(words)


def _extract_duration(text: str) -> tuple[int | None, str | None, tuple[int, int] | None]:
    """Extract a timer duration (in seconds), optional 'to <what>' label, and matched span from `text`."""
    if m := re.search(
        r"(?<![\d.])(\d{1,6})\s*(सेकंड|मिनट|घंटे|घंटा)\s*(?:का |की |के |वाले |वाला )?(?:टाइमर|अलार्म|बाद याद दिला)", text
    ):
        return int(m[1]) * {"सेकंड": 1, "मिनट": 60, "घंटे": 3600, "घंटा": 3600}[m[2]], None, m.span()
    if m := re.search(
        r"\b(?:(?:timer for|remind me in) )?(\d{1,3})\s*(?:hours?|hrs?) (?:and )?(\d{1,3})\s*min(?:ute)?s?\b",
        text,
        re.I,
    ):
        if re.search(r"\b(?:timer|alarm|remind me in)\b", text, re.I):
            what = None
            if tail := re.match(r"\s+to ([^.!?]{1,60})", text[m.end() :], re.I):
                what = tail[1].strip()
            return int(m[1]) * 3600 + int(m[2]) * 60, what, m.span()
    if m := _HALF_HOUR.search(text):
        return 1800, None, m.span()
    for rx in _TIMER:
        if m := rx.search(text):
            what = (m.groupdict().get("what") or "").strip() or None
            return _seconds(m.group("n"), m.group("unit")), what, m.span()
    # Also match standalone duration right before "wala/wale/ka/ki/ke timer" or "for X minutes"
    if m := re.search(rf"\b{_N}[\s-]*{_UNIT}\s+(?:(?:wala|wale|wali|ka|ki|ke)\s+)?(?:timer|alarm)s?\b", text, re.I):
        return _seconds(m.group("n"), m.group("unit")), None, m.span()
    return None, None, None


def _extract_timer_target(text: str) -> dict:
    """Extract optional `seconds` and/or `label` filter from a timer status or cancel message."""
    args: dict = {}
    seconds, what, span = _extract_duration(text)
    if seconds is not None and seconds > 0:
        args["seconds"] = seconds
    if what:
        args["label"] = what
        return args
    # Check "timer for <label>" / "timer to <label>" (when <label> is not a duration)
    if m := re.search(r"\b(?:timer|alarm)\s+(?:for|to)\s+([^.!?।]{1,50})", text, re.I):
        cand = m.group(1).strip(" .,!?।")
        if cand and not re.match(rf"^(?:half an? hour|{_N}\s*{_UNIT})\b", cand, re.I):
            cleaned = _strip_edge_stopwords(cand)
            if cleaned:
                args["label"] = cleaned
                return args
    # Remove any already-recognized duration phrase (e.g. "half an hour") before inferring a label.
    label_text = f"{text[: span[0]]} timer {text[span[1] :]}" if span is not None else text
    # Check "<label> timer" (e.g. "cancel my tea timer", "how long left on the pasta timer")
    if m := re.search(
        r"(?:my|the|for|on|cancel|stop|clear|check|mera|mere|मेरा|मेरे)\s+"
        r"([a-zA-Z\u0900-\u097f][\w\u0900-\u097f -]{0,30}?)\s+"
        r"(?:(?:wala|wale|ka|ki|ke|वाला|वाले|का|की|के)\s+)?(?:timer|alarm|टाइमर|अलार्म)s?\b",
        label_text,
        re.I,
    ):
        cand = _strip_edge_stopwords(m.group(1))
        if cand:
            tokens = [w for w in re.split(r"[\s-]+", cand) if w]
            non_dur = [
                w
                for w in tokens
                if w.lower() not in _LABEL_STOPWORDS
                and not re.fullmatch(r"\d+(?:\.\d+)?", w)
                and w.lower() not in _NUM_WORDS
                and not re.fullmatch(_UNIT, w, re.I)
            ]
            if non_dur:
                args["label"] = cand
    return args


def countdown_reply(text: str) -> str | None:
    """Only accept a duration alone in response to a timer clarification."""
    value = text.strip().rstrip(" .!?।")
    if m := re.fullmatch(rf"(?:in |after |for )?{_N}\s*{_UNIT}(?: please| from now| baad)?", value, re.I):
        return f"timer for {m['n']} {m['unit']}"
    if m := re.fullmatch(r"(\d+)\s*(सेकंड|मिनट|घंटे|घंटा)(?: बाद| में)?", value):
        return f"{m[1]} {m[2]} का टाइमर"
    return None


def detect(text: str, apps: dict[str, str] | None = None, timers: int = 0) -> Detected:
    """The tool calls in one user message, and what to tell the LLM about them. `timers` = how many are running."""
    out = Detected([], [])
    if (
        not text.strip()
        or _NOT_A_REQUEST.search(text.replace("’", "'"))
        or re.search(r"बंद मत|मत (?:कर|लगा)|(?:nahi|nahin|mat) (?:kar(?:o|do|\s+do)|lagao)", text, re.I)
    ):
        return out
    # Timers first: "start a 25 minute timer" is a timer, not an app called "a 25 minute timer".
    seconds, what = None, None
    if _CANCEL_TIMER.search(text) or re.search(r"टाइमर (?:बंद|रद्द|कैंसल) कर", text):
        target = _extract_timer_target(text)
        if not target and (_CANCEL_ALL.search(text) or re.search(r"\b(?:timers|alarms)\b", text, re.I)):
            target["all"] = True
        out.calls.append(Call("timer.cancel", "read", "Cancel the running timer(s)", target))
        out.notes.append(
            "(You just cancelled their timer, as they asked. Say so in a few words.)"
            if timers
            else "(They asked you to cancel a timer, but none is running. Tell them briefly.)"
        )
    elif _is_timer_status_query(text):
        target = _extract_timer_target(text)
        out.calls.append(Call("timer.status", "read", "Check the running timer(s)", target))
        out.notes.append(
            "(Check the running timers and tell them how much time is left.)"
            if timers
            else "(They asked about a timer, but none is running. Tell them briefly.)"
        )
    else:
        seconds, what, _ = _extract_duration(text)
        if seconds is not None and not what:
            if m := re.search(r"\b(?:timer|alarm)\s+for\s+([^.!?।]{1,50})", text, re.I):
                cand = m.group(1).strip(" .,!?।")
                if cand and not re.match(rf"^(?:half an? hour|{_N}\s*{_UNIT})\b", cand, re.I):
                    what = cand
    if seconds is not None:
        if not 1 <= seconds <= MAX_TIMER_S:
            out.notes.append("(They asked for a timer you can't set: up to 24 hours only. Tell them briefly.)")
        else:
            about = f" to {what}" if what else ""
            out.calls.append(
                Call(
                    "timer.set",
                    "read",
                    f"Set a {label(seconds)} timer{about}",
                    {"seconds": seconds, **({"label": what} if what else {})},
                )
            )
            out.notes.append(
                f"(Already done: a {label(seconds)} timer{about} is running for them, and you'll tell them when "
                "it rings. Mention it in a few words.)"
            )
    if not seconds and re.search(r"\bremind me (?:to|about|at|tomorrow)\b", text, re.I):
        out.notes.append(
            "(No reminder was created. You can only set a countdown of up to 24 hours while the app runs. "
            "Ask how many minutes or hours from now.)"
        )
    if re.search(r"\b(?:weather|forecast|mausam)\b|मौसम", text, re.I):
        out.notes.append("(No live weather data is available. Say so without guessing the conditions.)")
    # A reminder label can contain a request for later ("remind me in 5 minutes to open Safari").
    # It is never an instruction to start that app now.
    if reminder := re.search(r"\bremind me\b|\b(?:set|add|schedule|create) (?:a )?reminder\b", text, re.I):
        text = text[: reminder.start()]
    apps = installed_apps() if apps is None else apps
    for rx in (_OPEN_EN, _OPEN_HI):
        for m in rx.finditer(text):
            query = m.group("app")
            if re.search(r"\b(?:timer|alarm)\b", query, re.I):
                continue
            name = find_app(query, apps)
            if name and not any(c.args.get("app") == name for c in out.calls):
                out.calls.append(Call("open_app", "act", f"Open {name}", {"app": name}))
                out.notes.append(
                    f"(Waiting for their OK: {name} opens once they click Allow in the confirm dialog on their "
                    f"screen. That dialog is only for {name}. Tell them in a few words; don't say it's open yet.)"
                )
            elif not name and rx is _OPEN_EN and len(text.split()) <= 8 and _ASKS_TO_OPEN.match(text):
                out.notes.append(
                    f'(They asked you to open "{query.strip()}", but no app by that name is installed on this Mac. '
                    "Tell them briefly and ask which app they mean.)"
                )
    if len(out.notes) > 1:  # small models mention one and forget the rest unless told there are several
        items = " ".join(f"{i}) {n.strip('()')}" for i, n in enumerate(out.notes, 1))
        out.notes = [f"(They asked for {len(out.notes)} things; mention each one, briefly: {items})"]
    return out


async def open_app(name: str) -> None:
    target = _FINDER if name == "Finder" else name
    proc = await asyncio.create_subprocess_exec(
        "open", "-a", target, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE
    )
    _, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(err.decode(errors="replace").strip() or f"open exited {proc.returncode}")
