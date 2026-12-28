"""Keep model prose and untrusted source suggestions separate from UI links."""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from engine.turn_view import local


@dataclass(frozen=True)
class Draft:
    body: str
    citation_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TableDraft:
    """Structural candidates only. Neither field has passed the evidence checks."""

    table: str
    body: str

    @property
    def has_explanation(self) -> bool:
        return self.body != self.table


# Tolerate legacy Markdown returned instead of the envelope. Discard destinations
# even for internal URLs. Keep inline claims visible to the usual fact checks.
_INLINE = re.compile(r"!?\[([^\[\]\n]*)\]\(([^()\n]*(?:\([^()\n]*\)[^()\n]*)*)\)")
_RESIDUE = re.compile(r"\]\s*[\[(]|(?im:^[ \t]*\[[^\]\n]+\]:)|(?i:https?://)|<[^>]+>")


def read(raw, sources):
    """Decode a completed response. Malformed metadata never validates a claim."""
    text = raw.strip()
    requested = []
    if text.startswith("{"):
        data = json.loads(text)
        text = data.get("body")
        if not isinstance(text, str):
            raise ValueError("missing answer body")
        ids = data.get("citation_ids")
        if isinstance(ids, list):
            requested.extend(x for x in ids if isinstance(x, str) and x in sources)

    def unwrap(match):
        label, target = match.groups()
        if target in sources:
            requested.append(target)
        if label in sources or label in sources.values() or label == target:
            return ""
        return label

    if _INLINE.search(text):
        lines = []
        for line in text.splitlines():
            prose = _INLINE.sub(unwrap, line)
            if line != prose:
                prose = re.sub(r"（\s*）|\(\s*\)", "", prose).strip()
                if not prose.strip(" ·,，。、;；|"):
                    continue
            lines.append(prose)
        text = "\n".join(lines)
    if _RESIDUE.search(text):
        raise ValueError("unsafe answer markup")
    return Draft(text.strip(), tuple(dict.fromkeys(requested)))


_DIVIDER = re.compile(r":?-{3,}:?")
_RANK = re.compile(r"^\d+[.)、]\s+")
_ANNOTATION = re.compile(r"(?:（[^（）]+）|\([^()]+\))$")


def _label(cell: str, subjects: set[str]) -> str:
    # Match whole row labels, including numeric names, with optional emphasis,
    # ordinal and trailing annotation. Never rewrite the candidate itself.
    value = _RANK.sub("", cell.replace("**", "").strip()).casefold()
    if value in subjects:
        return value
    return _ANNOTATION.sub("", value).rstrip()


def split_table(
    body: str,
    *,
    allow_explanation: bool = False,
    required_subjects: Iterable[str] = (),
    subject_column: int | None = None,
) -> TableDraft:
    """Split a sanitized read(...).body at one complete, UI-renderable table.

    Validate .table with the original table rules. If .has_explanation, check
    the whole .body for evidence and budgets and audit it before publication.
    A rejected explanation need not invalidate the independently checked table.
    Set subject_column to the zero-based road field when the layout fixes it.
    """
    if type(allow_explanation) is not bool:
        raise ValueError("explicit explanation policy required")
    if not isinstance(body, str) or _RESIDUE.search(body) or "\x00" in body:
        raise ValueError("invalid table body")
    text = body.replace("\r\n", "\n").strip()
    if text.splitlines() != text.split("\n") or re.search(
        r"(?m)^[ \t]*(?:```|~~~)", text
    ):
        raise ValueError("invalid Markdown block")
    lines = text.split("\n")
    # The UI consumes contiguous pipe-delimited lines. Never choose one of
    # several tables or let a broken row disappear into the surrounding prose.
    indices = [i for i, line in enumerate(lines) if "|" in line]
    if len(indices) < 3 or indices[-1] - indices[0] + 1 != len(indices):
        raise ValueError("expected one contiguous Markdown table")
    block = [lines[i].strip() for i in indices]
    if any(not (row.startswith("|") and row.endswith("|")) for row in block):
        raise ValueError("incomplete table row")
    cells = [[cell.strip() for cell in row[1:-1].split("|")] for row in block]
    header, divider, *rows = cells
    if any(len(row) != len(header) or not any(row) for row in cells):
        raise ValueError("empty row or unequal columns")
    if not all(_DIVIDER.fullmatch(c) for c in divider) or any(
        all(_DIVIDER.fullmatch(c) for c in row) for row in [header, *rows]
    ):
        raise ValueError("invalid or multiple table separators")

    # Prefer an explicit field position. Otherwise require all names to occur
    # in one column so an unrelated number cannot complete a mixed comparison.
    if isinstance(required_subjects, str):
        required_subjects = (required_subjects,)
    subjects = {name.strip().casefold() for name in required_subjects}
    if subject_column is not None and (
        type(subject_column) is not int or not 0 <= subject_column < len(header)
    ):
        raise ValueError("invalid subject column")
    if subjects and not any(
        subjects <= {_label(c, subjects) for c in column}
        for index, column in enumerate(zip(*rows, strict=True))
        if subject_column is None or index == subject_column
    ):
        raise ValueError("missing table subjects")
    table = "\n".join(block)
    if not allow_explanation:
        return TableDraft(table, table)
    before = "\n".join(lines[: indices[0]]).strip()
    after = "\n".join(lines[indices[-1] + 1 :]).strip()
    return TableDraft(table, "\n\n".join(s for s in (before, table, after) if s))


def catalog(result, lang):
    """Only allow IDs supplied by this computation, with canonical local titles."""
    from engine.knowledge import NOTES

    context = result.get("road_context") or {}
    shown = context.get("presented_options")
    allowed = None
    if shown is not None:
        # The graph also contains alternatives saved for later turns. Their
        # sources do not support a different, narrower selection.
        allowed = {
            opt["card"]
            for case in result.get("advice", ())
            for opt in case.get("options", ())
            if opt["id"] in shown.get(case["road"], ()) and opt.get("card")
        }
        if "method" in context.get("sections", ()):
            allowed.add("road_week")
        if any(key.startswith("M") for key in (context.get("offered_options") or ())):
            allowed.add("measures")
    sources = {}
    for card in result.get("citations") or ():
        if not isinstance(card, dict):
            continue
        key = card.get("id")
        if not isinstance(key, str) or (allowed is not None and key not in allowed):
            continue
        if key == "road_week":
            sources[key] = local(
                lang, "道路周对比计算方法", "Weekly road method", "Cách tính theo tuần"
            )
        elif key in NOTES:
            sources[key] = NOTES[key]["i18n"][lang][0]
    return sources


def links(sources, lang, ids=()):
    """The presenter owns both labels and hrefs, including for legacy drafts."""
    chosen = [key for key in ids if key in sources] or list(sources)
    parts = []
    for key in chosen:
        href = (
            "/knowledge/source?id=road_week"
            if key == "road_week"
            else f"/knowledge?lang={lang}#{key}"
        )
        parts.append(f"[{sources[key]}]({href})")
    return " · ".join(parts)


@dataclass(frozen=True)
class CalendarScope:
    """The excluded pairs explain the filter; they supply no measured values."""

    retained: tuple[tuple[str, str], ...]
    excluded: tuple[tuple[str, str], ...]

    @classmethod
    def from_results(cls, result, parent):
        def pairs(row):
            return tuple(
                zip(
                    row.get("previous_dates", ()),
                    row.get("current_dates", ()),
                    strict=True,
                )
            )

        retained = pairs(result)
        context = result["road_context"]
        excluded = context.get("excluded_pairs") or ()
        if not excluded and result.get("preview"):
            mask = set(context.get("exclude_dates") or ())
            excluded = [pair for pair in pairs(parent) if mask.intersection(pair)]
        return cls(
            retained, tuple((a, b) for a, b in excluded if (a, b) not in retained)
        )


# A local date interval is one structured claim. Recognize only verified
# boundary pairs, never add their individual years or day numbers to a whitelist.
_LOCAL_SPAN = re.compile(
    r"(?<!\d)(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*日?\s*"
    r"(?:至|到|[-–—~])\s*(?:(\d{4})\s*年\s*)?(?:(\d{1,2})\s*月\s*)?"
    r"(\d{1,2})\s*[日号]"
)


def canonical_dates(text, book):
    from datetime import date

    periods = [book.get(k) for k in ("previous", "current")]
    allowed = {
        tuple(p) for p in periods if isinstance(p, (list, tuple)) and len(p) == 2
    }
    if len(allowed) == 2:
        allowed.add((periods[0][0], periods[1][1]))

    def resolve(m):
        year, month, day, year2, month2, day2 = m.groups()
        candidates = set()
        for start, end in allowed:
            try:
                a = date(int(year or start[:4]), int(month), int(day))
                b = date(int(year2 or a.year), int(month2 or month), int(day2))
            except (TypeError, ValueError):
                continue
            if (a.isoformat(), b.isoformat()) == (start, end):
                candidates.add(f"{start} 至 {end}")
        if len(candidates) != 1:
            raise ValueError("unsupported calendar interval")
        return candidates.pop()

    text = _LOCAL_SPAN.sub(resolve, text)
    if "月" not in text:
        return text
    known = set(_DATE.findall(json.dumps(book, ensure_ascii=False)))

    def listed(match):
        year, month, days = match.groups()
        result = []
        for day in re.findall(r"\d+", days):
            suffix = f"-{int(month):02}-{int(day):02}"
            choices = [d for d in known if d.endswith(suffix) and (not year or d.startswith(year))]
            if len(choices) != 1:
                raise ValueError("unsupported or ambiguous calendar date")
            result.append(choices[0])
        return "、".join(result)

    return re.sub(r"(?<!\d)(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*"
                  r"(\d{1,2}(?:\s*日?\s*[、,，和及]\s*\d{1,2})*)\s*[日号]", listed, text)


# Protect complete atoms rather than individual digits (a ratio is not two counts).
_ATOM = re.compile(
    r"\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}|[+−-]?\d+(?:[.,]\d+)?(?:/\d+|%|\s*mph)?", re.I
)


@dataclass(frozen=True)
class RewriteSource:
    text: str
    names: tuple[str, ...]

    def signature(self, text):
        atoms = tuple(
            re.sub(r"\s+", "", m[0]).lower().replace(",", ".")
            for m in _ATOM.finditer(text)
        )
        labels = tuple((name, text.count(name)) for name in self.names if name in text)
        return atoms, labels

    def accepts(self, text):
        return self.signature(text) == self.signature(self.text)


def canonical_hours(text):
    # Normalize display-only 12-hour bounds into the same validated
    # intervals. Do not turn unqualified counts or durations into clocks.
    def canonical(match):
        a, left, b, right = match.groups()
        def hour(value, meridiem):
            return int(value) % 12 + (12 if meridiem.lower() == "pm" else 0)
        start = hour(a, left or right)
        end = hour(b, right)
        if left and not end and start:
            end = 24
        return f"{start:02}:00–{end:02}:00"

    text = re.sub(
        r"(?<![\d:.])(1[0-2]|0?[1-9])(?::00)?\s*(am|pm)?\s*(?:[–—~-]|to)\s*"
        r"(1[0-2]|0?[1-9])(?::00)?\s*(am|pm)\b", canonical, text, flags=re.I)
    return re.sub(
        r"(?<![\d:.])(\d{1,2})\s*(?:[–—~-]|至|到)\s*(\d{1,2})\s*(?:点|时|h\b)",
        lambda m: f"{int(m[1]):02}:00–{int(m[2]):02}:00", text, flags=re.I)


# These describe the output grammar, never user intent. The writer cannot
# select a new population, compute a delta, or declare source availability.
_LINK_WORD = re.compile(r"链接|超链|网址|連結|\b(?:urls?|hyperlinks?|links?|liên kết|đường dẫn)\b", re.I)
_CLAUSE = re.compile(r"([。！？;；，,\n]|\.(?=\s|$))")
_RATIO = re.compile(r"(?<![\d./-])(\d+)\s*(?:/|／|out of|of|trên)\s*(\d+)(?![\d/:-])", re.I)
_DATE = re.compile(r"(?<!\d)\d{4}-\d\d-\d\d(?!\d)")
_INTERVAL = re.compile(
    r"(?<![\d:])(\d{1,2}):00(?:\s*(?:[–—~至-]|to|đến)\s*(\d{1,2}):00)?(?!\d)", re.I)
_NUMBER = r"[+−-]?\d+(?:\.\d+)?"
_UNIT = r"(?:mph|km/h|kph|公里/小时|英里/小时)"
_MEASURE = re.compile(
    rf"(?<![\d.])(?:({_NUMBER})\s*({_UNIT})?\s*(?:→|->|to|[降升]?[至到]|sang)\s*)?"
    rf"({_NUMBER})\s*({_UNIT})(?![a-z])", re.I)
_DAY = re.compile(r"(?<![\d./])(\d+)\s*(?:个?\s*(?:可比|变慢|降速|变快|可比较|配对)?天|个?\s*(?:可比|变慢|降速|变快)日|"
                  r"(?:(?:comparable|matched|slower|faster|valid|paired)\s+)?days?\b|ngày\b)", re.I)
_PARENT = re.compile(r"母集|父集|原统计|整周|全周|总体|整组|原样本|原周|parent|full (?:week|series|sample)|"
                     r"whole week|overall|weekly series|cả tuần|toàn tuần|tổng thể", re.I)
_CHILD = re.compile(r"子集|核查|核验|这对|这一天|当天|单日|subset|inspection|this pair|that day|"
                    r"single day|tập con|ngày này", re.I)
_RELATION = re.compile(r"一致|相容|不矛盾|不冲突|并不矛盾|consistent with|compatible with|"
                       r"contradict|phù hợp|mâu thuẫn", re.I)
_WINDOW = re.compile(r"整(?:段|窗|班)|全(?:天|时段|日|窗)|窗口(?:均|降)|\b(?:window|all.day|whole shift|"
                     r"full shift|whole period|full period)\b|cả ngày|toàn (?:khung|ca)", re.I)
_PEAK = re.compile(r"峰时|峰值|高峰|最(?:大降幅|突出小时)|该小时|同一?小时|peak|same hour|that hour|"
                   r"cao điểm|cùng giờ", re.I)
_OMIT = re.compile(r"剔除|去掉|排除|omit|remov|exclud|without|bỏ |loại ", re.I)
_GAP = re.compile(r"差距|相差|gap|chênh lệch", re.I)
_SLOWER = re.compile(r"降(?:速|幅|低)?|减速|下滑|减少|慢|↓|\b(?:lost|loss|fell|fall|down|lower|"
                     r"slower|slowed|drop(?:ped)?|declin(?:ed|e)|decreas(?:ed|e)|giảm|chậm)\b", re.I)
_FASTER = re.compile(r"升|增|提速|加快|变快|快|↑|\b(?:gained|gain|rose|rise|up|higher|faster|"
                     r"increas(?:ed|e)|sped up|improved|tăng|nhanh)\b", re.I)
_LEVEL = re.compile(r"均速|速度(?:为|是|水平)|读数|\b(?:read|recorded|mean speed|speed(?: was| of| is)?|"
                    r"level|averaged|tốc độ)\b", re.I)
_BEFORE = re.compile(r"前周|上周|较早|before|previous|earlier|tuần trước", re.I)
_AFTER = re.compile(r"本周|后周|较近|after|current|recent|tuần sau", re.I)
_CHANGE = re.compile(r"变化|变动|改变|差值|幅度|\bchange(?:d)?\b|thay đổi", re.I)
_TOTAL = re.compile(r"可比|可比较|能比|comparable|matched|so sánh", re.I)
_PAIR = re.compile(r"配对数|有效配对|pairs?\b|cặp", re.I)


def _role(left, right, value):
    """Bind a local predicate to the measurement, including postfix directions."""
    if "Δ" in left or (value[0] in "+−-" and re.search(
            r"(?:降幅|loss|drop|mức giảm)\s*[:：]?\s*$", left, re.I)):
        return "drop"
    postfix = re.match(r"\s*(?:mph\s*)?(slower|faster|lower|higher|drop|loss|gain|chậm|nhanh|的?降幅|的?增幅)\b", right, re.I)
    label = postfix[1] if postfix else left
    # A named value following a heading has its own predicate. A bare
    # number after a colon still belongs to the heading ("loss: 2 mph").
    local_label = re.split(r"[:：](?!\d{2}\b)", label)[-1]
    if any(p.search(local_label) for p in (_BEFORE, _AFTER, _LEVEL, _SLOWER, _FASTER, _CHANGE)):
        label = local_label
    # Absolute speed extrema describe a level, even when the heading
    # contains the comparative adjective also used for a speed change.
    label = re.sub(r"最慢|最快|slowest|fastest|chậm nhất|nhanh nhất", " level ", label, flags=re.I)
    if _SLOWER.search(label) and _FASTER.search(label):
        raise ValueError("separate changes with different directions")
    if _SLOWER.search(label):
        return "slower"
    if _FASTER.search(label):
        return "faster"
    if value[0] in "+−-":
        return "change"
    if _CHANGE.search(label):
        return "magnitude"
    if _BEFORE.search(label):
        return "before"
    if _AFTER.search(label):
        return "after"
    return "level" if _LEVEL.search(label) else "unsigned"


def _day_role(text):
    if _TOTAL.search(text):
        return "total"
    if _SLOWER.search(text):
        return "slower"
    if _FASTER.search(text):
        return "faster"
    return "total"


@dataclass(frozen=True)
class ClaimContext:
    """A table row or a continuous statement supplies the keys for its facts."""

    roads: frozenset = frozenset()
    bounds: tuple = ()
    focus: str = ""
    dates: frozenset = frozenset()
    population: str = ""
    omission: bool = False
    pending_direction: str = ""

    def refine(self, label, names, dates):
        # A fresh subject or population begins a new record. A punctuation
        # mark alone cannot reset an hour, date or denominator.
        parent = _PARENT.search(label) or _RELATION.search(label)
        child = _CHILD.search(label)
        population = "inspection" if child else "parent" if parent else ""
        base = self
        if (names and self.roads and names != self.roads) or (
                population and self.population and population != self.population):
            base = ClaimContext(roads=names or self.roads)
        bounds = base.bounds
        focus = base.focus
        match = _INTERVAL.search(label)
        if match:
            start = int(match[1])
            bounds = (start, int(match[2]) if match[2] else start + 1)
            focus = ""
        if _WINDOW.search(label) or _PEAK.search(label):
            focus = "window" if _WINDOW.search(label) else "peak"
            if not match:
                bounds = ()
        omission = bool(_OMIT.search(label)) or (base.omission and not dates)
        # Direction and magnitude may be in adjacent clauses. Carry a
        # single unquantified predicate only to a matching magnitude.
        pending = ""
        if not _MEASURE.search(label) and not _DAY.search(label) and not _RATIO.search(label):
            directions = list(_SLOWER.finditer(label)) + list(_FASTER.finditer(label))
            if directions:
                pending = max(directions, key=lambda m: m.start())[0]
        return ClaimContext(names or base.roads, bounds, focus, dates or base.dates,
                            population or base.population, omission, pending)

    def select(self, rows, label, book):
        choices = [r for r in rows if not self.roads or r.road in self.roads or r.basis == "gap"]
        if self.bounds:
            choices = [r for r in choices if r.hours == self.bounds]
        if self.roads and not self.dates and not book.get("inspection"):
            coverage = [r for r in choices if r.basis == "coverage" and r.road in self.roads]
            if coverage and {r.road for r in coverage} == self.roads:
                return coverage
        if book.get("basis") == "inspection" or book.get("inspection"):
            if self.population != "parent":
                return [r for r in choices if r.basis == "inspection"]
            if not book.get("inspection"):
                return [r for r in choices if r.basis == "parent"]
            choices = [r for r in choices if r.basis != "inspection"]
        if _GAP.search(label) and any(r.basis == "gap" for r in choices):
            return [r for r in choices if r.basis == "gap"]
        if self.omission and any(r.basis == "omission" for r in choices):
            return [r for r in choices if r.basis == "omission" and self.dates <= set(r.dates)]
        if re.search(r"原榜|原窗口|筛选前|prior window|original ranking|before filtering", label, re.I):
            return [r for r in choices if r.basis == "prior"]
        focus = self.focus or book.get("focus_basis")
        allowed = {focus} if focus else {"window", "peak"}
        if self.bounds and not focus:
            allowed.add("hour")
        choices = [r for r in choices if r.basis in allowed]
        if self.dates and not book.get("inspection"):
            return [r for r in choices if self.dates <= set(r.dates)]
        return [r for r in choices if not r.dates]


def _day_counts(text, header):
    """Read each count with its own modifiers, not those of another count."""
    tokens = list(_DAY.finditer(text))
    for i, m in enumerate(tokens):
        left = text[tokens[i-1].end() if i else 0:m.start()]
        right = text[m.end():tokens[i+1].start() if i+1 < len(tokens) else len(text)]
        # A denominator before this count is not a modifier of the
        # numerator. A direction can govern the whole pair of counts.
        modifiers = (m[0], right, left, header)
        if i and _TOTAL.search(tokens[i-1][0]):
            modifiers += (text[:tokens[i-1].start()],)
        for fragment in modifiers:
            if _TOTAL.search(fragment) or _SLOWER.search(fragment) or _FASTER.search(fragment):
                role = _day_role(fragment)
                break
        else:
            role = "total"
        yield int(m[1]), role


def _bind_part(part, rows, header, book, point=None):
    """Intersect candidates for every typed atom in a clause or table cell."""
    label = header + " " + part
    for m in _RATIO.finditer(part):
        ratio = (int(m[1]), int(m[2]))
        if not point and not book.get("basis") and not book.get("inspection"):
            if re.search(r"network|全网|mạng", label, re.I) and m[0] == book.get("network_pairs"):
                continue
            if re.search(r"读数|samples?|readings?|mẫu", label, re.I) and m[0] in book.get("sample_rule", ""):
                continue
        days = bool(re.search(r"(?<!全)天|变慢日|可比日|days?\b|ngày", label, re.I))
        pairs = not days and _PAIR.search(label)
        faster = _FASTER.search(label) and not _SLOWER.search(label)
        hours = not (days or pairs) and re.search(r"小时数|达标小时|hours\b|số giờ", label, re.I)
        if hours:
            rows = [r for r in rows if r.hour_counts == ratio]
        else:
            rows = [r for r in rows
                    if (not pairs and (r.faster if faster else r.slower, r.total) == ratio)
                    or (not days and r.pairs == ratio)]
        if not rows:
            raise ValueError("ratio does not match the stated population")
    text = _RATIO.sub(" ", part)
    # A column header supplies the unit and role for bare cells.
    if header and re.fullmatch(r"\s*\d+\s*", text) and re.search(r"天数|days?\b|số ngày", header, re.I):
        if not any(getattr(r, _day_role(header)) == int(text) for r in rows):
            raise ValueError("day count does not match the column")
        return " "
    if header and re.fullmatch(r"\s*" + _NUMBER + r"\s*", text) and (
            re.search(r"mph|均速|降幅|speed|loss|drop|tốc độ", header, re.I)):
        text += " mph"
    listed = _DATE.findall(text)
    for count, role in _day_counts(text, header):
        if len(listed) > 1 and "、" in text:
            # Enumerations are themselves evidence. A count of listed
            # days is valid only if the entire set matches a single row.
            explicit = _SLOWER.search(label) or _FASTER.search(label) or _TOTAL.search(label)
            rows = [r for r in rows if len(listed) == len(set(listed)) == count
                    and any(days == set(listed) and (not explicit or kind == role)
                            for kind, days in r.day_sets)]
        else:
            rows = [r for r in rows if getattr(r, role) == count]
        if not rows:
            raise ValueError("day count does not match the stated population")
    previous = 0
    for m in _MEASURE.finditer(text):
        before, unit, value, suffix = m.groups()
        if any(u and u.lower() not in ("mph", "英里/小时") for u in (unit, suffix)):
            raise ValueError("only observed mph values are supplied")
        role = "after" if before else _role(header + " " + text[previous:m.start()], text[m.end():], value)
        previous = m.end()
        number = Decimal(value.replace("−", "-"))
        if before:
            start = Decimal(before.replace("−", "-"))
            rows = [r for r in rows if r.matches(start, "before")]
        rows = [r for r in rows if r.matches(number, role)]
        if not rows:
            raise ValueError("speed, direction or interval does not match the stated population")
    return _DAY.sub(" ", _MEASURE.sub(" ", text))


def bind_claims(text, book):
    """Resolve structural evidence before validating any measured value."""
    from engine.evidence_scope import ClaimRow, claim_rows

    if book.get("render_sources") and _LINK_WORD.search(text):
        raise ValueError("omit all link commentary, the presenter supplies verified links")
    text = canonical_hours(canonical_dates(text.replace("**", ""), book))
    rows = tuple(claim_rows(book))
    point = book.get("point_reference")
    if point:
        sensor = re.compile(r"(?<![\d.])" + re.escape(point["sensor"]) + r"(?![\d.]|\s*(?:mph|%|/))", re.I)
        if not (sensor.search(text) or point["day"] in text):
            point = None
        else:
            rows = tuple(r for r in rows if r.hours == tuple(point["hours"]))

    names = {r.road for r in rows if r.road}
    dates = {d for r in rows for d in r.dates}
    periods = {tuple(book[k]) for k in ("previous", "current") if book.get(k)}
    if len(periods) == 2:
        periods.add((book["previous"][0], book["current"][1]))

    def subjects(value):
        return frozenset(name for name in names if (
            re.search(r'(?<![\d:./])' + re.escape(name) + r'(?![\d:.%/]|后|\s*(?:mph|天|日|个|days?))', value, re.I)
            if name.isdigit() else name.casefold() in value.casefold()))

    def date_keys(value):
        found = _DATE.findall(value)
        # A list of independent days is not the key of a single pair.
        if len(found) > 1 and not any(set(found) <= set(r.dates) for r in rows) and "、" in value:
            return frozenset()
        # Remove only complete reporting periods, not arbitrary dates
        # inside them. Two displayed weeks are not four row filters.
        if found and periods:
            for start, end in periods:
                if start != end:
                    value = re.sub(re.escape(start) + r"\s*(?:至|–|—|to|đến)\s*" + re.escape(end),
                                   " ", value, flags=re.I)
            found = _DATE.findall(value)
        return frozenset(found) if dates or book.get("inspection") else frozenset()

    residual = []
    headers = []
    context = ClaimContext()
    for line in text.splitlines():
        table = line.strip().startswith("|")
        cells = line.strip().strip("|").split("|") if table else [line]
        if table:
            if not headers:
                headers = cells
            # Row keys can appear to either side of the value. A column's
            # metric or population applies only to its own cell.
            keys = " ".join(c for c in cells if not _MEASURE.search(c) and not _RATIO.search(c))
            context = ClaimContext().refine(keys, subjects(line), date_keys(keys))
        else:
            if headers or not line.strip():
                context = ClaimContext()
            headers = []
        checked = []
        for col, cell in enumerate(cells):
            current = context
            header = headers[col] if col < len(headers) else ""
            # In a two-column metric/value table the first column is
            # a row header. Do not borrow a unit from an unrelated row.
            if table and len(cells) == 2 and col == 1 and not subjects(cells[0]):
                header = cells[0] + " " + header
            for part in _CLAUSE.split(cell):
                if not part or _CLAUSE.fullmatch(part):
                    checked.append(part)
                    continue
                label = header + " " + part
                mentioned = subjects(part)
                if point and (sensor.search(part) or (point["day"] in part and not mentioned)):
                    clocks = [(int(m[1]), int(m[2]) if m[2] else int(m[1])+1)
                              for m in _INTERVAL.finditer(label)]
                    if (mentioned and _MEASURE.search(part) or
                            any(d != point["day"] for d in _DATE.findall(part)) or
                            any(t != tuple(point["hours"]) for t in clocks)):
                        raise ValueError("separate the observation and the weekly comparison")
                    record = ClaimRow(point["sensor"], "point", tuple(point["hours"]), after=point["level_mph"])
                    rest = _bind_part(part, [record], header, book, point)
                    checked.append(sensor.sub(" ", rest.replace(point["day"], " ")))
                    continue
                prior = current
                current = current.refine(label, mentioned, date_keys(label))
                choices = current.select(rows, label, book)
                predicate = ""
                if (not table and prior.pending_direction and _CHANGE.search(part)
                        and not (_SLOWER.search(part) or _FASTER.search(part))
                        and (current.roads, current.bounds, current.focus, current.dates, current.population)
                        == (prior.roads, prior.bounds, prior.focus, prior.dates, prior.population)):
                    predicate = prior.pending_direction
                checked.append(_bind_part(part, choices, predicate or header, book))
            if not table:
                context = current
        residual.append((" " if table else "").join(checked))
    return "\n".join(residual)


@dataclass(frozen=True)
class EvidenceLine:
    """One indivisible, server-rendered row in the current reply's scope."""
    subjects: tuple[str, ...]
    text: str


# Bound the selection menu independently from the eight-record response.
MAX_EVIDENCE_LINES = 96
MAX_SELECTED_RECORDS = 8


def _period(bounds):
    return f"{bounds[0]:02d}:00–{bounds[1]:02d}:00"


def _hour(h):
    return _period((h, h + 1))


def _mph(value):
    # Avoid displaying a nonzero change as 0.00 mph.
    if 0 < abs(value) < .005:
        return f"{value:.9f}".rstrip("0").rstrip(".")
    return f"{value:.2f}"


def _recurrence(row):
    return (row.get("days_slower", row.get("slower")),
            row.get("comparable_days", row.get("comparable")))


def _record_comparisons(active, focus, window, add, t):
    if len(active) != 2:
        return
    names = tuple(item["road"] for item, _ in active)
    for basis in ("window", "peak"):
        if focus and basis != focus:
            continue
        rows = [item if basis == "window" else item.get("peak") for item, _ in active]
        if not all(r and r.get("drop") is not None for r in rows):
            continue
        peak = basis == "peak"
        labels = [f"{name} {_hour(r['hour']) if peak else _period(window)}"
                  for name, r in zip(names, rows)]
        label = (t("各自峰时降幅差", "Peak loss gap", "Chênh lệch mức giảm đỉnh") if peak
                 else t("整窗降幅差", "Window loss gap", "Chênh lệch mức giảm cả ca"))
        a, b = rows
        if min(a["drop"], b["drop"]) > 0:
            gap = abs(Decimal(str(a["drop"])) - Decimal(str(b["drop"])))
            add(0, names, label, " / ".join(f"{s} {_mph(r['drop'])} mph"
                                           for s, r in zip(labels, rows)), f"Δ {_mph(gap)} mph")
        (x, m), (y, n) = map(_recurrence, rows)
        if m and n and x is not None and y is not None:
            op = "=" if x*n == y*m else ">" if x*n > y*m else "<"
            label = (t("各自峰时降速复现率", "Peak slower-day rate", "Tỷ lệ ngày giảm tốc giờ đỉnh")
                     if peak else t("整窗降速复现率", "Window slower-day rate", "Tỷ lệ ngày giảm tốc cả ca"))
            add(0, names, label, f"{labels[0]} {x}/{m} {op} {labels[1]} {y}/{n}")


def evidence_lines(book, lang):
    """Expose only current projected evidence, with its population and units."""
    from engine.evidence_scope import record_day_groups, record_days, record_subjects

    context = book.get("window") or {}
    window = context.get("hours")
    if book.get("inspection") or book.get("basis") or not window:
        return {}
    active = record_subjects(book)
    if not active or len(active) > 4:
        return {}
    focus = book.get("focus_basis")

    def t(*args):
        return local(lang, *args)

    def loss(value):
        if value is None:
            return ""
        if not value:
            return t("持平", "unchanged", "không đổi")
        direction = (t("慢", "slower by", "chậm hơn") if value > 0 else
                     t("快", "faster by", "nhanh hơn"))
        return f"{direction} {_mph(abs(value))} mph"

    def stats(row):
        before, after = row.get("before"), row.get("after")
        levels = (f"{_mph(before)} → {_mph(after)} mph"
                  if None not in (before, after) else "")
        pairs = row.get("pairs")
        sample = t("配对 ", "Pairs ", "Cặp ") + str(pairs) if pairs else ""
        return levels, loss(row.get("drop")), sample, row.get("coverage")

    # Stable priority across subjects. Drop routine hours before losing the
    # observations needed to check a denominator, reversal or excluded hour.
    candidates = {}

    def add(priority, subjects, *parts):
        line = EvidenceLine(tuple(subjects), " · ".join(str(p) for p in parts if p))
        candidates.setdefault(line, priority)

    omitted = ", ".join(" ↔ ".join(pair) for pair in book.get("excluded_pairs", ()))
    omitted = omitted or ", ".join(context.get("exclude_dates") or ())
    filtered = t("剔除 ", "Excluding ", "Bỏ ") + omitted if omitted else ""
    window_label = t("整段", "Window", "Cả ca")
    peak_label = t("降幅最大小时", "Peak loss", "Giờ giảm mạnh nhất")
    day_labels = dict(missing=t("无有效配对", "No valid pairs", "Không có cặp hợp lệ"),
                      slower=t("变慢", "Slower", "Chậm hơn"),
                      faster=t("变快", "Faster", "Nhanh hơn"),
                      equal=t("持平", "Unchanged", "Không đổi"))
    for item, old_rank in active:
        name = item["road"]
        peak = item.get("peak")
        for basis, row in (("window", item), ("peak", peak)):
            if (focus and focus != basis) or not row or row.get("drop") is None:
                continue
            whole = basis == "window"
            scope = (name, window_label if whole else peak_label,
                     _period(window) if whole else _hour(row["hour"]))
            rank = ""
            if whole and old_rank:
                rank = t(f"原第{old_rank}名", f"Former #{old_rank}", f"Hạng cũ {old_rank}")
                if row.get("rank"):
                    pos = row["rank"]
                    rank += t(f" → 现第{pos}名", f" → now #{pos}", f" → nay hạng {pos}")
                elif row["drop"] <= 0:
                    rank += t(" → 未进入降速榜", " → outside decline ranking", " → ngoài bảng giảm tốc")
            elif whole and row.get("rank"):
                pos = row["rank"]
                rank = t(f"降速榜第{pos}名", f"Decline rank #{pos}", f"Hạng giảm tốc {pos}")
            down, total = _recurrence(row)
            rate = (f"{down}/{total} " + t("变慢日/可比日", "slower/comparable days", "ngày chậm hơn/ngày so sánh")
                    if total and down is not None else "")
            weeks = t("前周 → 本周", "Previous → recent week", "Tuần trước → tuần sau") if filtered else ""
            days = record_days(book, row)
            groups = record_day_groups(book, row, days)
            for day in days:
                dates = " → ".join(day["dates"])
                if day.get("drop") is None:
                    add(2, [name], *scope, dates, day_labels["missing"], day.get("pairs"), day.get("coverage"))
                elif None not in (day.get("before"), day.get("after")):
                    add(2, [name], *scope, dates, *stats(day))
            breakdown = [f"{day_labels[k]} {', '.join(v)}" for k, v in groups.items()]
            detailed = row.get("calendar_evidence") or any(d.get("pairs") for d in days)
            change = book.get("ranking_transition") or {}
            previous = change.get("previous_pair_coverage", {}).get(name)
            prior = ""
            if whole and previous and change.get("order_changed"):
                prior = t("原榜配对覆盖 ", "Prior ranking coverage ", "Độ phủ bảng trước ") + previous
            add(0, [name], *scope, rank, prior, filtered, weeks, *stats(row), rate,
                *([] if detailed else breakdown))
            if breakdown and detailed:
                add(0, [name], *scope, rate, *breakdown)

        if focus == "window":
            continue
        if not focus:
            for removed in item.get("reversals", ()):
                exclude = t("剔除 ", "Excluding ", "Bỏ ") + " ↔ ".join(removed["removed_date_pair"])
                for key in ("window_mean", "same_hour"):
                    row = removed.get(key)
                    if not row or not row.get("pairs") or row.get("change_mph") is None:
                        continue
                    whole = key == "window_mean"
                    label = window_label if whole else t("原峰时固定", "Fixed original peak", "Giữ giờ đỉnh gốc")
                    sign = {"faster": -1, "slower": 1, "equal": 0}.get(row["direction"])
                    if sign is None:
                        continue
                    pairs = str(row["pairs"])
                    if row.get("expected_pairs"):
                        pairs += f"/{row['expected_pairs']}"
                    add(1, [name], name, exclude, label, _period(window) if whole else _hour(row["hour"]),
                        loss(sign * row["change_mph"]), t("配对 ", "Pairs ", "Cặp ") + pairs,
                        row.get("coverage"),
                        t("覆盖不足，不参评", "Insufficient coverage, excluded", "Thiếu độ phủ, bị loại")
                        if row.get("reason") == "insufficient_coverage" else None)
        if focus and "hours" not in (context.get("sections") or ()):
            continue
        for h, drop, _, pairs, percent, passed in item.get("hourly", ()):
            if (peak and peak["hour"] == h) or not window[0] <= h < window[1]:
                continue
            gate = (t("覆盖达标", "Coverage met", "Đủ độ phủ") if passed else
                    t("覆盖不足，不参评", "Insufficient coverage, excluded", "Thiếu độ phủ, bị loại"))
            add(3 if passed else 1, [name], name, _hour(h), t("配对 ", "Pairs ", "Cặp ") + pairs,
                percent, gate, loss(drop))
    _record_comparisons(active, focus, window, add, t)
    lines = sorted(candidates, key=candidates.get)[:MAX_EVIDENCE_LINES]
    return {f"r{i}": line for i, line in enumerate(lines, 1)}


def read_records(raw, options):
    """Never accept free-form numeric substitutions or model-supplied rows."""
    if not options or not raw.startswith("{"):
        return []
    keys = json.loads(raw).get("records", [])
    if (not isinstance(keys, list) or len(keys) > MAX_SELECTED_RECORDS
            or not all(isinstance(k, str) and k in options for k in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError("invalid evidence selection")
    return [options[k] for k in keys]
