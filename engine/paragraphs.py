"""Break unrestricted prose at sentence boundaries without regenerating text."""

import re

# Consume inline spans as units so a boundary never tears a link or bold label.
BREAKS = re.compile(
    r"\*\*[^\n]*?\*\*|\x60[^\x60]*\x60|\[[^\]]*\]\([^)]*\)|"
    r"(?P<end>[。！？；]|(?<!\b[A-Z])[.!?;](?=\s+[A-ZÀ-Ỹ]))"
)
BLOCK = re.compile(r"\s*(?:[|>#-]|[•*]\s|[0-9]+[.)、]|\x60)")


def paragraphs(text, lang):
    width = 78 if lang == "zh" else 180
    lines = []
    code = False
    for line in text.split("\n"):
        if line.lstrip().startswith(("\x60\x60\x60", "~~~")):
            code = not code
        if code or len(line) < width or BLOCK.match(line):
            lines.append(line)
            continue
        chunks = []
        begin = 0
        for match in BREAKS.finditer(line):
            i = match.end()
            if (
                match.lastgroup
                and i - begin >= width // 2
                and len(line) - i >= width // 4
            ):
                chunks.append(line[begin:i])
                begin = i
        lines.append("\n\n".join(chunks + [line[begin:]]))
    return "\n".join(lines)
