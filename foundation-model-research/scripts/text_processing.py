"""Unicode and markup normalization shared by both context pipelines."""

from __future__ import annotations

from html.parser import HTMLParser
import unicodedata


class _TextExtractor(HTMLParser):
    _BLOCK_TAGS = {
        "article", "blockquote", "br", "div", "h1", "h2", "h3", "h4",
        "h5", "h6", "li", "ol", "p", "section", "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._suppressed_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._suppressed_tags.append(tag)
        elif tag in self._BLOCK_TAGS and not self._suppressed_tags:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._suppressed_tags:
            reverse_index = self._suppressed_tags[::-1].index(tag)
            del self._suppressed_tags[len(self._suppressed_tags) - reverse_index - 1 :]
        elif tag in self._BLOCK_TAGS and not self._suppressed_tags:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._suppressed_tags:
            self.parts.append(data)


def clean_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    extractor = _TextExtractor()
    extractor.feed(normalized)
    extractor.close()
    visible = "".join(
        character
        for character in "".join(extractor.parts)
        if character in "\n\r\t"
        or unicodedata.category(character) not in {"Cc", "Cs"}
    )
    lines = [" ".join(line.split()) for line in visible.splitlines()]
    return "\n".join(line for line in lines if line).strip()
