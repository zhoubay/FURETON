"""Check that the bilingual user guides remain navigable and executable alike."""
from collections import Counter
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def documents():
    return sorted([*ROOT.glob("README*.md"),
                   *(ROOT / "data").glob("*.md"),
                   *(ROOT / "environment").glob("*.md"),
                   *(ROOT / "docs").rglob("*.md")])


def without_code(text):
    return re.sub(r"^```[^\n]*\n.*?^```\s*$", "", text, flags=re.M | re.S)


def anchors(text):
    result = set(re.findall(r'<a\s+(?:id|name)=["\']([^"\']+)', text))
    counts = Counter()
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*#*\s*$", without_code(text), re.M):
        heading = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", heading)
        slug = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        number = counts[slug]
        counts[slug] += 1
        result.add(f"{slug}-{number}" if number else slug)
    return result


def commands(text):
    blocks = re.findall(r"^```(?:bash|sh|shell)\s*\n(.*?)^```\s*$", text, re.M | re.S)
    return [[line.rstrip() for line in block.splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
            for block in blocks]


class DocumentationTests(unittest.TestCase):
    def test_every_guide_has_a_language_pair_and_switch(self):
        for path in documents():
            chinese = path.name.endswith(".zh-CN.md")
            other_name = path.name.replace(".zh-CN.md", ".md") if chinese else path.stem + ".zh-CN.md"
            counterpart = path.with_name(other_name)
            with self.subTest(document=str(path.relative_to(ROOT))):
                self.assertTrue(counterpart.is_file(), f"Missing language pair: {counterpart}")
                self.assertIn(f"]({other_name})", "\n".join(path.read_text().splitlines()[:6]))

    def test_relative_links_and_heading_anchors_exist(self):
        for path in documents():
            text = without_code(path.read_text())
            for link in re.findall(r"\[[^\]\n]+\]\(([^)]+)\)", text):
                link = link.strip().strip("<>")
                parsed = urlsplit(link)
                if parsed.scheme or parsed.netloc:
                    continue
                target = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
                with self.subTest(document=str(path.relative_to(ROOT)), link=link):
                    self.assertTrue(target.is_relative_to(ROOT), "Link leaves the checkout")
                    self.assertTrue(target.exists(), f"Broken link: {link}")
                    if parsed.fragment and target.suffix == ".md" and target.is_file():
                        self.assertIn(unquote(parsed.fragment), anchors(target.read_text()))
                    if target.suffix == ".md" and target.parent == path.parent:
                        counterpart = (path.name.replace(".zh-CN.md", ".md")
                                       if path.name.endswith(".zh-CN.md") else path.stem + ".zh-CN.md")
                        if target.name == counterpart:
                            continue
                    if target.suffix == ".md":
                        self.assertEqual(path.name.endswith(".zh-CN.md"), target.name.endswith(".zh-CN.md"),
                                         "Guide links should use the current language")

    def test_translations_use_the_same_shell_commands(self):
        for path in documents():
            if path.name.endswith(".zh-CN.md"):
                continue
            counterpart = path.with_name(path.stem + ".zh-CN.md")
            with self.subTest(document=str(path.relative_to(ROOT))):
                self.assertTrue(counterpart.is_file())
                self.assertEqual(commands(path.read_text()), commands(counterpart.read_text()),
                                 "Update runnable commands in both language versions")


if __name__ == "__main__":
    unittest.main()
