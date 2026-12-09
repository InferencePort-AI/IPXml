"""Validate relative page links and embedded examples; no third-party dependencies."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

root = Path(__file__).resolve().parent
class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.captions = []
        self.codes = []
        self.current = None
        self.buffer = []
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids.add(attrs["id"])
        for key in ("href", "src"):
            if key in attrs:
                self.links.append(attrs[key])
        if tag in ("figcaption", "code"):
            self.current = tag
            self.buffer = []
    def handle_data(self, data):
        if self.current:
            self.buffer.append(data)
    def handle_endtag(self, tag):
        if tag == self.current:
            if tag == "figcaption":
                self.captions.append("".join(self.buffer))
            else:
                self.codes.append("".join(self.buffer))
            self.current = None

for name in ("index.html", "examples.html", "runtime.html"):
    page = Page()
    page.feed((root/name).read_text(encoding="utf-8"))
    for href in page.links:
        parsed = urlsplit(href)
        if parsed.scheme or parsed.netloc:
            continue
        target = root / (parsed.path or name)
        assert target.is_file(), (name, href)
        if parsed.fragment:
            destination = page
            if target != root / name:
                destination = Page()
                destination.feed(target.read_text(encoding="utf-8"))
            assert parsed.fragment in destination.ids, (name, href)
    if name == "examples.html":
        for fixture in ("minilm.yaml", "minilm.repy", "parallel.yaml", "generate-cached.yaml", "dynamic.yaml"):
            actual = (root.parent/"examples"/"recipes"/fixture).read_text(encoding="utf-8").strip()
            assert actual in page.codes, fixture
# The site's only script is a local progressive enhancement.
for name in ("index.html", "examples.html", "runtime.html"):
    html = (root / name).read_text(encoding="utf-8")
    assert "site.js?v=1" in html and "styles.css?v=4" in html, name
    assert "script-src 'self'" in html, name
    assert html.count('aria-current="page"') == 1, name
print("Website links and embedded recipe examples passed")
