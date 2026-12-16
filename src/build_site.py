"""Build docs/index.html (the GitHub Pages site) from results/results.json.

Run from the project folder:  python -P src/build_site.py
"""
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
data = json.loads((root / "results" / "results.json").read_text())
page = (root / "src" / "site_template.html").read_text(encoding="utf-8")
out = root / "docs"
out.mkdir(exist_ok=True)
(out / "index.html").write_text(page.replace("__DATA__", json.dumps(data, separators=(",", ":"))),
                                encoding="utf-8")
# the page links to the paper PDF
(out / "Group1_Naive_Bayes_Intrusion_Detection.pdf").write_bytes((root / "paper" / "Group1_Naive_Bayes_Intrusion_Detection.pdf").read_bytes())
print("wrote", out / "index.html")
