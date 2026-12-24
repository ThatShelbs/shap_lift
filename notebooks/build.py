"""Runs every notebook and exports it to html/ as a single file.

Run from the repository root: uv run python notebooks/build.py
"""

import base64
import re
import subprocess
import sys
from pathlib import Path

for notebook in sorted(Path("notebooks").glob("*.ipynb")):
    convert = [sys.executable, "-m", "jupyter", "nbconvert", str(notebook)]
    subprocess.run([*convert, "--to", "notebook", "--execute", "--inplace"], check=True)
    subprocess.run([*convert, "--to", "html", "--output-dir", "html"], check=True)


def embed(match):
    """Swap a link to an image file for the image itself, so each page works on its own."""
    image = base64.b64encode(Path("images", match[1]).read_bytes()).decode()
    return f'src="data:image/png;base64,{image}"'


for page in Path("html").glob("*.html"):
    text = page.read_text(encoding="utf-8")
    text = re.sub(r'src="\.\./images/([^"]+)"', embed, text)
    text = text.replace('.ipynb"', '.html"')  # links between notebooks become links between pages
    page.write_text(text, encoding="utf-8", newline="\n")
