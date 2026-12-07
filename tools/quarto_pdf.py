"""Export a rendered Quarto Reveal.js deck to PDF, one page per fragment step.

Quarto renders the HTML; Reveal.js prints it with ?print-pdf. With
`pdf-separate-fragments: true` in the deck's YAML, every fragment (each step of a
build sequence) becomes its own page, as in the v1 PDFs. Videos print their poster.

Usage, from the deck's folder or anywhere:
    quarto render S01_part2_pilot.qmd
    python tools/quarto_pdf.py sessions/01_learning/slides/S01_part2_pilot.html

Needs: pip install playwright, and a Chrome/Chromium (uses /usr/bin/google-chrome if present,
otherwise `playwright install chromium`).

With a system Chrome, the script starts it headless itself and attaches Playwright over CDP:
Chrome 151 launched by Playwright crashed the deck's page (2026-12-06), started on its own it
does not. Outside a sandbox Chrome may need --no-sandbox, which the script passes.
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright


def exportar(html, pdf=None, ancho=1280, alto=720):
    html = Path(html).resolve()
    pdf = Path(pdf) if pdf else html.with_suffix(".pdf")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    proceso = perfil = None
    with sync_playwright() as p:
        if chrome:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                puerto = s.getsockname()[1]
            perfil = tempfile.TemporaryDirectory()
            proceso = subprocess.Popen([chrome, "--headless", "--no-sandbox", "--disable-gpu",
                                        f"--remote-debugging-port={puerto}", f"--user-data-dir={perfil.name}",
                                        "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(100):                 # wait for the DevTools endpoint
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{puerto}/json/version", timeout=1)
                    break
                except OSError:
                    time.sleep(0.2)
            nav = p.chromium.connect_over_cdp(f"http://127.0.0.1:{puerto}")
            pagina = nav.contexts[0].new_page()
            pagina.set_viewport_size({"width": ancho, "height": alto})
        else:
            nav = p.chromium.launch()
            pagina = nav.new_page(viewport={"width": ancho, "height": alto})
        # Offline machines: serve MathJax and its fonts from a local `npm i mathjax@4`
        # instead of the CDN:  NODE_MODULES=/path/to/node_modules python tools/quarto_pdf.py ...
        local = os.environ.get("NODE_MODULES")
        if local:
            def servir(ruta):
                partes = ruta.request.url.split("/npm/", 1)[1].split("?")[0].split("/")
                n = 2 if partes[0].startswith("@") else 1          # scoped package?
                paquete = "/".join(partes[:n]).rsplit("@", 1)[0] if n == 1 else \
                    partes[0] + "/" + partes[1].rsplit("@", 1)[0]
                archivo = Path(local, paquete, *partes[n:])
                ruta.fulfill(path=str(archivo)) if archivo.is_file() else ruta.abort()
            pagina.route("**/cdn.jsdelivr.net/npm/**", servir)
        try:
            pagina.goto(html.as_uri() + "?print-pdf", wait_until="networkidle", timeout=90_000)
            pagina.wait_for_function("window.Reveal && Reveal.isReady()", timeout=60_000)
            pagina.wait_for_timeout(3000)        # MathJax and fonts
            pagina.pdf(path=str(pdf), width=f"{ancho}px", height=f"{alto}px",
                       print_background=True, prefer_css_page_size=True)
        finally:
            nav.close()
            if proceso:
                proceso.terminate()
                proceso.wait(timeout=10)
                perfil.cleanup()
    print("ok", pdf)


if __name__ == "__main__":
    exportar(*sys.argv[1:2], *(sys.argv[2:3] or [None]))
