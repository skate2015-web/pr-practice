"""
Zentrale Konfiguration des medizinischen Recherche-Agenten.

>>> HIER EINTRAGEN, bevor du startest: <<<
  - PDF_ORDNER : Pfad zu deinem Desktop-Ordner mit den PDFs
  - EMAIL      : deine E-Mail (Pflicht für die NCBI/PubMed-API)
  - NCBI_API_KEY : optional, erhöht das PubMed-Rate-Limit
  - ANTHROPIC_API_KEY : als Umgebungsvariable setzen (nicht hier speichern!)
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Pflichtangaben
# ---------------------------------------------------------------------------

# Ordner mit deinen PDFs (Skripte, Leitlinien, Fachartikel).
# Beispiele:  "/Users/franz/Desktop/Medizin_PDFs"   (macOS)
#             r"C:\Users\Franz\Desktop\Medizin_PDFs" (Windows)
# Kann auch über die Umgebungsvariable PDF_ORDNER gesetzt werden.
PDF_ORDNER = Path(
    os.environ.get("PDF_ORDNER", str(Path.home() / "Desktop" / "Medizin_PDFs"))
).expanduser().resolve()

# Deine E-Mail für die PubMed/NCBI-API (Pflicht laut NCBI-Nutzungsbedingungen).
EMAIL = os.environ.get("PUBMED_EMAIL", "deine-email@example.com")

# ---------------------------------------------------------------------------
# Optionale Angaben
# ---------------------------------------------------------------------------

# NCBI-API-Key (kostenlos unter https://www.ncbi.nlm.nih.gov/account/) —
# erhöht das Limit von 3 auf 10 Requests/Sekunde. Leer lassen, wenn keiner da.
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")

# Antwortsprache des Agenten.
SPRACHE = "Deutsch"

# ---------------------------------------------------------------------------
# Modelle & Technik (normalerweise nicht ändern)
# ---------------------------------------------------------------------------

# Claude-Modell für den Agent-Loop.
CLAUDE_MODELL = "claude-sonnet-4-6"

# Mehrsprachiges Embedding-Modell — wichtig, weil die PDFs deutsch sind.
EMBEDDING_MODELL = "paraphrase-multilingual-MiniLM-L12-v2"

# Wo der Vektor-Index gespeichert wird: im Projektordner, NIE im PDF-Ordner.
INDEX_ORDNER = Path(__file__).parent / ".index"

# Chunk-Größe in Zeichen (~500–800 Tokens entsprechen grob 2000–3000 Zeichen)
# und Überlappung zwischen benachbarten Chunks, damit an Chunk-Grenzen
# kein Zusammenhang verloren geht.
CHUNK_ZEICHEN = 2500
CHUNK_UEBERLAPPUNG = 300

# Wie viele Treffer search_pdfs standardmäßig zurückgibt.
PDF_TOP_K = 6

# Wie viele PubMed-Artikel pro Suche geholt werden.
PUBMED_MAX_ARTIKEL = 5

# Wie viele Web-Treffer pro Suche zurückgegeben werden.
WEB_MAX_TREFFER = 5
