"""
Die vier Werkzeuge, die der Agent aufrufen kann:

  1. search_pdfs(query)          -> semantische Suche über die lokalen PDFs
  2. read_pdf_page(datei, seite) -> vollständiger Text einer bestimmten Seite
  3. search_pubmed(query)        -> NCBI E-utilities (esearch + efetch)
  4. web_search(query)           -> allgemeine Websuche (DuckDuckGo, nur requests)

Sicherheit:
  - Dateizugriff ist STRIKT read-only und auf PDF_ORDNER beschränkt
    (Pfad-Auflösung + Prüfung gegen Traversal wie "../").
  - Netzwerkzugriff nur auf eutils.ncbi.nlm.nih.gov und die Websuche.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

import requests

import config

# ---------------------------------------------------------------------------
# Gemeinsamer Zustand (lazy geladen, damit der Start schnell bleibt)
# ---------------------------------------------------------------------------

_embedding_modell = None   # SentenceTransformer, wird erst bei Bedarf geladen
_faiss_index = None        # FAISS-Index über alle Chunk-Embeddings
_chunks: list[dict] = []   # Chunk-Texte + {datei, seite}-Metadaten

_letzter_pubmed_request = 0.0  # für das NCBI-Rate-Limit


def _index_bereitstellen() -> bool:
    """Lädt Chunks + Embeddings aus .index/ und baut den FAISS-Index auf."""
    global _faiss_index, _chunks
    if _faiss_index is not None:
        return True

    import faiss
    import numpy as np

    chunks_datei = config.INDEX_ORDNER / "chunks.json"
    emb_datei = config.INDEX_ORDNER / "embeddings.npy"
    if not chunks_datei.exists() or not emb_datei.exists():
        return False

    _chunks = json.loads(chunks_datei.read_text(encoding="utf-8"))
    embeddings = np.load(emb_datei).astype("float32")
    if len(_chunks) == 0 or embeddings.shape[0] == 0:
        return False

    # IndexFlatIP = exakte Suche über das innere Produkt. Da die Embeddings
    # normalisiert gespeichert sind, entspricht das der Kosinus-Ähnlichkeit.
    _faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    _faiss_index.add(embeddings)
    return True


def _embedding(text: str):
    """Berechnet das (normalisierte) Embedding einer Suchanfrage."""
    global _embedding_modell
    if _embedding_modell is None:
        from sentence_transformers import SentenceTransformer
        _embedding_modell = SentenceTransformer(config.EMBEDDING_MODELL)
    import numpy as np
    v = _embedding_modell.encode([text], normalize_embeddings=True)
    return np.asarray(v, dtype="float32")


# ---------------------------------------------------------------------------
# Tool 1: search_pdfs — semantische Suche über die lokalen PDFs
# ---------------------------------------------------------------------------

def search_pdfs(query: str) -> str:
    if not _index_bereitstellen():
        return (
            "FEHLER: Kein Index vorhanden. Bitte zuerst `python agent.py --index` "
            "ausführen (oder es liegen keine PDFs im Ordner)."
        )

    scores, indizes = _faiss_index.search(_embedding(query), config.PDF_TOP_K)
    treffer = []
    for score, idx in zip(scores[0], indizes[0]):
        if idx < 0:
            continue
        c = _chunks[idx]
        # Text kürzen, damit die Tool-Antwort kompakt bleibt — für Details
        # kann der Agent read_pdf_page nachschlagen.
        text = c["text"][:1200]
        treffer.append(
            f"[Quelle: {c['datei']}, S. {c['seite']} | Relevanz {score:.2f}]\n{text}"
        )
    if not treffer:
        return "Keine relevanten Textstellen in den lokalen PDFs gefunden."
    return "\n\n---\n\n".join(treffer)


# ---------------------------------------------------------------------------
# Tool 2: read_pdf_page — vollständiger Text einer Seite (read-only!)
# ---------------------------------------------------------------------------

def read_pdf_page(datei: str, seite: int) -> str:
    from pypdf import PdfReader

    # Sicherheitscheck: Der aufgelöste Pfad MUSS innerhalb von PDF_ORDNER
    # liegen. Das blockiert "../"-Tricks und absolute Pfade nach außen.
    pfad = (config.PDF_ORDNER / datei).resolve()
    try:
        pfad.relative_to(config.PDF_ORDNER)
    except ValueError:
        return "FEHLER: Zugriff außerhalb des PDF-Ordners ist nicht erlaubt."
    if not pfad.is_file() or pfad.suffix.lower() != ".pdf":
        return f"FEHLER: '{datei}' wurde im PDF-Ordner nicht gefunden."

    reader = PdfReader(str(pfad))
    if not (1 <= seite <= len(reader.pages)):
        return f"FEHLER: '{datei}' hat {len(reader.pages)} Seiten — Seite {seite} gibt es nicht."

    text = reader.pages[seite - 1].extract_text() or "(kein extrahierbarer Text)"
    return f"[{datei}, S. {seite}]\n{text}"


# ---------------------------------------------------------------------------
# Tool 3: search_pubmed — NCBI E-utilities (esearch + efetch)
# ---------------------------------------------------------------------------

_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _ncbi_params(extra: dict) -> dict:
    """Hängt email (Pflicht) und api_key (optional) an jeden NCBI-Request."""
    params = {"email": config.EMAIL, "tool": "medizin-agent", **extra}
    if config.NCBI_API_KEY:
        params["api_key"] = config.NCBI_API_KEY
    return params


def _ncbi_rate_limit() -> None:
    """Max. 3 Requests/Sek. ohne API-Key (10/Sek. mit Key) — NCBI-Vorgabe."""
    global _letzter_pubmed_request
    mindestabstand = 0.11 if config.NCBI_API_KEY else 0.34
    wartezeit = _letzter_pubmed_request + mindestabstand - time.time()
    if wartezeit > 0:
        time.sleep(wartezeit)
    _letzter_pubmed_request = time.time()


def pubmed_erreichbar() -> bool:
    """Mini-Ping für die Selbstprüfung beim Start."""
    try:
        _ncbi_rate_limit()
        r = requests.get(
            f"{_EUTILS}/esearch.fcgi",
            params=_ncbi_params({"db": "pubmed", "term": "test", "retmax": "0"}),
            timeout=8,
        )
        return r.ok
    except requests.RequestException:
        return False


def search_pubmed(query: str) -> str:
    try:
        # Schritt 1: esearch -> PMIDs zur Suchanfrage.
        _ncbi_rate_limit()
        r = requests.get(
            f"{_EUTILS}/esearch.fcgi",
            params=_ncbi_params({
                "db": "pubmed",
                "term": query,
                "retmax": str(config.PUBMED_MAX_ARTIKEL),
                "sort": "relevance",
                "retmode": "json",
            }),
            timeout=15,
        )
        r.raise_for_status()
        pmids = r.json().get("esearchresult", {}).get("idlist", [])
        if not pmids:
            return "PubMed: keine Treffer für diese Suchanfrage."

        # Schritt 2: efetch -> Titel, Autoren, Jahr, Abstract als XML.
        _ncbi_rate_limit()
        r = requests.get(
            f"{_EUTILS}/efetch.fcgi",
            params=_ncbi_params({
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "xml",
            }),
            timeout=20,
        )
        r.raise_for_status()
    except requests.RequestException as e:
        return f"FEHLER bei der PubMed-Anfrage: {e}"

    ergebnisse = []
    wurzel = ET.fromstring(r.content)
    for artikel in wurzel.iter("PubmedArticle"):
        pmid = artikel.findtext(".//PMID", default="?")
        titel = "".join(artikel.find(".//ArticleTitle").itertext()) \
            if artikel.find(".//ArticleTitle") is not None else "(ohne Titel)"
        jahr = (
            artikel.findtext(".//PubDate/Year")
            or artikel.findtext(".//PubDate/MedlineDate", default="?")
        )
        # Autoren: max. 3 nennen, dann "et al."
        autoren = []
        for a in artikel.findall(".//AuthorList/Author")[:3]:
            nachname = a.findtext("LastName")
            if nachname:
                autoren.append(nachname)
        autoren_str = ", ".join(autoren) + (
            " et al." if len(artikel.findall(".//AuthorList/Author")) > 3 else ""
        ) if autoren else "unbekannte Autoren"

        # Abstract kann aus mehreren beschrifteten Abschnitten bestehen.
        abstract_teile = [
            "".join(t.itertext()) for t in artikel.findall(".//Abstract/AbstractText")
        ]
        abstract = " ".join(abstract_teile)[:1500] or "(kein Abstract verfügbar)"

        ergebnisse.append(
            f"{autoren_str} ({jahr}): {titel}\n"
            f"PMID: {pmid} — https://pubmed.ncbi.nlm.nih.gov/{pmid}/\n"
            f"Abstract: {abstract}"
        )

    if not ergebnisse:
        return "PubMed: Treffer gefunden, aber Details konnten nicht geladen werden."
    return "\n\n---\n\n".join(ergebnisse)


# ---------------------------------------------------------------------------
# Tool 4: web_search — allgemeine Websuche (DuckDuckGo-HTML, nur requests)
# ---------------------------------------------------------------------------

class _DuckDuckGoParser(HTMLParser):
    """Zieht Titel, URL und Snippet aus der DuckDuckGo-HTML-Ergebnisseite."""

    def __init__(self):
        super().__init__()
        self.ergebnisse: list[dict] = []
        self._in_titel = False
        self._in_snippet = False
        self._aktuell: dict | None = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        klassen = attrs.get("class", "")
        if tag == "a" and "result__a" in klassen:
            url = attrs.get("href", "")
            # DuckDuckGo verpackt Ziel-URLs in einen Redirect (?uddg=...).
            if "uddg=" in url:
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
                url = qs.get("uddg", [url])[0]
            self._aktuell = {"titel": "", "url": url, "snippet": ""}
            self._in_titel = True
        elif tag == "a" and "result__snippet" in klassen and self._aktuell is not None:
            self._in_snippet = True

    def handle_endtag(self, tag):
        if tag == "a":
            if self._in_titel and self._aktuell is not None:
                self._in_titel = False
            elif self._in_snippet and self._aktuell is not None:
                self._in_snippet = False
                self.ergebnisse.append(self._aktuell)
                self._aktuell = None

    def handle_data(self, data):
        if self._aktuell is None:
            return
        if self._in_titel:
            self._aktuell["titel"] += data
        elif self._in_snippet:
            self._aktuell["snippet"] += data


def web_search(query: str) -> str:
    try:
        r = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (medizin-agent; Recherche-Tool)"},
            timeout=15,
        )
        r.raise_for_status()
    except requests.RequestException as e:
        return f"FEHLER bei der Websuche: {e}"

    parser = _DuckDuckGoParser()
    parser.feed(r.text)
    treffer = parser.ergebnisse[: config.WEB_MAX_TREFFER]
    if not treffer:
        return "Websuche: keine Treffer (oder die Suchseite hat ihr Format geändert)."

    return "\n\n---\n\n".join(
        f"{t['titel'].strip()}\n{t['url']}\n{t['snippet'].strip()}" for t in treffer
    )


# ---------------------------------------------------------------------------
# Dispatch: Toolname -> Python-Funktion (wird vom Agent-Loop benutzt)
# ---------------------------------------------------------------------------

TOOL_FUNKTIONEN = {
    "search_pdfs": lambda eingabe: search_pdfs(eingabe["query"]),
    "read_pdf_page": lambda eingabe: read_pdf_page(eingabe["datei"], int(eingabe["seite"])),
    "search_pubmed": lambda eingabe: search_pubmed(eingabe["query"]),
    "web_search": lambda eingabe: web_search(eingabe["query"]),
}
