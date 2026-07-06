# Medizinischer Recherche-Agent

Ein lokales CLI-Tool, das medizinische Fachfragen beantwortet und dabei **zwei
Quellen kombiniert**:

1. **Lokale PDFs** auf deinem Desktop (Skripte, Leitlinien, Fachartikel) — nur lesend.
2. **Web-Recherche** — PubMed (NCBI) + allgemeine Websuche.

Jede Antwort ist **mit Quelle belegt**: bei PDFs mit Dateiname + Seitenzahl, bei
Web mit Titel + URL. Keine unbelegten Behauptungen — findet der Agent nichts,
sagt er das ehrlich.

> ⚠️ **Recherchehilfe — ersetzt keine ärztliche Entscheidung.** Der Agent ist ein
> Recherche- und Lernwerkzeug, keine Grundlage für Diagnose oder Therapie realer
> Patienten.

---

## 1. Installation

Voraussetzung: **Python 3.11 oder neuer**.

```bash
cd medizin-agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Der erste Start lädt einmalig das Embedding-Modell (~500 MB) herunter.

---

## 2. Konfiguration

### a) Anthropic-API-Key (Pflicht)

Als Umgebungsvariable setzen — **nicht** in eine Datei schreiben:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."   # Windows: setx ANTHROPIC_API_KEY "sk-ant-..."
```

### b) PDF-Ordner und E-Mail (in `config.py` eintragen)

Öffne `config.py` und passe an:

```python
PDF_ORDNER = Path("/Users/franz/Desktop/Medizin_PDFs")   # dein PDF-Ordner
EMAIL      = "deine-email@example.com"                    # Pflicht für PubMed/NCBI
NCBI_API_KEY = ""                                         # optional, höheres Limit
```

Alternativ per Umgebungsvariable, ohne `config.py` zu ändern:

```bash
export PDF_ORDNER="/Users/franz/Desktop/Medizin_PDFs"
export PUBMED_EMAIL="deine-email@example.com"
export NCBI_API_KEY="..."    # optional
```

> **NCBI-API-Key** (optional, kostenlos unter
> <https://www.ncbi.nlm.nih.gov/account/>) hebt das PubMed-Limit von 3 auf
> 10 Anfragen/Sekunde. Ohne Key funktioniert alles, nur etwas langsamer.

---

## 3. Indexieren

Bevor der Agent die PDFs durchsuchen kann, müssen sie einmal indexiert werden:

```bash
python agent.py --index
```

Das liest alle PDFs (auch in Unterordnern), extrahiert Text pro Seite, zerlegt
ihn in überlappende Chunks und berechnet Embeddings. Der Index landet im
Projektordner unter `.index/` — **nie** im PDF-Ordner.

Bei erneutem `--index` werden **nur neue oder geänderte PDFs** nachindexiert
(erkannt am Datei-Hash); gelöschte PDFs fliegen aus dem Index. Neue PDFs
hinzugefügt? Einfach nochmal `--index` laufen lassen.

---

## 4. Nutzung

```bash
python agent.py                              # interaktiver Frage-Modus
python agent.py "Was ist die Frank-Starling-Beziehung?"   # einmalige Frage
python agent.py --local-only "..."           # nur lokale PDFs
python agent.py --web-only "..."             # nur PubMed/Websuche
python agent.py --index                      # PDFs (neu) indexieren
```

Beim Start läuft eine kurze **Selbstprüfung**:
`X PDFs gefunden, Y Seiten indexiert, PubMed erreichbar: ja/nein.`

### Beispiel-Fragen

- „Erkläre den Ablauf der Blutgerinnung." → nutzt zuerst die lokalen PDFs.
- „Gibt es neue Evidenz zu SGLT2-Hemmern bei Herzinsuffizienz?" → PubMed + Web.
- „Was sagt die aktuelle Leitlinie zur Therapie der arteriellen Hypertonie?"
  → Websuche (AWMF/ESC) plus PDFs, mit Aktualitäts-Hinweis bei Widerspruch.

---

## 5. Wie der Agent PDF vs. Web wählt

Der Agent läuft in einem **Tool-Use-Loop**: Claude bekommt die Frage plus die
Beschreibungen der vier Tools und entscheidet **selbst**, welches passt.
Grundlagen-, Anatomie- oder Skript-Fragen leiten ihn per Tool-Beschreibung und
System-Prompt **zuerst zu `search_pdfs`** (den lokalen Unterlagen); Formulierungen
wie „aktuelle Studienlage" oder „neueste Leitlinie" leiten ihn zu **`search_pubmed`
und `web_search`**. Nach jedem Tool-Ergebnis entscheidet er neu, ob er genug
Belege hat oder ein weiteres Tool braucht — und bei einem Widerspruch zwischen
einem älteren PDF und einer aktuellen Studie nennt er **beide** Quellen mit
Datum, statt stillschweigend eine zu bevorzugen.

---

## Projektstruktur

```
medizin-agent/
├── agent.py          # Agent-Loop + CLI
├── indexer.py        # PDF → Chunks → Embeddings → Index
├── tools.py          # search_pdfs, read_pdf_page, search_pubmed, web_search
├── config.py         # Pfade, EMAIL, API-Key, Modellname
├── requirements.txt
├── .index/           # Vektor-Index (lokal, per .gitignore ausgeschlossen)
└── README.md
```

---

## Sicherheit & Grenzen

- **Dateizugriff strikt read-only** und auf `PDF_ORDNER` beschränkt. Der Agent
  liest nie außerhalb dieses Ordners und schreibt/verschiebt/löscht keine PDFs.
  `read_pdf_page` prüft jeden Pfad gegen Traversal (`../`).
- **Netzwerkzugriff nur** auf die NCBI-E-utilities und die Websuche.
- **Keine Diagnose/Therapie** für reale Patienten — jede Antwort trägt den
  Warnhinweis.
- **Keine unbelegten Aussagen** — fehlt ein Beleg, sagt der Agent „Nicht in den
  Quellen gefunden."
