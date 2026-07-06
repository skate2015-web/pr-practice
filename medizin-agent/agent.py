"""
Medizinischer Recherche-Agent — Agent-Loop + CLI.

Der Kern ist der klassische Tool-Use-Loop:

    ┌────────────────────────────────────────────────────────┐
    │  1. Frage + Tool-Definitionen an Claude schicken       │
    │  2. Claude antwortet:                                  │
    │       a) mit Text            -> fertig, ausgeben       │
    │       b) mit Tool-Aufrufen   -> Tools LOKAL ausführen  │
    │  3. Tool-Ergebnisse zurück an Claude schicken          │
    │  4. Zurück zu Schritt 2 — bis Claude keine Tools       │
    │     mehr braucht (stop_reason == "end_turn").          │
    └────────────────────────────────────────────────────────┘

Claude entscheidet dabei SELBST, welches Tool passt — gesteuert durch die
Tool-Beschreibungen und den System-Prompt weiter unten.

Bedienung:
    python agent.py --index          # PDFs (neu) indexieren
    python agent.py                  # interaktiver Frage-Modus
    python agent.py "Frage hier"     # einmalige Frage
    python agent.py --local-only     # nur PDFs, keine Web-Suche
    python agent.py --web-only       # nur Web/PubMed, ohne PDFs
"""

from __future__ import annotations

import argparse
import sys

import config

# ---------------------------------------------------------------------------
# Tool-Definitionen: Das ist, was Claude über die Tools "weiß".
# Die description entscheidet maßgeblich, WANN Claude welches Tool wählt!
# ---------------------------------------------------------------------------

TOOL_DEFINITIONEN = [
    {
        "name": "search_pdfs",
        "description": (
            "Semantische Suche über die lokalen medizinischen PDFs (Skripte, "
            "Leitlinien, Fachartikel). Nutze dieses Tool ZUERST bei Fragen zu "
            "Grundlagen, Anatomie, Physiologie oder Skript-Wissen. Gibt die "
            "relevantesten Textstellen mit Dateiname und Seitenzahl zurück."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Suchanfrage in natürlicher Sprache (Deutsch möglich).",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_pdf_page",
        "description": (
            "Liefert den vollständigen Text einer bestimmten Seite eines lokalen "
            "PDFs. Nutze dieses Tool, wenn du nach einem search_pdfs-Treffer den "
            "genauen Kontext einer Seite nachlesen willst."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "datei": {
                    "type": "string",
                    "description": "Dateiname wie von search_pdfs zurückgegeben, z.B. 'Kardiologie_Skript.pdf'.",
                },
                "seite": {
                    "type": "integer",
                    "description": "Seitenzahl (1-basiert).",
                },
            },
            "required": ["datei", "seite"],
        },
    },
    {
        "name": "search_pubmed",
        "description": (
            "Sucht wissenschaftliche Artikel in PubMed (NCBI E-utilities). Nutze "
            "dieses Tool bei Fragen zur aktuellen Studienlage, neuer Evidenz oder "
            "wenn die lokalen PDFs nicht ausreichen. Suchbegriffe am besten auf "
            "Englisch formulieren (z.B. 'heart failure SGLT2 inhibitors'). Gibt "
            "Titel, Autoren, Jahr, PMID, Abstract und URL zurück."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "PubMed-Suchanfrage, bevorzugt englisch.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_search",
        "description": (
            "Allgemeine Websuche, z.B. für aktuelle Leitlinien (AWMF, ESC, "
            "Fachgesellschaften) oder Informationen, die weder in den PDFs noch "
            "in PubMed stehen. Gibt Titel, URL und Snippet zurück."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Websuche-Anfrage.",
                }
            },
            "required": ["query"],
        },
    },
]

# Welche Tools stehen in welchem Modus zur Verfügung?
LOKALE_TOOLS = {"search_pdfs", "read_pdf_page"}
WEB_TOOLS = {"search_pubmed", "web_search"}


# ---------------------------------------------------------------------------
# System-Prompt: Rollenbeschreibung + Regeln für Quellenwahl und Ausgabeformat
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = f"""Du bist ein medizinischer Recherche-Agent. Du beantwortest \
Fachfragen ausschließlich auf Basis von Belegen aus deinen Tools — niemals aus \
dem Gedächtnis ohne Quelle. Antworte auf {config.SPRACHE}.

QUELLENWAHL:
- Grundlagen, Anatomie, Physiologie, Skript-Wissen: zuerst search_pdfs \
(lokale Skripte und Leitlinien), bei Bedarf read_pdf_page für Details.
- "Aktuelle Studienlage", "neueste Leitlinie", "gibt es neue Evidenz": \
search_pubmed und/oder web_search.
- Bei Widerspruch zwischen PDF und aktueller Studie: BEIDE Quellen nennen, \
Datum/Aktualität hervorheben, keine stillschweigend bevorzugen. Füge dann \
einen kurzen Abschnitt "Abweichung / Aktualität" ein.

EHRLICHKEIT:
- Jede fachliche Aussage muss durch eine Quelle aus den Tool-Ergebnissen \
gedeckt sein.
- Wenn die Tools nichts Belastbares liefern, schreibe ehrlich: "Nicht in den \
Quellen gefunden." Rate niemals.

AUSGABEFORMAT (immer genau so):
[Kompakte, fachlich präzise Antwort in eigenen Worten]

── Quellen ──
📄 Lokal:  <Datei.pdf>, S. <Seitenzahl>            (eine Zeile pro PDF-Quelle)
🌐 PubMed: <Autoren> (<Jahr>), "<Titel>", PMID <Nr.>
           https://pubmed.ncbi.nlm.nih.gov/<Nr.>/
🌐 Web:    "<Seitentitel>", <URL>

⚠️ Recherchehilfe — ersetzt keine ärztliche Entscheidung.

Der Warnhinweis steht in JEDER Antwort. Du gibst keine Diagnose- oder \
Therapieanweisungen für reale Patienten — du bist ein Recherche- und \
Lernwerkzeug."""


# ---------------------------------------------------------------------------
# Der Agent-Loop
# ---------------------------------------------------------------------------

def frage_beantworten(frage: str, tools_filter: set[str] | None, console) -> str:
    """
    Führt den Tool-Use-Loop für EINE Frage aus und gibt die finale Antwort zurück.

    tools_filter: None = alle Tools; sonst nur die genannten (für --local-only /
    --web-only).
    """
    import anthropic
    from tools import TOOL_FUNKTIONEN

    client = anthropic.Anthropic()  # liest ANTHROPIC_API_KEY aus der Umgebung

    # Toolliste je nach Modus einschränken.
    tools = [
        t for t in TOOL_DEFINITIONEN
        if tools_filter is None or t["name"] in tools_filter
    ]

    # Die Konversation: beginnt mit der Nutzerfrage und wächst mit jedem
    # Tool-Aufruf (Assistent-Antwort + Tool-Ergebnisse) weiter an.
    messages = [{"role": "user", "content": frage}]

    max_runden = 15  # Sicherheitsnetz gegen Endlosschleifen
    for _ in range(max_runden):
        response = client.messages.create(
            model=config.CLAUDE_MODELL,
            max_tokens=8000,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )

        # Fall a) Claude ist fertig: Text extrahieren und zurückgeben.
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        # Fall b) Claude will Tools benutzen.
        # Wichtig: Die KOMPLETTE Assistent-Antwort (inkl. tool_use-Blöcke)
        # muss in die Historie, sonst lehnt die API die Folgeanfrage ab.
        messages.append({"role": "assistant", "content": response.content})

        tool_ergebnisse = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            console.print(f"[dim]🔧 {block.name}({block.input})[/dim]")
            try:
                ergebnis = TOOL_FUNKTIONEN[block.name](block.input)
            except Exception as e:  # Fehler an Claude melden statt abstürzen
                ergebnis = f"FEHLER bei der Tool-Ausführung: {e}"
            tool_ergebnisse.append({
                "type": "tool_result",
                "tool_use_id": block.id,   # muss zur tool_use-ID passen!
                "content": ergebnis,
            })

        # Alle Tool-Ergebnisse gehen in EINER user-Nachricht zurück.
        messages.append({"role": "user", "content": tool_ergebnisse})

    return "⚠️ Abbruch: Maximale Zahl an Tool-Runden erreicht."


# ---------------------------------------------------------------------------
# Selbstprüfung beim Start
# ---------------------------------------------------------------------------

def selbstpruefung(console, mit_web: bool) -> None:
    import indexer
    import tools as t

    pdfs = indexer.pdfs_im_ordner()
    stat = indexer.index_statistik()
    console.print(
        f"[bold]Selbstprüfung:[/bold] {len(pdfs)} PDFs gefunden "
        f"({config.PDF_ORDNER}), {stat['seiten']} Seiten indexiert "
        f"({stat['chunks']} Chunks).",
    )
    if mit_web:
        erreichbar = t.pubmed_erreichbar()
        console.print(f"PubMed erreichbar: {'ja ✅' if erreichbar else 'nein ❌'}")
    if pdfs and stat["dateien"] < len(pdfs):
        console.print(
            "[yellow]Hinweis: Es gibt PDFs, die noch nicht (vollständig) "
            "indexiert sind — führe `python agent.py --index` aus.[/yellow]"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Medizinischer Recherche-Agent (lokale PDFs + PubMed + Websuche)"
    )
    parser.add_argument("frage", nargs="?", help="Einmalige Frage (sonst interaktiver Modus)")
    parser.add_argument("--index", action="store_true", help="PDFs (neu) indexieren")
    parser.add_argument("--local-only", action="store_true", help="Nur lokale PDFs nutzen")
    parser.add_argument("--web-only", action="store_true", help="Nur PubMed/Websuche nutzen")
    args = parser.parse_args()

    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel

    console = Console()

    if args.local_only and args.web_only:
        console.print("[red]--local-only und --web-only schließen sich aus.[/red]")
        sys.exit(1)

    # Modus 1: nur indexieren, dann beenden.
    if args.index:
        import indexer
        indexer.indexieren(zeige_fortschritt=console.print)
        return

    # Tool-Filter für die Recherche-Modi bestimmen.
    tools_filter: set[str] | None = None
    if args.local_only:
        tools_filter = LOKALE_TOOLS
    elif args.web_only:
        tools_filter = WEB_TOOLS

    selbstpruefung(console, mit_web=not args.local_only)

    def eine_frage(frage: str) -> None:
        with console.status("[cyan]Recherchiere …[/cyan]"):
            antwort = frage_beantworten(frage, tools_filter, console)
        console.print(Panel(Markdown(antwort), title="Antwort", border_style="green"))

    # Modus 2: einmalige Frage.
    if args.frage:
        eine_frage(args.frage)
        return

    # Modus 3: interaktiver Frage-Modus.
    console.print(
        "\n[bold cyan]Interaktiver Modus[/bold cyan] — Frage eingeben, "
        "'exit' zum Beenden.\n"
    )
    while True:
        try:
            frage = console.input("[bold]Frage> [/bold]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not frage or frage.lower() in {"exit", "quit", "q"}:
            break
        eine_frage(frage)

    console.print("Bis zum nächsten Mal! 👋")


if __name__ == "__main__":
    main()
