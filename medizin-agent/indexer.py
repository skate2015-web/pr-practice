"""
Indexer: PDFs -> Text pro Seite -> Chunks -> Embeddings -> Vektor-Index.

Ablauf beim Indexieren:
  1. Alle PDFs in PDF_ORDNER einlesen (STRIKT nur lesend!).
  2. Text pro Seite extrahieren (pypdf).
  3. Seiten in Chunks von ~2500 Zeichen mit Überlappung zerlegen.
     Jeder Chunk behält {datei, seite} als Metadaten.
  4. Embeddings berechnen (sentence-transformers, mehrsprachig).
  5. Alles im Projektordner unter .index/ speichern:
       - chunks.json      : Chunk-Texte + Metadaten
       - embeddings.npy   : Embedding-Matrix (eine Zeile pro Chunk)
       - manifest.json    : Datei-Hashes für inkrementelles Nachindexieren

Beim erneuten Start werden nur NEUE oder GEÄNDERTE PDFs neu verarbeitet
(erkannt am SHA256-Hash der Datei). Gelöschte PDFs fliegen aus dem Index.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import config


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def _datei_hash(pfad: Path) -> str:
    """SHA256-Hash einer Datei — erkennt geänderte PDFs zuverlässig."""
    h = hashlib.sha256()
    with open(pfad, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pdfs_im_ordner() -> list[Path]:
    """Alle PDFs im konfigurierten Ordner (nur oberste Ebene + Unterordner)."""
    if not config.PDF_ORDNER.is_dir():
        return []
    return sorted(config.PDF_ORDNER.rglob("*.pdf"))


def _seiten_extrahieren(pfad: Path) -> list[str]:
    """Liest ein PDF und gibt den Text jeder Seite zurück (Index 0 = Seite 1)."""
    from pypdf import PdfReader  # Import hier, damit --help ohne Abhängigkeiten läuft

    reader = PdfReader(str(pfad))
    seiten = []
    for seite in reader.pages:
        try:
            text = seite.extract_text() or ""
        except Exception:
            # Einzelne kaputte Seiten sollen nicht das ganze PDF blockieren.
            text = ""
        seiten.append(text)
    return seiten


def _seite_in_chunks(text: str) -> list[str]:
    """
    Zerlegt den Text EINER Seite in überlappende Chunks.
    Kurze Seiten bleiben ein einziger Chunk. So bleibt die Seitenzahl
    als Metadatum immer exakt korrekt.
    """
    text = text.strip()
    if not text:
        return []
    groesse = config.CHUNK_ZEICHEN
    overlap = config.CHUNK_UEBERLAPPUNG
    if len(text) <= groesse:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        ende = start + groesse
        chunks.append(text[start:ende])
        if ende >= len(text):
            break
        start = ende - overlap  # Überlappung: Kontext an den Rändern erhalten
    return chunks


# ---------------------------------------------------------------------------
# Index laden / speichern
# ---------------------------------------------------------------------------

def _index_laden() -> tuple[list[dict], "object", dict]:
    """Lädt chunks.json, embeddings.npy und manifest.json (falls vorhanden)."""
    import numpy as np

    ordner = config.INDEX_ORDNER
    chunks_datei = ordner / "chunks.json"
    emb_datei = ordner / "embeddings.npy"
    manifest_datei = ordner / "manifest.json"

    if chunks_datei.exists() and emb_datei.exists() and manifest_datei.exists():
        chunks = json.loads(chunks_datei.read_text(encoding="utf-8"))
        embeddings = np.load(emb_datei)
        manifest = json.loads(manifest_datei.read_text(encoding="utf-8"))
        return chunks, embeddings, manifest
    return [], None, {}


def _index_speichern(chunks: list[dict], embeddings, manifest: dict) -> None:
    import numpy as np

    ordner = config.INDEX_ORDNER
    ordner.mkdir(parents=True, exist_ok=True)
    (ordner / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
    )
    np.save(ordner / "embeddings.npy", embeddings)
    (ordner / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def index_statistik() -> dict:
    """Kleine Statistik für die Selbstprüfung beim Start."""
    manifest_datei = config.INDEX_ORDNER / "manifest.json"
    if not manifest_datei.exists():
        return {"dateien": 0, "seiten": 0, "chunks": 0}
    manifest = json.loads(manifest_datei.read_text(encoding="utf-8"))
    return {
        "dateien": len(manifest),
        "seiten": sum(m["seiten"] for m in manifest.values()),
        "chunks": sum(m["chunks"] for m in manifest.values()),
    }


# ---------------------------------------------------------------------------
# Hauptfunktion: (nach-)indexieren
# ---------------------------------------------------------------------------

def indexieren(zeige_fortschritt=print) -> dict:
    """
    Indexiert alle PDFs. Bereits bekannte, unveränderte Dateien werden
    übersprungen (Hash-Vergleich). Gibt eine Statistik zurück.
    """
    import numpy as np
    from sentence_transformers import SentenceTransformer

    pdfs = pdfs_im_ordner()
    if not pdfs:
        zeige_fortschritt(f"⚠️  Keine PDFs in {config.PDF_ORDNER} gefunden.")
        return {"dateien": 0, "seiten": 0, "chunks": 0}

    alte_chunks, alte_embeddings, altes_manifest = _index_laden()

    # 1. Feststellen, welche Dateien neu/geändert/gelöscht sind.
    aktuelle_namen = {str(p.relative_to(config.PDF_ORDNER)) for p in pdfs}
    zu_verarbeiten: list[Path] = []
    neues_manifest: dict = {}

    for pdf in pdfs:
        rel = str(pdf.relative_to(config.PDF_ORDNER))
        h = _datei_hash(pdf)
        if rel in altes_manifest and altes_manifest[rel]["hash"] == h:
            neues_manifest[rel] = altes_manifest[rel]  # unverändert -> behalten
        else:
            zu_verarbeiten.append(pdf)
            neues_manifest[rel] = {"hash": h, "seiten": 0, "chunks": 0}

    geloescht = set(altes_manifest) - aktuelle_namen
    if geloescht:
        zeige_fortschritt(f"🗑  {len(geloescht)} PDF(s) entfernt — fliegen aus dem Index.")

    # 2. Unveränderte Chunks + Embeddings übernehmen.
    behalten_idx = [
        i for i, c in enumerate(alte_chunks)
        if c["datei"] in neues_manifest
        and c["datei"] not in {str(p.relative_to(config.PDF_ORDNER)) for p in zu_verarbeiten}
    ]
    chunks = [alte_chunks[i] for i in behalten_idx]
    embedding_bloecke = []
    if behalten_idx and alte_embeddings is not None:
        embedding_bloecke.append(alte_embeddings[behalten_idx])

    if not zu_verarbeiten and not geloescht:
        zeige_fortschritt("✅ Index ist aktuell — nichts zu tun.")
        return index_statistik()

    # 3. Neue/geänderte PDFs extrahieren und chunken.
    neue_chunks: list[dict] = []
    for pdf in zu_verarbeiten:
        rel = str(pdf.relative_to(config.PDF_ORDNER))
        zeige_fortschritt(f"📄 Lese {rel} …")
        seiten = _seiten_extrahieren(pdf)
        n_chunks = 0
        for seitennr, text in enumerate(seiten, start=1):
            for chunk in _seite_in_chunks(text):
                neue_chunks.append({"text": chunk, "datei": rel, "seite": seitennr})
                n_chunks += 1
        neues_manifest[rel]["seiten"] = len(seiten)
        neues_manifest[rel]["chunks"] = n_chunks

    # 4. Embeddings NUR für die neuen Chunks berechnen (spart viel Zeit).
    if neue_chunks:
        zeige_fortschritt(
            f"🧮 Berechne Embeddings für {len(neue_chunks)} Chunks "
            f"(Modell: {config.EMBEDDING_MODELL}) …"
        )
        modell = SentenceTransformer(config.EMBEDDING_MODELL)
        # normalize_embeddings=True -> Inneres Produkt == Kosinus-Ähnlichkeit
        neue_emb = modell.encode(
            [c["text"] for c in neue_chunks],
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        embedding_bloecke.append(np.asarray(neue_emb, dtype=np.float32))
        chunks.extend(neue_chunks)

    if embedding_bloecke:
        embeddings = np.vstack(embedding_bloecke).astype(np.float32)
    else:
        embeddings = np.zeros((0, 384), dtype=np.float32)

    _index_speichern(chunks, embeddings, neues_manifest)
    stat = index_statistik()
    zeige_fortschritt(
        f"✅ Index gespeichert: {stat['dateien']} PDFs, "
        f"{stat['seiten']} Seiten, {stat['chunks']} Chunks."
    )
    return stat
