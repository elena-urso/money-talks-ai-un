#!/usr/bin/env python3
"""Crea un unico CSV dei discorsi TXT in Download/Archive (sessioni 2022-2025).

Doppio clic sullo script oppure: python3 unisci_archive_2022_2025.py
Opzionale per terminale: --archive /percorso/Archive --output /percorso/file.csv
Solo librerie standard Python. Le colonne sono identiche a discorsi_2025.csv.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

YEARS = (2022, 2023, 2024, 2025)
COLONNE = ("speech_id", "date", "speaker", "text")


def trova_archive():
    home = Path.home()
    possibili = [
        home / "Downloads" / "Archive",  # macOS, Windows, Linux
        home / "Download" / "Archive",
        home / "Scaricati" / "Archive",
        home / "Scaricamenti" / "Archive",
    ]
    for percorso in possibili:
        if percorso.is_dir():
            return percorso
    return None


def scegli_archive():
    """Fallback grafico se la cartella non e' nel percorso usuale."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.update()
        selezione = filedialog.askdirectory(
            parent=root,
            title="Seleziona la cartella Archive dentro Download",
            initialdir=str(Path.home() / "Downloads"),
        )
        root.destroy()
        return Path(selezione) if selezione else None
    except Exception:
        return None


def cartelle_anni(archive):
    """Seleziona solo directory che contengono l'anno 2022-2025 nel nome."""
    risultato = {}
    for cartella in archive.iterdir():
        if not cartella.is_dir() or cartella.name.startswith("."):
            continue
        for anno in YEARS:
            if re.search(rf"(?<!\d){anno}(?!\d)", cartella.name):
                if anno in risultato:
                    raise ValueError(
                        f"Due cartelle corrispondono al {anno}: "
                        f"'{risultato[anno].name}' e '{cartella.name}'."
                    )
                risultato[anno] = cartella
                break
    assenti = [str(anno) for anno in YEARS if anno not in risultato]
    if assenti:
        raise FileNotFoundError(
            "Nella cartella Archive mancano le cartelle per gli anni: "
            + ", ".join(assenti)
            + ". Non ho creato un CSV parziale."
        )
    return risultato


def ricava_speaker(path, anno):
    """Prende il codice paese dal nome CODICE_SESSIONE_ANNO.txt (es. EU_79_2024.txt o KOR_79_2024.txt)."""
    m = re.fullmatch(r"([A-Za-z]{2,3})_(\d{1,3})_(\d{4})", path.stem)
    if not m:
        raise ValueError(f"Nome file non conforme a CODICE_SESSIONE_ANNO.txt (2 o 3 lettere): {path.name}")
    codice, sessione, anno_file = m.groups()
    if int(anno_file) != anno:
        raise ValueError(f"Anno nel nome discordante dalla cartella {anno}: {path.name}")
    return codice.upper()


def leggi_testo(path):
    data = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            contenuto = data.decode(enc)
            return re.sub(r"\s+", " ", contenuto.replace("\ufeff", "")).strip()
        except UnicodeDecodeError:
            pass
    raise UnicodeError(f"Impossibile decodificare {path}")


def genera(archive, output):
    archive = Path(archive).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if not archive.is_dir():
        raise FileNotFoundError(f"Cartella Archive inesistente: {archive}")

    cartelle = cartelle_anni(archive)
    righe = []
    conteggi = {}
    problemi = []
    gia_visti = set()
    for anno in YEARS:
        directory = cartelle[anno]
        # Include anche eventuali sottocartelle; esclude file nascosti e duplicati.
        files = sorted(
            (p for p in directory.rglob("*")
             if p.is_file() and p.suffix.lower() == ".txt"
             and not any(part.startswith(".") or part == "__MACOSX"
                         for part in p.relative_to(directory).parts)),
            key=lambda p: str(p.relative_to(directory)).casefold(),
        )
        validi = 0
        for p in files:
            if p.resolve() in gia_visti:
                continue
            gia_visti.add(p.resolve())
            try:
                speaker = ricava_speaker(p, anno)
                testo = leggi_testo(p)
                if not testo:
                    problemi.append(f"Vuoto: {p}")
                    continue
                righe.append({
                    "speech_id": f"S{len(righe) + 1:03d}",
                    "date": str(anno),  # Anno ricavato dalla cartella e verificato nel nome del file.
                    "speaker": speaker,  # Codice identificativo di 2 o 3 lettere dal nome del file.
                    "text": testo,
                })
                validi += 1
            except (OSError, UnicodeError, ValueError) as exc:
                problemi.append(f"Non letto: {p}: {exc}")
        conteggi[anno] = validi

    if problemi:
        raise RuntimeError(
            "Sono stati trovati file vuoti, illeggibili o con nomi non conformi. Nessun CSV creato, "
            "per evitare omissioni silenziose:\n" + "\n".join(problemi[:25])
        )
    if not righe:
        raise ValueError("Nessun file .txt trovato nelle quattro cartelle.")

    output.parent.mkdir(parents=True, exist_ok=True)
    # CSV UTF-8, virgole, virgolette gestite automaticamente, CRLF.
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLONNE, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(righe)
    return conteggi, len(righe), output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Cartella Archive (predefinita: ~/Downloads/Archive)")
    parser.add_argument("--output", type=Path, help="CSV da creare (predefinito: nella cartella Downloads)")
    args = parser.parse_args()

    archive = args.archive or trova_archive() or scegli_archive()
    if archive is None:
        print("Cartella Archive non trovata o selezione annullata.", file=sys.stderr)
        return 1
    output = args.output or (Path(archive).parent / "discorsi_2022_2025.csv")
    try:
        conteggi, totale, file_csv = genera(archive, output)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERRORE: {exc}", file=sys.stderr)
        try:
            from tkinter import messagebox
            messagebox.showerror("Errore unione discorsi", str(exc))
        except Exception:
            pass
        return 1

    msg = (
        f"CSV creato: {file_csv}\n"
        + "\n".join(f"{anno}: {conteggi[anno]} discorsi" for anno in YEARS)
        + f"\nTotale: {totale} discorsi"
    )
    print(msg)
    try:
        from tkinter import messagebox
        messagebox.showinfo("Unione completata", msg)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
