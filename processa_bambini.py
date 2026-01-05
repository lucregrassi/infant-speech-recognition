import os
from typing import Optional
import pandas as pd
import re
import unicodedata

# Importiamo le funzioni dal tuo script esistente
from phonemic_transcription import (
    load_asr_pipeline,
    speech_to_text,
    text_to_phonemes,
    generate_variants_with_ffmpeg,
)

# --- CONFIGURAZIONE ---------------------------------------------------------
AUDIO_ROOT = "audio"
EXCEL_SOURCE = "dati_bambini.xlsx"
EXCEL_OUTPUT = "dati_bambini_processati.xlsx"

# lista dei bambini da processare in questo run
BAMBINI_DA_PROCESSARE = [10]   # oppure [7], [3,7], ecc.


# --- UTILS TESTUALI ---------------------------------------------------------
def char_diff(item: str, modello: str) -> int:
    """
    Ritorna la distanza di Levenshtein tra ITEM e MODELLO.
    I testi vengono normalizzati (minuscolo, senza accenti, solo lettere).
    """
    item_n = normalize_text(str(item))
    mod_n = normalize_text(str(modello))

    return levenshtein(item_n, mod_n)

def normalize_text(s: str) -> str:
    """Minuscolo, senza accenti e punteggiatura, spazi normalizzati."""
    if not isinstance(s, str):
        return ""
    s = s.strip().lower()

    # rimuove accenti
    s = "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )

    # tieni solo lettere e spazi
    out = []
    for c in s:
        if c.isalpha() or c.isspace():
            out.append(c)
    s = "".join(out)

    # comprimi spazi
    s = " ".join(s.split())
    return s


def levenshtein(a: str, b: str) -> int:
    """Distanza di Levenshtein semplice (caratteri)."""
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, start=1):
            temp = dp[j]
            if ca == cb:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[-1]


def similarity(a: str, b: str) -> float:
    """Ritorna una similarità in [0,1] (1 = identico)."""
    a_n = normalize_text(a)
    b_n = normalize_text(b)
    if not a_n and not b_n:
        return 1.0
    if not a_n or not b_n:
        return 0.0
    dist = levenshtein(a_n, b_n)
    max_len = max(len(a_n), len(b_n))
    return 1.0 - dist / max_len


# --- RICERCA FILE AUDIO -----------------------------------------------------

def trova_file_audio(audio_dir: str, base_name: str) -> Optional[str]:
    """
    Cerca base_name con diverse estensioni nella cartella audio_dir.
    base_name viene già normalizzato (minuscolo, senza spazi).
    """
    base_name = base_name.strip().lower()
    possibili = [
        f"{base_name}.mp3",
        f"{base_name}.wav",
        f"{base_name}.m4a",
        f"{base_name}.flac",
    ]
    for fname in possibili:
        path = os.path.join(audio_dir, fname)
        if os.path.isfile(path):
            return path
    return None


# --- LOGICA PRINCIPALE PER L'EXCEL ------------------------------------------

def process_sheet(df: pd.DataFrame, sheet_name: str, bambino_num: int, asr) -> pd.DataFrame:
    """
    Processa un singolo foglio:
    - usa SEMPRE la trascrizione dell'audio originale come base
    - considera le varianti pitch/velocità SOLO se riducono la distanza
      tra trascrizione del modello e ITEM atteso
    - a parità di distanza, preferisce SEMPRE l'audio originale
    - tra le varianti che migliorano la distanza, sceglie quella più vicina
      alla PRODUZIONE BAMBINO
    - riempie:
        trascrizione modello
        IPA modello
        correttezza        (1 se distanza da ITEM == 0, altrimenti 0)
        differenza         (corretto/logopedista - correttezza)
        semitono, velocità (variante migliore, 0 / 1x se originale)
        diff_caratteri     (Levenshtein(ITEM, trascrizione modello))
    """
    audio_dir = os.path.join(AUDIO_ROOT, f"b{bambino_num}")

    if "semitono" not in df.columns:
        df["semitono"] = None
    if "velocità" not in df.columns:
        df["velocità"] = None

    if "diff_modello_item" not in df.columns:
        df["diff_modello_item"] = None
    if "diff_modello_logopedista" not in df.columns:
        df["diff_modello_logopedista"] = None
    if "diff_logopedista_item" not in df.columns:
        df["diff_logopedista_item"] = None

    for idx, row in df.iterrows():
        item = row.get("ITEM")
        produzione = row.get("PRODUZIONE BAMBINO")

        # se non c'è ITEM, salta
        if not isinstance(item, str) or not item.strip():
            continue

        target_item_n = normalize_text(str(item))
        target_prod = str(produzione) if isinstance(produzione, str) else ""

        # nome file audio derivato da ITEM (es. "GATTO" -> "gatto")
        audio_name = normalize_text(str(item)).replace(" ", "")
        audio_path = trova_file_audio(audio_dir, audio_name)

        if audio_path is None:
            print(f"[WARN] Audio non trovato per ITEM '{item}' nel foglio '{sheet_name}' (cartella: {audio_dir})")
            continue

        print(f"[INFO] Elaboro '{item}' (bambino {bambino_num}) - file originale: {audio_path}")

        # 1) TRASCRIZIONE AUDIO ORIGINALE (sempre)
        try:
            orig_text = speech_to_text(asr, audio_path)
        except Exception as e:
            print(f"[ERRORE] ASR fallito sull'audio originale {audio_path}: {e}")
            continue

        orig_ipa = text_to_phonemes(orig_text)
        orig_dist_item = levenshtein(target_item_n, normalize_text(orig_text))
        orig_sim_prod = similarity(orig_text, target_prod)

        # inizialmente il "best" è l'ORIGINALE
        best_text = orig_text
        best_ipa = orig_ipa
        best_pitch = 0.0
        best_speed = 1.0
        best_dist_item = orig_dist_item
        best_sim_prod = orig_sim_prod

        # 2) VARIANTI PITCH/VELOCITÀ
        try:
            variants = generate_variants_with_ffmpeg(audio_path)
        except Exception as e:
            print(f"[ERRORE] Generazione varianti fallita per {audio_path}: {e}")
            variants = []

        for var_path, pitch, speed in variants:
            # se per caso la funzione include anche l'originale, lo saltiamo
            if os.path.abspath(var_path) == os.path.abspath(audio_path):
                continue

            try:
                testo = speech_to_text(asr, var_path)
            except Exception as e:
                print(f"[ERRORE] ASR fallito su variante {var_path}: {e}")
                continue

            ipa = text_to_phonemes(testo)
            dist_item = levenshtein(target_item_n, normalize_text(testo))
            sim_prod = similarity(testo, target_prod)

            # REGOLA IMPORTANTE:
            # usa la variante SOLO se riduce la distanza rispetto all'audio originale
            if dist_item >= orig_dist_item:
                # non migliora l'originale: la ignoriamo
                continue

            # tra le varianti che migliorano, scegli:
            # - distanza minore da ITEM
            # - a parità di distanza, similarità maggiore con PRODUZIONE BAMBINO
            if (dist_item < best_dist_item) or (
                dist_item == best_dist_item and sim_prod > best_sim_prod
            ):
                best_text = testo
                best_ipa = ipa
                best_pitch = float(pitch)
                best_speed = float(speed)
                best_dist_item = dist_item
                best_sim_prod = sim_prod

        # 3) SCRITTURA NEI CAMPI DEL DATAFRAME

        # trascrizione e IPA scelti (originale o variante)
        df.at[idx, "trascrizione modello"] = best_text
        df.at[idx, "IPA modello"] = best_ipa

        # testi normalizzati
        item_n = target_item_n
        modello_n = normalize_text(best_text)
        bambino_text = str(produzione) if isinstance(produzione, str) else ""
        bambino_n = normalize_text(bambino_text)

        # 1) MODELLO ↔ ITEM
        diff_modello_item = levenshtein(modello_n, item_n)
        df.at[idx, "diff_modello_item"] = int(diff_modello_item)

        # 2) MODELLO ↔ LOGOPEDISTA (produzione bambino)
        diff_modello_logopedista = levenshtein(modello_n, bambino_n)
        df.at[idx, "diff_modello_logopedista"] = int(diff_modello_logopedista)

        # 3) LOGOPEDISTA ↔ ITEM
        diff_logopedista_item = levenshtein(bambino_n, item_n)
        df.at[idx, "diff_logopedista_item"] = int(diff_logopedista_item)

        # correttezza del modello: 1 se MODELLO == ITEM
        correttezza_modello = 1 if diff_modello_item == 0 else 0
        df.at[idx, "correttezza"] = correttezza_modello

        # prendi il giudizio della logopedista:
        # - per alcuni fogli la colonna si chiama "corretto"
        # - per i primi fogli è "produzione corretta=1"
        if "corretto" in df.columns:
            corretto_logopedista = row.get("corretto")
        elif "produzione corretta=1" in df.columns:
            corretto_logopedista = row.get("produzione corretta=1")
        else:
            corretto_logopedista = None

        try:
            diff = float(corretto_logopedista) - float(correttezza_modello)
        except Exception:
            diff = None
        df.at[idx, "differenza"] = diff

        # salva pitch/velocità della scelta finale
        df.at[idx, "semitono"] = best_pitch
        df.at[idx, "velocità"] = f"{best_speed}x"

    return df


def main():
    # carico il modello una sola volta
    asr = load_asr_pipeline()

    # 1) Leggo la struttura dei fogli dal file sorgente (dati_bambini.xlsx)
    src_xls = pd.ExcelFile(EXCEL_SOURCE)
    src_sheet_names = src_xls.sheet_names

    # mappa: numero bambino -> nome foglio (usando regex b_<numero> all'inizio)
    idx_to_sheet = {}
    for name in src_sheet_names:
        m = re.match(r"b_(\d+)", name)
        if m:
            num = int(m.group(1))
            idx_to_sheet[num] = name

    # 2) Costruisco il dizionario dei fogli da scrivere nel file di output
    sheets_out = {}

    if os.path.exists(EXCEL_OUTPUT):
        # Se il file processato esiste già, lo uso come base
        print(f"[INFO] Apro file di output esistente: {EXCEL_OUTPUT}")
        out_xls = pd.ExcelFile(EXCEL_OUTPUT)
        for name in out_xls.sheet_names:
            sheets_out[name] = pd.read_excel(EXCEL_OUTPUT, sheet_name=name)

        # Se nel sorgente ci sono fogli che non esistono ancora nel file processato,
        # li aggiungo copiandoli dal sorgente
        for name in src_sheet_names:
            if name not in sheets_out:
                sheets_out[name] = pd.read_excel(EXCEL_SOURCE, sheet_name=name)
    else:
        # Se il file processato NON esiste ancora, parto dal sorgente
        print(f"[INFO] File di output non trovato, lo creo da {EXCEL_SOURCE}")
        for name in src_sheet_names:
            sheets_out[name] = pd.read_excel(EXCEL_SOURCE, sheet_name=name)

    # 3) Processa solo i bambini richiesti, leggendo SEMPRE i dati dal sorgente
    for bambino_num in BAMBINI_DA_PROCESSARE:
        if bambino_num not in idx_to_sheet:
            print(f"[WARN] Nessun foglio trovato in {EXCEL_SOURCE} per il bambino {bambino_num}")
            continue

        sheet_name = idx_to_sheet[bambino_num]
        print(f"\n[===] Processando bambino {bambino_num} (foglio '{sheet_name}')")

        # leggo il foglio del bambino DAL FILE SORGENTE (così prendo eventuali aggiornamenti della logopedista)
        df_src = pd.read_excel(EXCEL_SOURCE, sheet_name=sheet_name)

        # applico la logica di processamento (quella che abbiamo definito prima)
        df_proc = process_sheet(df_src, sheet_name, bambino_num, asr)

        # sovrascrivo SOLO questo foglio nella struttura di output
        sheets_out[sheet_name] = df_proc

    # 4) Scrivo il file di output con tutti i fogli (solo quelli dei bambini processati sono cambiati)
    with pd.ExcelWriter(EXCEL_OUTPUT, engine="openpyxl", mode="w") as writer:
        for name, df in sheets_out.items():
            df.to_excel(writer, sheet_name=name, index=False)

    print(f"\n[OK] Aggiornato '{EXCEL_OUTPUT}'.")
    print(f"    Bambini processati in questo run: {BAMBINI_DA_PROCESSARE}")


if __name__ == "__main__":
    main()