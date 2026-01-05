import sys
import os
import math
import shutil
import subprocess
import logging

import torch
from transformers import pipeline

logging.getLogger("transformers").setLevel(logging.ERROR)

# Variazioni di pitch in semitoni (negative = voce più bassa)
PITCH_SEMITONES = [-1, -2]

# Variazioni di velocità (fattore atempo)
SPEED_FACTORS = [0.9, 1.1, 1.2]

# Frequenza di campionamento target per l'ASR
TARGET_SR = 16000


def load_asr_pipeline():
    device = 0 if torch.cuda.is_available() else -1
    print("[+] Carico modello wav2vec2 italiano...")
    asr = pipeline(
        task="automatic-speech-recognition",
        model="jonatasgrosman/wav2vec2-large-xlsr-53-italian",
        device=device
    )
    return asr


def speech_to_text(asr, audio_path: str) -> str:
    print(f"[+] Trascrizione dell'audio: {audio_path}")
    result = asr(audio_path)
    if isinstance(result, dict):
        text = result.get("text", "")
    else:
        text = result[0].get("text", "")
    return text.strip()


def text_to_phonemes(text: str, language: str = "it") -> str:
    if not text:
        return ""
    try:
        result = subprocess.run(
            ["espeak-ng", "-v", language, "--ipa", "-q", text],
            capture_output=True,
            text=True,
            check=True
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        print("[!] Errore chiamando espeak-ng:", e)
        print("[!] stdout:", e.stdout)
        print("[!] stderr:", e.stderr)
        return ""


# utility functions for speed and pitch
def has_rubberband() -> bool:
    """Verifica se ffmpeg supporta il filtro rubberband (pitch-shift di qualità)."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-filters"],
            capture_output=True,
            text=True
        )
        return "rubberband" in out.stdout
    except Exception:
        return False


def rubberband_pitch_filter(semitones: int) -> str:
    """
    Filtro rubberband per shift di pitch in semitoni
    senza cambiare la durata.
    """
    pitch_factor = 2 ** (semitones / 12.0)
    return f"rubberband=pitch={pitch_factor:.6f}"


def fallback_pitch_filter(semitones: int) -> str:
    """
    Shift di pitch senza cambiare la durata usando solo filtri base:
      - asetrate: cambia pitch e durata
      - atempo: compensa la durata per tornare circa all'originale
      - aresample: assicura la frequenza TARGET_SR
    """
    pitch_factor = 2 ** (semitones / 12.0)
    tempo_compensation = 1.0 / pitch_factor

    # atempo accetta solo valori tra 0.5 e 2.0 → spezzettiamo se necessario
    atempos = []
    remaining = tempo_compensation

    while remaining > 2.0:
        atempos.append(2.0)
        remaining /= 2.0

    while remaining < 0.5:
        atempos.append(0.5)
        remaining /= 0.5

    atempos.append(remaining)

    chain = [f"asetrate={TARGET_SR}*{pitch_factor}"]
    for t in atempos:
        chain.append(f"atempo={t:.6f}")
    chain.append(f"aresample={TARGET_SR}")

    return ",".join(chain)


def generate_variants_with_ffmpeg(input_path: str) -> list:
    """
    Genera tre famiglie di varianti audio a partire da input_path:

      1) SOLO PITCH (velocità ≈ 1.0):
         file: <base>_pitch-4.wav, <base>_pitch-8.wav, ...

      2) SOLO SPEED (pitch originale):
         file: <base>_speed08.wav, <base>_speed09.wav, ...

      3) PITCH + SPEED:
         file: <base>_pitch-4_speed08.wav, ...

    Tutti i file sono salvati in una cartella:
        <cartella_originale>/<nome_base>/

    Restituisce lista di tuple:
        (output_path, pitch_semitones, speed_factor)
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg non trovato nel PATH. Installalo per usare le varianti audio.")

    rb_ok = has_rubberband()
    variants = []

    base_dir = os.path.dirname(os.path.abspath(input_path))
    base_name = os.path.splitext(os.path.basename(input_path))[0]

    out_dir = os.path.join(base_dir, base_name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[+] Genero varianti nella cartella: {out_dir}")
    print(f"[+] rubberband disponibile: {rb_ok}")

    # ---------- A) SOLO PITCH (velocità 1.0) ----------
    for semitones in PITCH_SEMITONES:
        if rb_ok:
            pitch_filter = rubberband_pitch_filter(semitones)
        else:
            pitch_filter = fallback_pitch_filter(semitones)

        out_name = f"{base_name}_pitch{semitones:+d}.wav"
        out_path = os.path.join(out_dir, out_name)

        cmd = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-ac", "1",
            "-ar", str(TARGET_SR),
            "-af", pitch_filter,
            out_path
        ]

        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            variants.append((out_path, semitones, 1.0))
        except subprocess.CalledProcessError as e:
            print(f"[!] Errore generando variante SOLO PITCH {semitones:+d}: {e}")

    # ---------- B) SOLO SPEED (pitch originale) ----------
    for speed in SPEED_FACTORS:
        speed_str = str(speed).replace(".", "")
        out_name = f"{base_name}_speed{speed_str}.wav"
        out_path = os.path.join(out_dir, out_name)

        cmd = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-ac", "1",
            "-ar", str(TARGET_SR),
            "-af", f"atempo={speed:.3f}",
            out_path
        ]

        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            variants.append((out_path, 0, speed))
        except subprocess.CalledProcessError as e:
            print(f"[!] Errore generando variante SOLO SPEED {speed:.1f}x: {e}")

    # ---------- C) PITCH + SPEED ----------
    for semitones in PITCH_SEMITONES:
        if rb_ok:
            pitch_filter = rubberband_pitch_filter(semitones)
        else:
            pitch_filter = fallback_pitch_filter(semitones)

        for speed in SPEED_FACTORS:
            speed_str = str(speed).replace(".", "")
            out_name = f"{base_name}_pitch{semitones:+d}_speed{speed_str}.wav"
            out_path = os.path.join(out_dir, out_name)

            afilter = f"{pitch_filter},atempo={speed:.3f}"

            cmd = [
                "ffmpeg", "-y",
                "-i", input_path,
                "-ac", "1",
                "-ar", str(TARGET_SR),
                "-af", afilter,
                out_path
            ]

            try:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                variants.append((out_path, semitones, speed))
            except subprocess.CalledProcessError as e:
                print(f"[!] Errore generando variante PITCH {semitones:+d} + SPEED {speed:.1f}x: {e}")

    return variants


def main():
    if len(sys.argv) < 2:
        print("Uso: python phonemica_da_mp3.py file1.mp3 [file2.mp3 file3.mp3 ...]")
        sys.exit(1)

    audio_files = sys.argv[1:]
    asr = load_asr_pipeline()

    for path in audio_files:
        print("\n" + "="*60)
        print(f"File originale: {path}")

        # 1) Trascrizione audio originale (baseline)
        testo_orig = speech_to_text(asr, path)
        print("\n[TRASCRIZIONE ORIGINALE]")
        print(testo_orig)

        ipa_orig = text_to_phonemes(testo_orig)
        print("\n[IPA ORIGINALE]")
        print(ipa_orig)

        # 2) Generazione varianti pitch/velocità
        print("\n[+] Genero varianti pitch/velocità con ffmpeg...")
        try:
            variants = generate_variants_with_ffmpeg(path)
        except RuntimeError as e:
            print("[!] Errore nella generazione delle varianti:", e)
            continue

        if not variants:
            print("[!] Nessuna variante generata, passo al prossimo file.")
            continue

        # 3) Trascrivo tutte le varianti
        print(f"[+] Trascrivo {len(variants)} varianti dell'audio...")
        for var_path, semitones, speed in variants:
            print("\n" + "-"*40)

            desc = []
            if semitones != 0:
                desc.append(f"pitch {semitones:+d} semitoni")
            if abs(speed - 1.0) > 1e-6:
                desc.append(f"velocità {speed:.1f}x")
            if not desc:
                desc_text = "variante (nessuna modifica?)"
            else:
                desc_text = ", ".join(desc)

            print(f"Variante: {desc_text}")
            print(f"File: {var_path}")

            testo_var = speech_to_text(asr, var_path)
            print(f"Testo riconosciuto:\n{testo_var}")

            ipa_var = text_to_phonemes(testo_var)
            print(f"\nTrascrizione IPA:\n{ipa_var}")

        print("\n[+] Elaborazione del file completata.")

    print("\n[+] Elaborazione di tutti i file completata.")


if __name__ == "__main__":
    main()