import sys
import subprocess
import sounddevice as sd
import soundfile as sf
import torch
from transformers import pipeline
import logging

logging.getLogger("transformers").setLevel(logging.ERROR)

# =======================
#  CONFIGURAZIONE BASE
# =======================

SAMPLE_RATE = 16000
DURATA_REGISTRAZIONE = 10  # secondi per ogni frase


# =======================
#  UTILS AUDIO
# =======================

def record_audio(output_file: str, duration: int = DURATA_REGISTRAZIONE,
                 samplerate: int = SAMPLE_RATE):
    """
    Registra audio dal microfono di default per 'duration' secondi.
    """
    print(f"[+] Registrazione per {duration} secondi...")
    print("[*] Inizia a parlare ORA...")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate,
                   channels=1, dtype='float32')
    sd.wait()
    sf.write(output_file, audio, samplerate)
    print(f"[+] Audio salvato in: {output_file}")
    return output_file


# =======================
#  ASR wav2vec2 ITALIANO
# =======================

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


# =======================
#  TESTO → IPA (espeak-ng)
# =======================

def text_to_phonemes(text: str, language: str = "it") -> str:
    """
    Usa direttamente espeak-ng per ottenere l'IPA.
    """
    if not text:
        return ""
    try:
        # -v it   = voce italiana
        # --ipa   = output IPA
        # -q      = quiet (niente audio)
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


# =======================
#  CONFRONTO FONEMICO
# =======================

def normalize_ipa(s: str) -> str:
    """
    Rimuove accenti e segni di lunghezza (togliere se invece interessa valutare anche quelli - dettagli prosodici).
    """
    remove_chars = ["ˈ", "ˌ", "ː"]
    for ch in remove_chars:
        s = s.replace(ch, "")
    return s.strip()


def ipa_to_tokens(s: str):
    """
    Trasforma una stringa IPA in lista di “token fonemici”.
    Usando le parole IPA come unità:
    """
    # s = normalize_ipa(s)
    # tokens = s.split()  # split per parola IPA
    # return tokens

    # Usando i segmenti (caratteri IPA)
    s = normalize_ipa(s)
    s = s.replace(" ", "")
    return list(s)


def levenshtein_alignment(ref, hyp):
    """
    Allineamento fonema-fonema (in realtà token-token) con Levenshtein.
    ref, hyp: liste di token.
    Ritorna:
      - ops: lista di (op, ref_tok, hyp_tok), op in {OK, SUB, DEL, INS}
      - dist: distanza Levenshtein (numero di operazioni)
    """
    n = len(ref)
    m = len(hyp)

    dp = [[0]*(m+1) for _ in range(n+1)]
    back = [[None]*(m+1) for _ in range(n+1)]

    for i in range(1, n+1):
        dp[i][0] = i
        back[i][0] = "DEL"
    for j in range(1, m+1):
        dp[0][j] = j
        back[0][j] = "INS"

    for i in range(1, n+1):
        for j in range(1, m+1):
            if ref[i-1] == hyp[j-1]:
                cost_sub = dp[i-1][j-1]      # OK
            else:
                cost_sub = dp[i-1][j-1] + 1  # SUB

            cost_del = dp[i-1][j] + 1
            cost_ins = dp[i][j-1] + 1

            best = min(cost_sub, cost_del, cost_ins)
            dp[i][j] = best

            if best == cost_sub:
                back[i][j] = "OK" if ref[i-1] == hyp[j-1] else "SUB"
            elif best == cost_del:
                back[i][j] = "DEL"
            else:
                back[i][j] = "INS"

    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op == "OK" or op == "SUB":
            ops.append((op, ref[i-1] if i > 0 else None,
                             hyp[j-1] if j > 0 else None))
            i -= 1
            j -= 1
        elif op == "DEL":
            ops.append(("DEL", ref[i-1], None))
            i -= 1
        elif op == "INS":
            ops.append(("INS", None, hyp[j-1]))
            j -= 1
        else:
            break

    ops.reverse()
    return ops, dp[n][m]


def evaluate_pronunciation(ref_ipa: str, hyp_ipa: str):
    """
    ref_ipa: IPA target adulto
    hyp_ipa: IPA prodotto (da trascrizione + espeak-ng)

    Ritorna un dict con accuratezza e dettagli.
    """
    ref_tokens = ipa_to_tokens(ref_ipa)
    hyp_tokens = ipa_to_tokens(hyp_ipa)

    ops, dist = levenshtein_alignment(ref_tokens, hyp_tokens)

    n_ok = sum(1 for op, r, h in ops if op == "OK")
    n_sub = sum(1 for op, r, h in ops if op == "SUB")
    n_del = sum(1 for op, r, h in ops if op == "DEL")
    n_ins = sum(1 for op, r, h in ops if op == "INS")

    if len(ref_tokens) > 0:
        accuracy = n_ok / len(ref_tokens)
    else:
        accuracy = 0.0

    return {
        "ref_tokens": ref_tokens,
        "hyp_tokens": hyp_tokens,
        "ops": ops,
        "distance": dist,
        "n_ok": n_ok,
        "n_sub": n_sub,
        "n_del": n_del,
        "n_ins": n_ins,
        "accuracy": accuracy,
    }


# =======================
#  MAIN: LOOP SULLE FRASI
# =======================

def load_phrases(path: str):
    with open(path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f.readlines()]
    # rimuove vuote
    return [l for l in lines if l]


def main():
    if len(sys.argv) < 2:
        print("Uso: python phonemic_recorder.py frasi.txt")
        sys.exit(1)

    phrases_file = sys.argv[1]
    phrases = load_phrases(phrases_file)

    if not phrases:
        print("[!] Nessuna frase trovata nel file.")
        sys.exit(1)

    print(f"[+] Trovate {len(phrases)} frasi nel file.")

    asr = load_asr_pipeline()

    for idx, frase in enumerate(phrases, start=1):
        print("\n" + "="*60)
        print(f"Frase {idx}: {frase}")

        # fonemi target (adulto) dalla frase di testo
        target_ipa = text_to_phonemes(frase)
        print(f"[DEBUG] IPA target: {target_ipa}")

        input("Premi INVIO quando sei pronta a ripetere la frase...")

        audio_path = f"frase_{idx}.wav"
        record_audio(audio_path, duration=DURATA_REGISTRAZIONE)

        riconosciuto = speech_to_text(asr, audio_path)
        print(f"\nTesto riconosciuto: {riconosciuto}")

        produced_ipa = text_to_phonemes(riconosciuto)
        print(f"IPA prodotto: {produced_ipa}")

        result = evaluate_pronunciation(target_ipa, produced_ipa)

        acc = result["accuracy"] * 100
        print(f"\nAccuratezza fonemica (a livello di 'token IPA'): {acc:.1f}%")
        print(f"OK: {result['n_ok']}  SUB: {result['n_sub']}  "
              f"DEL: {result['n_del']}  INS: {result['n_ins']}")
        print("\nDettaglio allineamento:")
        for op, r, h in result["ops"]:
            print(f"{op:3s} | {str(r):15s} -> {str(h):15s}")

    print("\n[+] Valutazione completata per tutte le frasi.")


if __name__ == "__main__":
    main()
