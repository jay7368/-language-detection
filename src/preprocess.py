import unicodedata


def clean_text(text):
    """Lowercase and keep only letters and their vowel marks, in any script."""
    text = unicodedata.normalize("NFC", str(text)).lower()
    # L = letters, M = combining marks (matras), \u200c/\u200d = joiners
    text = "".join(
        ch if unicodedata.category(ch)[0] in "LM" or ch in "\u200c\u200d" else " "
        for ch in text
    )
    return " ".join(text.split())
