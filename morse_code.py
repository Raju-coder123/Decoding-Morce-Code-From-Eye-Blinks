#!/usr/bin/python3
# morse_code.py

# Mapping from alphanumeric + punctuation to Morse.
alphaToMorse = {
    'a': ".-",    'b': "-...",  'c': "-.-.",  'd': "-..",   'e': ".",
    'f': "..-.",  'g': "--.",   'h': "....",  'i': "..",    'j': ".---",
    'k': "-.-",   'l': ".-..",  'm': "--",    'n': "-.",    'o': "---",
    'p': ".--.",  'q': "--.-",  'r': ".-.",   's': "...",   't': "-",
    'u': "..-",   'v': "...-",  'w': ".--",   'x': "-..-",  'y': "-.--",
    'z': "--..",
    '1': ".----", '2': "..---", '3': "...--", '4': "....-", '5': ".....",
    '6': "-....", '7': "--...", '8': "---..", '9': "----.", '0': "-----",
    ' ': "¦",     # special token the app uses for word gap (paired with "/")
    '.': ".-.-.-", ',': "--..--", '?': "..--..", "'": ".----.",
    '@': ".--.-.", '-': "-....-", '"': ".-..-.", ':': "---...", ';': "---...",
    '=': "-...-", '!': "-.-.--", '/': "-..-.", '(': "-.--.",  ')': "-.--.-"
}

# Reverse map for decoding Morse -> text
MORSE_REVERSED = {value: key for key, value in alphaToMorse.items()}


def from_morse(s: str) -> str:
    """
    Decode a Morse sequence string into text.
    - Expects characters separated by "/", with optional "¦" to indicate a space.
    - Example inputs:
        ".-/-.../-.-."           -> "abc"
        ".-/-.../¦/"             -> "ab "  (space added)
        ".... . .-.. .-.. ---"   -> this will not decode correctly unless "/" is used
    """
    result = ""
    # Split on "/" to get individual Morse tokens; "¦" is a special token for space.
    for token in s.split("/"):
        if token == "":
            continue
        if token in MORSE_REVERSED:
            result += MORSE_REVERSED[token]
        else:
            # If unknown token, keep going; caller may just be mid-gesture
            print(f"{token} could not be translated.")
    return result


def to_morse(text: str) -> str:
    """
    Encode plain text into Morse separated by "/".
    Spaces become "¦" (and will be output as '¦/'), mirroring the decoder.
    Example:
        to_morse("hi there") -> "....../../¦/ - /.... / . / .-. / ."
        (without extra spaces; actual output is tokens joined by "/")
    """
    out = []
    for ch in text.lower():
        if ch in alphaToMorse:
            out.append(alphaToMorse[ch])
        else:
            # skip unsupported characters
            continue
    # Join with "/" to mirror the engine's expectations
    return "/".join(out)
