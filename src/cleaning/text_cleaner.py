import re
import unicodedata

# optimize line 
MULTIPLE_SPACES_PATTERN = re.compile(r" +")

def normalize_whitespace(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = text.replace("\t", " ")

    text = text.strip()

    lines = [
        MULTIPLE_SPACES_PATTERN.sub(" ", line).strip()
        for line in text.split("\n")
    ]

    normalized_lines = []
    previous_line_empty = False

    for line in lines:
        is_empty = not line

        if is_empty and previous_line_empty:
            continue

        normalized_lines.append(line)
        previous_line_empty = is_empty

    return "\n".join(normalized_lines)

def normalize_unicode(text:str) -> str:
    if not text:
        return ""
    normalized_text = unicodedata.normalize("NFC", text)

    return normalized_text

# def remove_control_characters(text:str) -> dict:
#     if not text:
#         return ""
#     cleaned_text = "".join(
#         character
#         for character in text
#         if unicodedata.category(character) != "Cc"
#         or character in "\n\r\t"

#     )

    # return cleaned_text/

CONTROL_CHARACTER_PATTERN = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
)
def remove_control_characters(text: str) -> bool:
    if not text:
        return ""
    return CONTROL_CHARACTER_PATTERN.sub("",text)


def is_empty_content(text: str) -> bool:
    if not text:
        return True
    return not text.strip()

def clean_text(text:str) -> dict:
    cleaned_text = remove_control_characters(text)

    cleaned_text = normalize_unicode(cleaned_text)

    cleaned_text = normalize_whitespace(cleaned_text)

    empty_status = is_empty_content(cleaned_text)

    return {
        "text": cleaned_text,
        "is_empty":empty_status
    }
