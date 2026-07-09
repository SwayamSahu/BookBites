"""OCR engine abstraction.

Every engine returns the same structure: plain text plus word records with
normalized (0-1) bounding boxes, so the rest of the system (search,
highlighting, PDF export) is engine-agnostic. Tesseract is the default;
a GPU engine like Surya can be added as another subclass.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pytesseract
from PIL import Image


@dataclass
class Word:
    text: str
    confidence: float  # 0-100
    x: float  # normalized 0-1, relative to page image
    y: float
    w: float
    h: float
    line_id: int
    seq: int  # reading-order index within the page


@dataclass
class PageOcrResult:
    text: str
    words: "list[Word]" = field(default_factory=list)
    mean_confidence: float = 0.0


def normalize_token(token: str) -> str:
    """Normalization used for both indexing and query matching."""
    token = token.lower()
    token = token.replace("ﬁ", "fi").replace("ﬂ", "fl")
    token = token.replace("’", "'").replace("‘", "'")
    token = token.replace("“", '"').replace("”", '"')
    return re.sub(r"[^\w']+", "", token, flags=re.UNICODE)


class OcrEngine(ABC):
    @abstractmethod
    def recognize(self, image: np.ndarray, lang: str = "eng") -> PageOcrResult:
        ...


class TesseractEngine(OcrEngine):
    def recognize(self, image: np.ndarray, lang: str = "eng") -> PageOcrResult:
        pil = Image.fromarray(image)
        page_w, page_h = pil.size
        data = pytesseract.image_to_data(
            pil, lang=lang, output_type=pytesseract.Output.DICT
        )

        words: "list[Word]" = []
        lines: "list[list[str]]" = []
        current_line_key = None
        confidences: "list[float]" = []

        for i in range(len(data["text"])):
            text = data["text"][i].strip()
            conf = float(data["conf"][i])
            if not text or conf < 0:
                continue
            line_key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            if line_key != current_line_key:
                current_line_key = line_key
                lines.append([])
            lines[-1].append(text)
            words.append(
                Word(
                    text=text,
                    confidence=conf,
                    x=data["left"][i] / page_w,
                    y=data["top"][i] / page_h,
                    w=data["width"][i] / page_w,
                    h=data["height"][i] / page_h,
                    line_id=len(lines) - 1,
                    seq=len(words),
                )
            )
            confidences.append(conf)

        full_text = "\n".join(" ".join(line) for line in lines)
        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        return PageOcrResult(text=full_text, words=words, mean_confidence=mean_conf)


def get_engine(name: str = "tesseract") -> OcrEngine:
    engines = {"tesseract": TesseractEngine}
    if name not in engines:
        raise ValueError(f"Unknown OCR engine: {name}")
    return engines[name]()
