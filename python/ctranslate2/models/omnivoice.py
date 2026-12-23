"""OmniVoice text frontend with native audio-token generation and PCM decoding."""

import json
import math
import re

from pathlib import Path

import numpy as np

from ctranslate2._ext import OmniVoice, StorageView

_NONVERBAL = re.compile(
    r"\[(laughter|sigh|confirmation-en|question-en|question-ah|question-oh|"
    r"question-ei|question-yi|surprise-ah|surprise-oh|surprise-wa|"
    r"surprise-yo|dissatisfaction-hnn)\]"
)


class OmniVoiceTTS:
    """Synthesize speech without a PyTorch inference dependency.

    Duration is explicit in this initial API. Voice cloning accepts already
    encoded reference audio codes; waveform encoding and long-form chunking
    are not yet implemented. The codec stays FP32 with every weight precision.
    """

    def __init__(self, model_path, **kwargs):
        from tokenizers import Tokenizer

        root = Path(model_path)
        self._config = json.loads((root / "config.json").read_text())
        self._tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        kwargs.setdefault("compute_type", "float32")
        self.model = OmniVoice(str(root), **kwargs)
        self.sample_rate = self._config.get("sample_rate", 24000)
        self.frame_rate = self._config.get("frame_rate", 25)

    def prepare_inputs(
        self,
        text,
        duration,
        *,
        language=None,
        instruct=None,
        reference_text=None,
        reference_codes=None,
        denoise=True
    ):
        """Build one conditional sequence using the checkpoint's text tags."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("OmniVoice text must be a non-empty string")
        if not math.isfinite(duration) or duration <= 0 or duration > 30:
            raise ValueError("OmniVoice duration must be in (0, 30] seconds")
        books = self._config.get("num_audio_codebook", 8)
        mask_id = self._config.get("audio_mask_id", 1024)
        target = max(1, int(duration * self.frame_rate))
        if reference_codes is not None and (
            not isinstance(reference_text, str) or not reference_text.strip()
        ):
            raise ValueError("OmniVoice reference text must be a non-empty string")
        if bool(reference_text) != (reference_codes is not None):
            raise ValueError(
                "Voice cloning requires both reference text and reference codes"
            )
        style = "<|denoise|>" if denoise and reference_codes is not None else ""
        style += "<|lang_start|>%s<|lang_end|>" % (language or "None")
        style += "<|instruct_start|>%s<|instruct_end|>" % (instruct or "None")
        combined = (
            reference_text.strip() + " " if reference_text else ""
        ) + text.strip()
        combined = re.sub(r"[\r\n]+", "", combined).replace("（", "(").replace("）", ")")
        combined = re.sub(r"[ \t]+", " ", combined)
        combined = re.sub(
            r"(?<=[\u4e00-\u9fff])\s+|\s+(?=[\u4e00-\u9fff])", "", combined
        )
        wrapped = "<|text_start|>%s<|text_end|>" % combined

        def encode(value):
            return self._tokenizer.encode(value, add_special_tokens=False).ids

        tokens = encode(style)
        last = 0
        for match in _NONVERBAL.finditer(wrapped):
            tokens.extend(encode(wrapped[last : match.start()]))
            tokens.extend(encode(match.group()))
            last = match.end()
        tokens.extend(encode(wrapped[last:]))
        ids = np.repeat(np.array(tokens, dtype=np.int32)[None, :], books, axis=0)
        text_length = ids.shape[-1]
        if reference_codes is not None:
            reference_codes = np.asarray(reference_codes)
            if (
                reference_codes.dtype.kind not in "iu"
                or reference_codes.ndim != 2
                or reference_codes.shape[0] != books
                or reference_codes.shape[1] <= 0
                or np.any(reference_codes < 0)
                or np.any(reference_codes >= mask_id)
            ):
                raise ValueError("Reference codes must contain valid codec IDs [C,T]")
            ids = np.concatenate((ids, reference_codes.astype(np.int32)), axis=1)
        ids = np.concatenate(
            (ids, np.full((books, target), mask_id, dtype=np.int32)), axis=1
        )
        if ids.shape[1] > self._config.get("max_position_embeddings", 40960):
            raise ValueError("OmniVoice request exceeds the model context limit")
        mask = np.zeros(ids.shape[1], dtype=np.int32)
        mask[text_length:] = 1
        return ids, mask, target

    def generate(
        self,
        text,
        duration,
        *,
        language=None,
        instruct=None,
        reference_text=None,
        reference_codes=None,
        denoise=True,
        **generation_options
    ):
        """Return a mono FP32 NumPy waveform at ``sample_rate`` Hz."""
        ids, mask, target = self.prepare_inputs(
            text,
            duration,
            language=language,
            instruct=instruct,
            reference_text=reference_text,
            reference_codes=reference_codes,
            denoise=denoise,
        )
        views = [
            StorageView.from_array(np.ascontiguousarray(x))
            for x in (ids[None], mask[None], np.array([ids.shape[1]], dtype=np.int32))
        ]
        codes = self.model.generate_tokens(*views, [target], **generation_options)[0]
        batched_codes = np.ascontiguousarray(np.asarray(codes)[None])
        waveform = np.array(
            self.model.decode(StorageView.from_array(batched_codes)), copy=True
        )[0, 0]
        if not np.isfinite(waveform).all():
            raise RuntimeError("OmniVoice codec produced non-finite audio")
        return waveform
