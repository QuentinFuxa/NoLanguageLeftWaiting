import inspect
import logging
import os
import time

import huggingface_hub
import torch
from dataclasses import dataclass, field
from transformers import AutoModelForSeq2SeqLM
try:
    from transformers import NllbTokenizerFast as NllbTokenizer
except ImportError:
    from transformers import AutoTokenizer as NllbTokenizer
from transformers.cache_utils import EncoderDecoderCache, DynamicCache
from typing import Tuple, Optional, Dict, Union
from nllw.timed_text import TimedText
from nllw.languages import convert_to_nllb_code

try:
    import ctranslate2
    CTRANSLATE2_AVAILABLE = True
except ImportError:
    CTRANSLATE2_AVAILABLE = False
    ctranslate2 = None

logger = logging.getLogger(__name__)

PUNCTUATION_MARKS = {'.', '!', '?', '。', '！', '？'}
# '.', '!' and '?' end a sentence only before whitespace or at the end of the text ("3.5" is one word).
_ASCII_SENTENCE_END = {'.', '!', '?'}
_EDGE_PUNCTUATION = ''.join(PUNCTUATION_MARKS) + ',;:、，；：…'
# Scripts written without spaces between words: source length is counted in characters.
SPACELESS_SCRIPTS = {'Jpan', 'Hans', 'Hant', 'Thai', 'Khmr', 'Laoo', 'Mymr', 'Tibt'}
MIN_SOURCE_WORDS = 3
MIN_SOURCE_CHARS_SPACELESS = 4
# Source text that never reaches a sentence end is committed as a whole past this size.
MAX_SOURCE_TOKENS = 160
_WORD_START = '\u2581'
_CLOSING_PUNCTUATION = set('.,;:!?)]}»…%') | {'、', '。', '，', '；', '：', '！', '？'}
_DETACHED_PUNCTUATION = ((' .', '.'), (' ,', ','), (' ?', '?'), (' !', '!'), (" n't", "n't"), (" 'm", "'m"), (" 's", "'s"), (" 've", "'ve"), (" 're", "'re"))


def is_spaceless(nllb_code: Optional[str]) -> bool:
    return bool(nllb_code) and nllb_code[-4:] in SPACELESS_SCRIPTS


def _sentence_end_token_ids(tokenizer) -> frozenset:
    """Ids of every token that is sentence-final punctuation, e.g. both '.' tokens of NLLB."""
    cached = getattr(tokenizer, "_nllw_sentence_end_token_ids", None)
    if cached is None:
        cached = frozenset(
            token_id
            for token, token_id in tokenizer.get_vocab().items()
            if token.replace(_WORD_START, ' ').strip().strip("'\"").strip() in PUNCTUATION_MARKS
        )
        try:
            tokenizer._nllw_sentence_end_token_ids = cached
        except AttributeError:
            pass
    return cached


@dataclass
class TranslationModel:
    translator: Union['ctranslate2.Translator', AutoModelForSeq2SeqLM]
    device: str
    tokenizer: Dict[str, NllbTokenizer] = field(default_factory=dict)
    backend_type: str = 'transformers'
    nllb_size: str = '600M'
    model_name: str = field(default='')

    def get_tokenizer(self, input_lang: str) -> NllbTokenizer:
        if not self.tokenizer.get(input_lang):
            model_name = self.model_name or f"facebook/nllb-200-distilled-{self.nllb_size}"
            self.tokenizer[input_lang] = NllbTokenizer.from_pretrained(
                model_name,
                src_lang=input_lang,
                clean_up_tokenization_spaces=False
            )
        return self.tokenizer[input_lang]


def load_model(src_langs, nllb_backend: str = 'transformers', nllb_size: str = '600M'):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = f"facebook/nllb-200-distilled-{nllb_size}"

    converted_src_langs = []
    for lang in src_langs:
        nllb_code = convert_to_nllb_code(lang)
        if nllb_code is None:
            raise ValueError(f"Unknown language identifier: {lang}")
        converted_src_langs.append(nllb_code)
    
    if nllb_backend == 'ctranslate2':
        if not CTRANSLATE2_AVAILABLE:
            raise ImportError("ctranslate2 is not installed. Install it with: pip install ctranslate2")
        model_basename = f"nllb-200-distilled-{nllb_size}-ctranslate2"
        repo_id = f"entai2965/{model_basename}"
        if os.path.isfile(os.path.join(model_basename, "model.bin")):
            # Earlier versions downloaded into the working directory; reuse that copy.
            local_dir = model_basename
        else:
            local_dir = huggingface_hub.snapshot_download(repo_id)
        translator = ctranslate2.Translator(local_dir, device=device)
    elif nllb_backend == 'transformers':
        translator = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    else:
        raise ValueError(f"Unknown backend: {nllb_backend}. Use 'transformers' or 'ctranslate2'")

    tokenizer = {}
    for src_lang in converted_src_langs:
        if src_lang != 'auto':
            tokenizer[src_lang] = NllbTokenizer.from_pretrained(
                model_name,
                src_lang=src_lang,
                clean_up_tokenization_spaces=False
            )

    return TranslationModel(
        translator=translator,
        tokenizer=tokenizer,
        backend_type=nllb_backend,
        device=device,
        nllb_size=nllb_size,
        model_name=model_name
    )


class TranslationBackend:
    def __init__(
        self,
        source_lang,
        target_lang,
        model_name: str = "facebook/nllb-200-distilled-600M",
        model=None,
        tokenizer=None,
        verbose: bool = False,
        max_kept_sentences: int = 1,
        backend_type: Optional[str] = None,
        ctranslate2_beam_size: int = 1,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.verbose = verbose
        self.max_kept_sentences = max_kept_sentences
        self.ctranslate2_beam_size = ctranslate2_beam_size

        inferred_backend = backend_type
        if inferred_backend is None:
            if CTRANSLATE2_AVAILABLE and isinstance(model, ctranslate2.Translator):
                inferred_backend = "ctranslate2"
            else:
                inferred_backend = "transformers"
        if inferred_backend not in {"transformers", "ctranslate2"}:
            raise ValueError(f"Unsupported backend_type: {inferred_backend}")
        self.backend_type = inferred_backend
        self.using_ctranslate2 = self.backend_type == "ctranslate2"
        self.translator = None

        if self.using_ctranslate2:
            if model is not None:
                self.translator = model
            else:
                if not CTRANSLATE2_AVAILABLE:
                    raise ImportError(
                        "ctranslate2 backend requested but the ctranslate2 package is not installed."
                    )
                self.translator = ctranslate2.Translator(model_name, device=self.device)
            self.model = None
        else:
            if model is not None:
                self.model = model
                if not hasattr(self.model, 'device') or str(self.model.device) != self.device:
                    self.model = self.model.to(self.device)
            else:
                self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = NllbTokenizer.from_pretrained(model_name, src_lang=source_lang)
        
        self.source_lang = source_lang
        self.target_lang = target_lang
        lang_code_to_id = getattr(self.tokenizer, "lang_code_to_id", {}) or {}
        if lang_code_to_id and self.target_lang in lang_code_to_id:
            self.bos_token_id = lang_code_to_id[self.target_lang]
        else:
            self.bos_token_id = self.tokenizer.convert_tokens_to_ids(self.target_lang)

        target_token = self.tokenizer.convert_ids_to_tokens([self.bos_token_id])
        if isinstance(target_token, list):
            target_token = target_token[0]
        if target_token is None:
            target_token = self.target_lang
        self.target_lang_token = target_token
        self.target_prefix_tokens = [self.target_lang_token]

        self.sentence_end_token_ids = _sentence_end_token_ids(self.tokenizer)
        self._spaceless_source = is_spaceless(self.source_lang)
        self._spaceless_target = is_spaceless(self.target_lang)
        self._special_token_ids = set(self.tokenizer.all_special_ids)
        self._decoder_cache_kwarg = None
        # True while the input buffer holds text too short to have been translated.
        self.has_untranslated_input = False

        self.input_buffer = []
        self.previous_tokens = []
        self.stable_prefix_segments = []
        self.stable_prefix_tokens = torch.tensor([], dtype=torch.int64, device=self.device)

    def _trim(self) -> bool:
        x = 5
        # print(f'Before trimming: {len(self.input_buffer)} {len(self.stable_prefix_segments)}')
        self.input_buffer = self.input_buffer[-x-1:]
        self.stable_prefix_segments = self.stable_prefix_segments[-x:]
        # print(f'After trimming: {len(self.input_buffer)} {len(self.stable_prefix_segments)}')
    
    
    def simple_translation(self, text):
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        
        if self.verbose:
            start_time = time.time()
        encoder_outputs = self.model.get_encoder()(**inputs)
        if self.verbose:
            encoding_time = time.time() - start_time
        
        if self.verbose:
            start_time = time.time()
        output = self.generate(
                    encoder_outputs=encoder_outputs,
        )
        if self.verbose:
            decoding_time = time.time() - start_time
            logger.info("Encoding time: %.4fs | Decoding time: %.4fs", encoding_time, decoding_time)
        
        result = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return output, result

    def generate(
        self,
        encoder_outputs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_length: Optional[int] = 200
        
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:    
        with torch.no_grad():
            generated_tokens = self.model.generate(
                encoder_outputs=encoder_outputs,
                attention_mask=attention_mask,
                forced_bos_token_id=self.bos_token_id,
                max_length=max_length,
            )
        return generated_tokens

    def has_sentence_end_token(self, tokens):
        last_sentence_end = -1
        for i in range(len(tokens)):
            if int(tokens[i]) in self.sentence_end_token_ids:
                last_sentence_end = i
        return last_sentence_end

    def _stable_length(self, new_tokens) -> int:
        """How many of the newly produced tokens agree with the previous pass and can be committed."""
        ids = [int(token) for token in new_tokens]
        common_length = 0
        for previous, current in zip(self.previous_tokens, ids):
            if int(previous) != current:
                break
            common_length += 1

        pieces = self.tokenizer.convert_ids_to_tokens(ids)

        def starts_word(index: int) -> bool:
            if index >= len(pieces) or ids[index] in self._special_token_ids:
                return True
            piece = pieces[index]
            # "▁," and "▁." belong to the word before them.
            return piece.startswith(_WORD_START) and len(piece) > 1 and piece[1] not in _CLOSING_PUNCTUATION

        # The end-of-sequence token only closes a finished sentence (see the early cut).
        while common_length > 0 and ids[common_length - 1] in self._special_token_ids:
            common_length -= 1

        # NLLB closes an unfinished source with a period. A sentence end is only committed
        # with its source sentence, never from a partial one.
        for index in range(common_length - 1, -1, -1):
            if ids[index] in self.sentence_end_token_ids and (self._spaceless_target or starts_word(index + 1)):
                common_length = index
                break

        # Commit whole words: each stable piece is decoded on its own and joined by the caller.
        if not self._spaceless_target:
            while common_length > 0 and not starts_word(common_length):
                common_length -= 1
        return common_length

    def _decode(self, tokens, source_text: str = '') -> str:
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        # NLLB sometimes emits punctuation as its own word ("▁."). transformers 4 removed that
        # space on decode; transformers 5 no longer does for this tokenizer.
        for spaced, joined in _DETACHED_PUNCTUATION:
            text = text.replace(spaced, joined)
        return text

    def _decode_sentence_start(self, tokens, source_text: str) -> str:
        text = self._decode(tokens)
        # NLLB opens short sentences with a subtitle-style dialogue dash the source does not have.
        if (text == '-' or text.startswith('- ')) and not source_text.lstrip().startswith(('-', '\u2013', '\u2014')):
            text = text[2:]
        return text

    def compute_common_prefix_tokens(self):
        stable_length = self._stable_length(self.new_produced_tokens)
        return self.new_produced_tokens[:stable_length], self.new_produced_tokens[stable_length:]

    @staticmethod
    def _last_sentence_end(text: str) -> int:
        last = -1
        for i, char in enumerate(text):
            if char not in PUNCTUATION_MARKS:
                continue
            if char in _ASCII_SENTENCE_END and i + 1 < len(text) and not text[i + 1].isspace():
                continue
            last = i
        return last

    def handle_input_sentences(self, buffer_text):
        early_cut = False
        last_punct_pos = self._last_sentence_end(buffer_text)

        if last_punct_pos >= 0:
            text_to_process = buffer_text[:last_punct_pos + 1]
            remaining_text = buffer_text[last_punct_pos + 1:]
            char_count = 0
            for idx, timed_text in enumerate(self.input_buffer):
                char_count += len(timed_text.text)
                if char_count > last_punct_pos:
                    if char_count - len(timed_text.text) <= last_punct_pos:
                        chars_before = last_punct_pos + 1 - (char_count - len(timed_text.text))
                        after_text = timed_text.text[chars_before:]
                        if after_text:
                            self.input_buffer = [TimedText(text=after_text, start=timed_text.start, end=timed_text.end)] + self.input_buffer[idx + 1:]
                        else:
                            self.input_buffer = self.input_buffer[idx + 1:]
                    break

            buffer_text = text_to_process
            early_cut = True
            logger.debug('Early cut. Processing: "%s" | Remaining: "%s"', text_to_process, remaining_text)

        return buffer_text, early_cut

    def _hf_transformers_translate(self, tokenized_inputs):
        device = next(self.model.parameters()).device
        tokenized_inputs = {k: v.to(device) for k, v in tokenized_inputs.items()}
        start_time = time.time()
        with torch.no_grad():
            encoder_outputs = self.model.get_encoder()(**tokenized_inputs)
        encoding_time = time.time() - start_time
        start_time = time.time()
        if len(self.stable_prefix_tokens):
            translation_tokens = self._continue_generation_with_cache(
                encoder_hidden_states=encoder_outputs.last_hidden_state,
            )
        else:
            with torch.no_grad():
                translation_tokens = self.generate(
                    encoder_outputs=encoder_outputs,
                    attention_mask=tokenized_inputs['attention_mask'],
                )
        logger.debug("Encoding time: %.4fs | Decoding time: %.4fs", encoding_time, time.time() - start_time)
        return translation_tokens[0]

    def _source_size(self, text: str) -> int:
        """Length of the source text: characters for scripts without spaces, words otherwise."""
        content = text.strip().strip(_EDGE_PUNCTUATION).strip()
        return len(content) if self._spaceless_source else len(content.split())

    def translate(self, text: Optional[Union[str, TimedText]] = None) -> Tuple[str, str]:
        """Add ``text`` to the source and return ``(newly stable translation, unstable translation)``."""
        if isinstance(text, str):
            self.input_buffer.append(TimedText(text))
        elif isinstance(text, TimedText):
            self.input_buffer.append(text)

        stable_translation, buffer, early_cut = self._translate_once()
        if early_cut and self.input_buffer:
            # Text after the sentence end starts the next sentence: draft it now rather than
            # when the next chunk arrives, which a pause may never deliver.
            next_stable, buffer, _ = self._translate_once()
            stable_translation = self._join(stable_translation, next_stable)
        return stable_translation, buffer

    def flush(self) -> str:
        """Translate source text still waiting for the streaming minimum, e.g. before a reset."""
        if not self.has_untranslated_input:
            return ""
        stable_translation, buffer, _ = self._translate_once(force=True)
        return self._join(stable_translation, buffer)

    def _join(self, *pieces: str) -> str:
        return ('' if self._spaceless_target else ' ').join(piece for piece in pieces if piece)

    def _reset_sentence_state(self) -> None:
        self.stable_prefix_segments = []
        self.stable_prefix_tokens = torch.tensor([], dtype=torch.int64, device=self.device)
        self.previous_tokens = []

    def _translate_once(self, force: bool = False) -> Tuple[str, str, bool]:
        buffer_text = ''.join([token.text for token in self.input_buffer])
        buffer_text, early_cut = self.handle_input_sentences(buffer_text)

        size = self._source_size(buffer_text)
        if early_cut or force:
            minimum = 1  # a complete sentence is translated however short ("Yes.")
        else:
            minimum = MIN_SOURCE_CHARS_SPACELESS if self._spaceless_source else MIN_SOURCE_WORDS
        if size < minimum:
            # Punctuation alone is never sent to the model: NLLB turns a lone "。" into words.
            self.has_untranslated_input = size > 0
            return "", "", early_cut
        self.has_untranslated_input = False

        tokenized_inputs = self.tokenizer(buffer_text, return_tensors="pt")
        input_ids = tokenized_inputs['input_ids'][0]
        if not early_cut and len(input_ids) > MAX_SOURCE_TOKENS:
            logger.debug("No sentence end within %d source tokens: committing the text so far", len(input_ids))
            self.input_buffer = []
            early_cut = True

        if self.using_ctranslate2:
            self.stable_prefix_tokens = [x for seg in self.stable_prefix_segments for x in seg]
        elif self.stable_prefix_segments:
            self.stable_prefix_tokens = torch.cat(self.stable_prefix_segments, dim=0)

        if self.using_ctranslate2:
            translation_tokens = self._translate_with_ctranslate2(input_ids)
        else:
            translation_tokens = self._hf_transformers_translate(tokenized_inputs)

        # Nothing committed yet for this sentence: its first words are the sentence start.
        decode_first = self._decode if len(self.stable_prefix_tokens) else self._decode_sentence_start
        self.new_produced_tokens = translation_tokens[len(self.stable_prefix_tokens):]
        if early_cut:
            stable_translation = decode_first(self.new_produced_tokens, buffer_text)
            self._reset_sentence_state()
            buffer = ''
        else:
            new_stable_tokens, new_buffer = self.compute_common_prefix_tokens()
            self.stable_prefix_segments.append(new_stable_tokens)
            self.previous_tokens = new_buffer
            stable_translation = decode_first(new_stable_tokens, buffer_text)
            buffer = (self._decode if len(new_stable_tokens) else decode_first)(new_buffer, buffer_text)
        logger.debug("stable=%r buffer=%r", stable_translation, buffer)
        return stable_translation, buffer, early_cut

    def _decode_step(self, input_ids, encoder_hidden_states, cache):
        decoder = self.model.model.decoder
        if self._decoder_cache_kwarg is None:
            # transformers 5 renamed the decoder's ``past_key_values`` argument to ``cache``.
            parameters = inspect.signature(decoder.forward).parameters
            self._decoder_cache_kwarg = "cache" if "cache" in parameters else "past_key_values"
        return decoder(
            input_ids=input_ids,
            encoder_hidden_states=encoder_hidden_states,
            use_cache=True,
            return_dict=True,
            **{self._decoder_cache_kwarg: cache},
        )

    def _continue_generation_with_cache(
        self,
        encoder_hidden_states: torch.Tensor,
        max_new_tokens: int = 200
    ) -> torch.Tensor:
        eos_token_id = self.tokenizer.eos_token_id
        
        device = encoder_hidden_states.device
        stable_prefix_tokens = self.stable_prefix_tokens.to(device)

        with torch.no_grad():
            past_key_values = EncoderDecoderCache(
                DynamicCache(),
                DynamicCache()
            )

            decoder_out = self._decode_step(stable_prefix_tokens.unsqueeze(0), encoder_hidden_states, past_key_values)
            past_key_values = decoder_out.past_key_values
            prefix_logits = self.model.lm_head(decoder_out.last_hidden_state)
            next_token_id = torch.argmax(prefix_logits[:, -1, :], dim=-1).unsqueeze(-1)

            generated_tokens = stable_prefix_tokens.unsqueeze(0).clone()

            for _ in range(max_new_tokens):
                if next_token_id.item() == eos_token_id:
                    break

                generated_tokens = torch.cat([generated_tokens, next_token_id], dim=-1)

                decoder_out = self._decode_step(next_token_id, encoder_hidden_states, past_key_values)
                past_key_values = decoder_out.past_key_values
                logits = self.model.lm_head(decoder_out.last_hidden_state)
                next_token_id = torch.argmax(logits[:, -1, :], dim=-1).unsqueeze(-1)

        return generated_tokens

    def _translate_with_ctranslate2(self, input_ids: torch.Tensor) -> torch.Tensor:
        source_tokens = self.tokenizer.convert_ids_to_tokens(input_ids.tolist())
        stable_prefix_tokens = self.tokenizer.convert_ids_to_tokens(self.stable_prefix_tokens)
        results = self.translator.translate_batch(
            [source_tokens],
            target_prefix=[self.target_prefix_tokens + stable_prefix_tokens],
            beam_size=self.ctranslate2_beam_size,
            max_batch_size=1,
        )
        target = results[0].hypotheses[0][1:]
        result_token_ids = self.tokenizer.convert_tokens_to_ids(target)
        return result_token_ids



if __name__ == '__main__':
    import argparse
    from nllw.test_strings import *
    import pandas as pd

    parser = argparse.ArgumentParser(description="Quick translation backend smoke test.")
    parser.add_argument("--backend", choices=["transformers", "ctranslate2"], default="ctranslate2")
    parser.add_argument("--nllb-size", default="600M")
    parser.add_argument("--source-lang", default="fra_Latn")
    parser.add_argument("--target-lang", default="eng_Latn")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--verbose", default="True")
    args = parser.parse_args()

    translation_model = load_model([args.source_lang], nllb_backend=args.backend, nllb_size=args.nllb_size)
    source_lang_nllb = convert_to_nllb_code(args.source_lang) or args.source_lang
    target_lang_nllb = convert_to_nllb_code(args.target_lang) or args.target_lang
    translation_backend = TranslationBackend(
        source_lang=source_lang_nllb,
        target_lang=target_lang_nllb,
        model_name=translation_model.model_name,
        model=translation_model.translator,
        tokenizer=translation_model.get_tokenizer(source_lang_nllb),
        backend_type=translation_model.backend_type,
        verbose=args.verbose,
        ctranslate2_beam_size=args.beam_size
    )

    src_texts = src_2_fr
    l_vals_with_cache = []
    for i in range(0, len(src_texts)):
        truncated_text = src_texts[i]
        print(f'\n\n{i}/{len(src_texts) + 1}: {truncated_text}')
        stable_translation, buffer = translation_backend.translate(truncated_text)
        
        full_output = stable_translation + buffer
        l_vals_with_cache.append({
            "input": truncated_text,
            "stable_translation": stable_translation,
            "stable_prefix_tokens": translation_backend.stable_prefix_tokens,
            "input_word_count": len(truncated_text.split()),
            "stable_word_count": len(stable_translation.split()) if stable_translation else 0,
            "total_output_word_count": len(full_output.split()) if full_output else 0,
            "backend": args.backend
        })
    pd.DataFrame(l_vals_with_cache).to_pickle('export_with_tokens.pkl')