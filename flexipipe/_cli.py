# Part of flexipipe core: replaced on every update. For local changes write a backend plugin or use configuration; see https://github.com/ufal/flexipipe/blob/main/AGENTS.md

import argparse
import sys
import json
import os
import re
import shlex
import requests
from datetime import datetime
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Tuple


def _natural_sort_key(s: Any) -> Tuple[Any, ...]:
    """
    Generate a sort key for natural, case-insensitive sorting.
    Converts strings to lowercase and splits into text and numeric parts.
    Returns a tuple that can be safely compared. Uses a consistent structure:
    - Empty/None values return ("",) (string tuple)
    - All tuples start with strings, then alternate string/int
    - This ensures type-safe comparison
    """
    if s is None:
        return ("",)
    if not isinstance(s, str):
        s = str(s)
    if not s:
        return ("",)
    s_lower = s.lower()
    # Split into alternating text and numeric parts
    parts = re.split(r'(\d+)', s_lower)
    result = []
    for part in parts:
        if part.isdigit():
            # Convert to int for proper numeric sorting (2 < 10)
            result.append(int(part))
        elif part:
            result.append(part)
    # If result starts with a number, prepend empty string to ensure consistent structure
    if result and isinstance(result[0], int):
        result.insert(0, "")
    # Ensure we always have at least one element
    return tuple(result) if result else ("",)


def _str_to_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes", "on"}:
        return True
    if lowered in {"false", "0", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected true/false, got '{value}'")

from . import (
    Document,
    apply_nlpform,
    dump_teitok,
    load_teitok,
    save_teitok,
    io_conllu,  # noqa: F401 - registers handlers
)
from .engine import assign_doc_id_from_path
from .check import evaluate_model
from .conllu import conllu_to_document, document_to_conllu, prepare_conllu_with_nlpform
from .language_utils import (
    LANGUAGE_FIELD_ISO,
    LANGUAGE_FIELD_NAME,
    build_model_entry,
    cache_entries_standardized,
    language_matches_entry,
    resolve_language_query,
)
from .language_detector_registry import (
    detect_language_with,
    list_language_detectors,
    get_default_language_detector as _registry_default_lang_detector,
)
from .lexicon import convert_lexicon_to_vocab
from .io_registry import registry as io_registry
from .doc_utils import document_to_json_payload
from .teitok_settings import TeitokSettings
from .backends.flexitag import (
    build_flexitag_options_from_args,
    get_flexitag_model_entries,
    list_flexitag_models,
    resolve_flexitag_model_path,
)
from .backends.udmorph import get_udmorph_model_entries, get_udmorph_model_entry
from .backend_registry import get_backend_choices, get_backend_choices_for_training
from .task_registry import TASK_DEFAULTS, TASK_MANDATORY, TASK_LOOKUP
from .validator import (
    infer_language_from_document,
    infer_language_from_path,
    run_validator_cli,
)

def _get_language_backend_priority() -> List[str]:
    """Get backend priority list for language detection (dynamically discovered)."""
    from .backend_registry import get_backend_choices
    # Maintain a preferred order, but include all discovered backends
    preferred_order = [
        "flexitag",
        "spacy",
        "stanza",
        "classla",
        "transformers",
        "udpipe",
        "udmorph",
        "udpipe1",
        "treetagger",
        "nametag",
    ]
    all_backends = get_backend_choices()
    # Start with preferred order, then add any discovered backends not in the list
    result = [b for b in preferred_order if b in all_backends]
    result.extend([b for b in all_backends if b not in result])
    return result
LANGUAGE_DETECTION_CONFIDENCE_THRESHOLD = 0.80
LANGUAGE_DETECTOR_DEFAULT = _registry_default_lang_detector()
LANGUAGE_DETECTION_MIN_LENGTH = 20
_TRANSFORMERS_MODEL_CACHE: Optional[Dict[str, Dict[str, Any]]] = None


def _load_example_text(example_name: str, language: Optional[str]) -> Optional[str]:
    """Load example text stored under the models directory."""
    if example_name != "udhr" or not language:
        return None
    try:
        from .examples_data import get_example_text
    except ImportError:
        return None
    return get_example_text(language)


def _propagate_sentence_metadata(target: Document, source: Document) -> None:
    """Copy original sentence/document IDs into the tagged document when possible."""
    if not source.sentences or not target.sentences:
        return
    if len(target.sentences) != len(source.sentences):
        return
    if not target.id and source.id:
        target.id = source.id
    for tgt_sent, src_sent in zip(target.sentences, source.sentences):
        candidate_id = (src_sent.id or getattr(src_sent, "source_id", "") or src_sent.sent_id or "").strip()
        if candidate_id and not tgt_sent.id:
            tgt_sent.id = candidate_id
        src_source_id = getattr(src_sent, "source_id", "").strip()
        if src_source_id:
            tgt_sent.source_id = src_source_id
        if src_sent.sent_id:
            tgt_sent.sent_id = src_sent.sent_id


def _propagate_token_ids(target: Document, source: Document) -> None:
    """Copy original token IDs (tokid) into the tagged document when possible.
    
    This is crucial for TEITOK writeback, as the tokid is used to match tokens
    in the XML. Tokens are matched by position and form similarity.
    """
    if not source.sentences or not target.sentences:
        return
    propagated_count = 0

    def _sent_key(sent) -> str:
        return (
            (sent.sent_id or "").strip()
            or getattr(sent, "source_id", "").strip()
            or (sent.id or "").strip()
        )

    source_by_key: dict[str, Any] = {}
    for src_sent in source.sentences:
        key = _sent_key(src_sent)
        if key and key not in source_by_key:
            source_by_key[key] = src_sent

    aligned_pairs: list[tuple[Any, Any]] = []
    used_source_indices: set[int] = set()

    # Prefer key-based alignment to avoid cross-sentence tokid propagation.
    for tgt_sent in target.sentences:
        key = _sent_key(tgt_sent)
        src_sent = source_by_key.get(key) if key else None
        if src_sent is not None:
            aligned_pairs.append((tgt_sent, src_sent))
            try:
                used_source_indices.add(source.sentences.index(src_sent))
            except ValueError:
                pass

    # Fallback positional alignment for sentences without reliable IDs.
    if len(aligned_pairs) < len(target.sentences):
        remaining_targets = [s for s in target.sentences if all(s is not t for t, _ in aligned_pairs)]
        remaining_sources = [s for i, s in enumerate(source.sentences) if i not in used_source_indices]
        for tgt_sent, src_sent in zip(remaining_targets, remaining_sources):
            aligned_pairs.append((tgt_sent, src_sent))

    for tgt_sent, src_sent in aligned_pairs:
        if not src_sent.tokens or not tgt_sent.tokens:
            continue
        
        # Simple 1:1 alignment by position (most backends preserve token order)
        # For most cases, tokens align directly
        min_len = min(len(src_sent.tokens), len(tgt_sent.tokens))
        for i in range(min_len):
            src_tok = src_sent.tokens[i]
            tgt_tok = tgt_sent.tokens[i]
            
            # If source token has a tokid, propagate it only when the target token
            # does not already have one. Backends like UDPipe preserve TokId in
            # response CoNLL-U; overwriting those can corrupt sentence-local mapping.
            if src_tok.tokid:
                # For regular tokens, propagate directly
                if not src_tok.is_mwt and not tgt_tok.is_mwt:
                    if not tgt_tok.tokid:
                        tgt_tok.tokid = src_tok.tokid
                        propagated_count += 1
                # For MWTs, propagate parent tokid and subtoken tokids
                elif src_tok.is_mwt and tgt_tok.is_mwt:
                    if not tgt_tok.tokid:
                        tgt_tok.tokid = src_tok.tokid
                        propagated_count += 1
                    if src_tok.subtokens and tgt_tok.subtokens:
                        for src_sub, tgt_sub in zip(src_tok.subtokens, tgt_tok.subtokens):
                            if src_sub.tokid and not tgt_sub.tokid:
                                tgt_sub.tokid = src_sub.tokid
                                propagated_count += 1


_TEITOK_WRITEBACK_META_KEYS = (
    "_xt_session",
    "_teitok_extracted_nlp",
    "_teitok_nlp_udpipe",
    "_punctuation_split",
    "original_input_path",
    "original_input_xpath",
    "source_path",
    "_teitok_layout_normalized",
    "_teitok_layout_separator",
    "_teitok_layout_block_tags",
    "_teitok_attr_map",
    "_tokenized",
    "_segmented",
)


def _propagate_teitok_writeback_meta(target: Document, source: Document) -> None:
    """Copy TEITOK/xmltokenizer writeback metadata from input doc to tagged doc."""
    for key in _TEITOK_WRITEBACK_META_KEYS:
        if key in source.meta:
            target.meta[key] = source.meta[key]
    if source.meta.get("original_input_path"):
        target.meta["_processed_from_raw_text"] = True


def _detect_performed_tasks(document: Document) -> set[str]:
    tasks = {"segment", "tokenize"}
    has_lemma = False
    has_tag = False
    has_parse = False
    has_norm = False
    has_ner = False
    has_wsd = False

    if getattr(document, "spans", None):
        if document.spans.get("ner"):
            has_ner = True

    for sentence in document.sentences:
        if sentence.entities:
            has_ner = True
        if sentence.corr:
            has_norm = True
        for token in sentence.tokens:
            if token.lemma:
                has_lemma = True
            if token.upos or token.xpos or token.feats:
                has_tag = True
            if (token.head and token.head > 0) or token.deprel or token.deps:
                has_parse = True
            if (
                token.reg
                or token.expan
                or token.mod
                or token.trslit
                or token.ltrslit
                or token.corr
                or token.lex
            ):
                has_norm = True
            if token.misc and token.misc not in {"_"}:
                has_norm = True
            if token.attrs.get("wsd"):
                has_wsd = True
            if token.attrs.get("wsd_confidence"):
                has_wsd = True
            for sub in token.subtokens:
                if sub.lemma:
                    has_lemma = True
                if sub.upos or sub.xpos or sub.feats:
                    has_tag = True
                if (
                    sub.reg
                    or sub.expan
                    or sub.mod
                    or sub.trslit
                    or sub.ltrslit
                    or sub.corr
                    or sub.lex
                ):
                    has_norm = True

    if has_lemma:
        tasks.add("lemmatize")
    if has_tag:
        tasks.add("tag")
    if has_parse:
        tasks.add("parse")
    if has_norm:
        tasks.add("normalize")
    if has_ner:
        tasks.add("ner")
    if has_wsd:
        tasks.add("wsd")
    return tasks


def _augment_tei_output(
    tei_xml: str,
    *,
    note_value: Optional[str],
    change_text: str,
    change_when: str,
    api_notes: Optional[list[tuple[str, str]]] = None,
    pretty_print: bool = False,
    spaceafter_handling: str = "preserve",
    skip_spaceafter_for_breaking_elements: bool = True,
) -> str:
    """Inject notesStmt/revisionDesc metadata into TEI output."""
    import xml.etree.ElementTree as ET

    from .teitok import (
        _element_local_tag,
        _find_teitok_child,
        _tei_namespace_for,
        _tei_qname,
    )

    try:
        root = ET.fromstring(tei_xml)
    except ET.ParseError:
        return tei_xml

    root_ns = _tei_namespace_for(root)
    tei_header = _find_teitok_child(root, "teiHeader", ns=root_ns)
    if tei_header is None:
        tei_header = ET.Element(_tei_qname("teiHeader", root_ns))
        root.insert(0, tei_header)
    header_ns = _tei_namespace_for(tei_header) or root_ns

    notes_stmt = _find_teitok_child(tei_header, "notesStmt", ns=header_ns)
    if notes_stmt is None:
        notes_stmt = ET.SubElement(tei_header, _tei_qname("notesStmt", header_ns))
    
    # Add orgfile note if provided
    if note_value:
        for existing in list(notes_stmt):
            if _element_local_tag(existing.tag) == "note" and existing.get("n") == "orgfile":
                notes_stmt.remove(existing)
        note_elem = ET.SubElement(notes_stmt, _tei_qname("note", header_ns), {"n": "orgfile"})
        note_elem.text = note_value
    
    # Add API response notes if provided
    if api_notes:
        for note_type, note_content in api_notes:
            note_elem = ET.SubElement(
                notes_stmt,
                _tei_qname("note", header_ns),
                {"n": note_type.lower().replace(" ", "-")},
            )
            note_elem.text = note_content

    from .teitok import _add_change_to_tei_header

    _add_change_to_tei_header(root, change_text, change_when)

    # Convert back to string
    updated = ET.tostring(root, encoding="unicode")
    if not updated.startswith("<?xml"):
        updated = '<?xml version="1.0" encoding="UTF-8"?>\n' + updated
    
    # Pretty-print the XML if requested
    if pretty_print:
        from .teitok import pretty_print_teitok_xml
        updated = pretty_print_teitok_xml(
            updated,
            spaceafter_handling=spaceafter_handling,
            skip_spaceafter_for_breaking_elements=skip_spaceafter_for_breaking_elements,
        )
    
    return updated
def _parse_tasks_argument(value: Optional[str]) -> set[str]:
    if not value:
        return set(TASK_DEFAULTS)
    tasks: set[str] = set()
    for raw in re.split(r"[,\s]+", value):
        token = raw.strip().lower()
        if not token:
            continue
        canonical = TASK_LOOKUP.get(token)
        if not canonical:
            raise ValueError(f"Unknown task '{raw}'. Valid tasks: {', '.join(TASK_DEFAULTS)}")
        tasks.add(canonical)
    if not tasks:
        return set(TASK_DEFAULTS)
    return tasks


# Flexitag has no NER/parser pipeline; defaulting to full TASK_DEFAULTS makes TEITOK
# writeback/--test runs look hung. Omit normalize by default — enhanced lexicon
# normalization is expensive; opt in with --tasks ...,normalize or --normalization-style.
_FLEXITAG_DEFAULT_TASKS = {"tokenize", "segment", "tag", "lemmatize"}


def _default_tasks_for_backend(backend: Optional[str]) -> set[str]:
    if (backend or "").lower() == "flexitag":
        return set(_FLEXITAG_DEFAULT_TASKS)
    return set(TASK_DEFAULTS)


def _normalize_format_name(value: Optional[str]) -> Optional[str]:
    if value == "tei":
        return "teitok"
    return value


def _looks_like_transformers_model(model_name: Optional[str]) -> bool:
    entry = _get_transformers_model_entry(model_name)
    if entry:
        return True
    return bool(model_name and "/" in model_name)


def _get_transformers_model_entry(model_name: Optional[str]) -> Optional[Dict[str, Any]]:
    global _TRANSFORMERS_MODEL_CACHE
    if not model_name:
        return None
    if _TRANSFORMERS_MODEL_CACHE is None:
        try:
            from .backends.transformers import get_transformers_model_entries
            _TRANSFORMERS_MODEL_CACHE = get_transformers_model_entries(
                use_cache=True,
                refresh_cache=False,
                verbose=False,
                include_llm=True,
            )
        except Exception:
            _TRANSFORMERS_MODEL_CACHE = {}
    return _TRANSFORMERS_MODEL_CACHE.get(model_name)


def _parse_transformers_context_arg(value: Optional[str]) -> Optional[List[str]]:
    if not value:
        return None
    if isinstance(value, (list, tuple)):
        cleaned = [str(item).strip() for item in value if str(item).strip()]
    else:
        cleaned = [part.strip() for part in str(value).split(",") if part.strip()]
    return cleaned or None




def _merge_ner_entities(primary, ner_doc) -> None:
    from .doc_utils import collect_span_entities_by_sentence

    for idx, sent in enumerate(primary.sentences):
        if idx >= len(ner_doc.sentences):
            break
        ner_sent = ner_doc.sentences[idx]
        existing = {(e.start, e.end, e.label) for e in sent.entities}
        for ent in ner_sent.entities:
            key = (ent.start, ent.end, ent.label)
            if key not in existing:
                sent.entities.append(ent)
                existing.add(key)
    span_entities = collect_span_entities_by_sentence(ner_doc, "ner")
    for idx, sent in enumerate(primary.sentences):
        existing = {(e.start, e.end, e.label) for e in sent.entities}
        if idx in span_entities:
            for ent in span_entities[idx]:
                key = (ent.start, ent.end, ent.label)
                if key not in existing:
                    sent.entities.append(ent)
                    existing.add(key)
    if getattr(ner_doc, "spans", None) and ner_doc.spans.get("ner"):
        primary.spans.setdefault("ner", [])
        primary.spans["ner"].extend(ner_doc.spans["ner"])


def _run_secondary_ner_backend(
    document,
    args,
    primary_backend: str,
    requested_tasks: set,
    *,
    verbose: bool = False,
) -> None:
    if "ner" not in requested_tasks:
        return
    ner_backend = getattr(args, "ner_backend", None)
    if not ner_backend:
        return
    ner_backend = ner_backend.lower()
    if ner_backend == primary_backend:
        return
    if ner_backend != "nametag":
        return

    from .backend_registry import create_backend

    backend_kwargs = _build_nametag_backend_kwargs(args)
    backend_kwargs.setdefault("log_requests", verbose)
    ner = create_backend("nametag", training=False, **backend_kwargs)
    if verbose:
        print("[flexipipe] Running secondary NER backend 'nametag' on pretokenized document", file=sys.stderr)
    ner_result = ner.tag(document, use_raw_text=False, components=["ner"])
    _merge_ner_entities(document, ner_result.document)
    document.meta.setdefault("_backends_used", []).append("nametag")


def _tasks_to_backend_components(tasks: set[str], backend: Optional[str]) -> Optional[List[str]]:
    backend_lower = (backend or "").lower()
    if backend_lower == "flair":
        components: List[str] = []
        if any(task in tasks for task in ("tag", "lemmatize", "parse")):
            components.append("upos")
        if "xpos" in tasks:
            components.append("xpos")
        if "ner" in tasks:
            components.append("ner")
        if "wsd" in tasks:
            components.append("wsd")
        return components or None
    if backend_lower in {"udpipe", "udpipe1"}:
        components: List[str] = []
        if any(task in tasks for task in ("tag", "lemmatize", "parse")):
            components.append("tagger")
        if "parse" in tasks:
            components.append("parser")
        return components
    return None


def _filter_document_by_tasks(document: Document, tasks: set[str]) -> None:
    keep_lemma = "lemmatize" in tasks
    keep_upos = ("tag" in tasks) or ("parse" in tasks)
    keep_xpos = ("tag" in tasks) or ("parse" in tasks) or ("xpos" in tasks)
    keep_parse = "parse" in tasks
    keep_norm = "normalize" in tasks
    keep_ner = "ner" in tasks
    keep_wsd = "wsd" in tasks

    for sentence in document.sentences:
        if not keep_norm:
            sentence.corr = ""
            sentence.attrs.pop("corr", None)
        if not keep_ner:
            # Preserve entities if they exist - backends may create them even if not explicitly requested
            # They will be included in output via dump_teitok's entity handling
            # Only clear if no entities exist (defensive - shouldn't happen if keep_ner logic worked)
            pass  # Don't clear entities - preserve NER from backends
        for token in sentence.tokens:
            if not keep_lemma:
                token.lemma = ""
                token.lemma_confidence = None
                token.attrs.pop("lemma", None)
                for sub in token.subtokens:
                    sub.lemma = ""
                    sub.attrs.pop("lemma", None)
            if not keep_upos:
                token.upos = ""
                token.feats = ""
                token.upos_confidence = None
                token.attrs.pop("upos", None)
                token.attrs.pop("feats", None)
                for sub in token.subtokens:
                    sub.upos = ""
                    sub.feats = ""
                    sub.attrs.pop("upos", None)
                    sub.attrs.pop("feats", None)
            if not keep_xpos:
                token.xpos = ""
                token.xpos_confidence = None
                token.attrs.pop("xpos", None)
                for sub in token.subtokens:
                    sub.xpos = ""
                    sub.attrs.pop("xpos", None)
            if not keep_parse:
                token.head = 0
                token.deprel = ""
                token.deps = ""
                token.deprel_confidence = None
                token.attrs.pop("head", None)
                token.attrs.pop("deprel", None)
                token.attrs.pop("deps", None)
            if not keep_wsd:
                token.attrs.pop("wsd", None)
                token.attrs.pop("wsd_confidence", None)
            if not keep_norm:
                token.reg = None
                token.expan = None
                token.mod = None
                token.trslit = None
                token.ltrslit = None
                token.corr = None
                token.lex = None
                for key in ("reg", "expan", "mod", "trslit", "ltrslit", "corr", "lex"):
                    token.attrs.pop(key, None)
                for sub in token.subtokens:
                    sub.reg = None
                    sub.expan = None
                    sub.mod = None
                    sub.trslit = None
                    sub.ltrslit = None
                    sub.corr = None
                    sub.lex = None
                    for key in ("reg", "expan", "mod", "trslit", "ltrslit", "corr", "lex"):
                        sub.attrs.pop(key, None)
        if not keep_norm:
            sentence.corr = ""
            sentence.attrs.pop("corr", None)
    if not keep_ner and getattr(document, "spans", None):
        document.spans.clear()


def _load_backend_entries(
    backend_type: str,
    args: argparse.Namespace,
    *,
    use_cache: bool,
    refresh_cache: bool,
    verbose: bool = False,
) -> dict:
    """
    Load model entries for a backend using the registry.
    
    This replaces the old if/elif chain with a registry-based approach.
    """
    import inspect

    from .backend_registry import get_backend_info, get_model_entries
    
    backend = backend_type.lower()
    
    # Build kwargs based on backend type
    kwargs = {
        "use_cache": use_cache,
        "refresh_cache": refresh_cache,
        "verbose": verbose,  # Always pass verbose (False or True) to ensure backends respect it
        "include_remote": True,  # Include remote models from registry by default
    }
    
    # Add backend-specific arguments
    # Use unified --endpoint-url for all REST backends
    url = getattr(args, "endpoint_url", None)
    if url:
        kwargs["endpoint_url"] = url
    if backend == "transformers":
        kwargs["include_llm"] = bool(getattr(args, "include_base_models", False))
    
    info = get_backend_info(backend)
    if info and info.get_model_entries:
        sig = inspect.signature(info.get_model_entries)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if accepts_var_kw:
            filtered_kwargs = kwargs
        else:
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    else:
        filtered_kwargs = kwargs

    # Use registry to get model entries
    return get_model_entries(backend, **filtered_kwargs)


def _collect_language_matches(
    entries_by_backend: dict[str, dict],
    query: dict,
    *,
    allow_fuzzy: bool = False,
) -> list[tuple[str, str, dict]]:
    """Collect language matches - fuzzy matching is never used for actual selection."""
    matches: list[tuple[str, str, dict]] = []
    for backend, entries in entries_by_backend.items():
        # Skip if entries is not a dict (e.g., error dict)
        if not isinstance(entries, dict):
            continue
        # Skip if entries is an error dict
        if len(entries) == 1 and "error" in entries:
            continue
        for model_name, entry in entries.items():
            # Skip if entry is not a dict
            if not isinstance(entry, dict):
                continue
            # Skip disabled models
            from .benchmark import is_model_disabled
            if is_model_disabled(backend, model_name):
                continue
            # Never use fuzzy matching for actual model selection
            if language_matches_entry(entry, query, allow_fuzzy=False):
                matches.append((backend, model_name, entry))
    return matches


def _suggest_similar_languages(
    language: str,
    entries_by_backend: dict[str, dict],
    query: dict,
    max_suggestions: int = 3,
) -> list[str]:
    """
    Suggest similar languages using fuzzy matching (for display only, never for actual selection).
    
    Returns a list of suggestion strings like "Xaxay (xxy)".
    """
    from difflib import SequenceMatcher
    from .language_utils import normalize_language_value, LANGUAGE_FIELD_ISO, LANGUAGE_FIELD_NAME
    
    # Never suggest for ISO codes
    if language and len(language.strip()) in {2, 3} and language.strip().isalpha():
        return []
    
    suggestions: list[tuple[float, str, str]] = []  # (score, language_name, iso_code)
    query_normalized = normalize_language_value(language)
    
    # Collect unique language names and ISO codes from all entries
    seen_languages: dict[str, tuple[str, str]] = {}  # normalized_name -> (name, iso)
    
    for backend, entries in entries_by_backend.items():
        if not isinstance(entries, dict) or (len(entries) == 1 and "error" in entries):
            continue
        for model_name, entry in entries.items():
            if not isinstance(entry, dict):
                continue
            lang_name = entry.get(LANGUAGE_FIELD_NAME) or entry.get("language_display") or ""
            lang_iso = entry.get(LANGUAGE_FIELD_ISO) or ""
            
            if not lang_name:
                continue
            
            # Normalize and deduplicate
            normalized = normalize_language_value(lang_name)
            if normalized and normalized not in seen_languages:
                seen_languages[normalized] = (lang_name, lang_iso)
    
    # Calculate fuzzy similarity scores (only for language names, never ISO codes)
    for normalized_name, (name, iso) in seen_languages.items():
        if not normalized_name or not query_normalized:
            continue
        # Skip if this is an exact match (shouldn't happen if we got here, but be safe)
        if normalized_name == query_normalized:
            continue
        
        ratio = SequenceMatcher(None, normalized_name, query_normalized).ratio()
        if ratio >= 0.65:  # Same threshold as fuzzy matching
            suggestions.append((ratio, name, iso))
    
    # Sort by score (highest first) and format
    suggestions.sort(reverse=True, key=lambda x: x[0])
    
    result: list[str] = []
    for score, name, iso in suggestions[:max_suggestions]:
        if iso:
            result.append(f"{name} ({iso})")
        else:
            result.append(name)
    
    return result


def _display_language_filtered_models(language: Optional[str], entries_by_backend: dict[str, dict], output_format: str = "table", sort_by: str = "backend") -> int:
    # Load disabled models check function
    from .benchmark import is_model_disabled
    
    used_fuzzy = False
    # If no language filter, show all models from all backends
    if language is None:
        matches: list[tuple[str, str, dict]] = []
        for backend, entries in entries_by_backend.items():
            # Skip if entries is not a dict (e.g., error dict)
            if not isinstance(entries, dict):
                continue
            # Skip if entries is an error dict
            if len(entries) == 1 and "error" in entries:
                continue
            for model_name, entry in entries.items():
                # Skip if entry is not a dict
                if not isinstance(entry, dict):
                    continue
                # Skip disabled models
                if is_model_disabled(backend, model_name):
                    continue
                matches.append((backend, model_name, entry))
    else:
        query = resolve_language_query(language)
        matches = _collect_language_matches(entries_by_backend, query, allow_fuzzy=False)
        # Filter out disabled models
        matches = [(backend, model, entry) for backend, model, entry in matches if not is_model_disabled(backend, model)]

        if not matches:
            # No exact matches found - suggest similar languages using fuzzy matching (for display only)
            # Build full catalog for suggestions (since entries_by_backend might be filtered/empty)
            try:
                from .model_catalog import build_unified_catalog
                full_catalog = build_unified_catalog(use_cache=True, refresh_cache=False, verbose=False)
                full_entries_by_backend: dict[str, dict] = {}
                for entry in full_catalog.values():
                    backend = entry.get("backend")
                    model = entry.get("model")
                    if backend and model:
                        if backend not in full_entries_by_backend:
                            full_entries_by_backend[backend] = {}
                        full_entries_by_backend[backend][model] = entry
                suggestions = _suggest_similar_languages(language, full_entries_by_backend, query)
            except Exception as e:
                # If catalog fails, try with provided entries_by_backend
                suggestions = _suggest_similar_languages(language, entries_by_backend, query)
            
            if output_format == "json":
                import json
                import sys
                result = {"language": language, "models": []}
                if suggestions:
                    result["suggestions"] = suggestions
                print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
            else:
                print(f"[flexipipe] No models found for language '{language}'.")
                if suggestions:
                    print(f"[flexipipe] Did you mean: {', '.join(suggestions)}?")
            return 0

    # Sort matches based on sort_by option (natural, case-insensitive sorting)
    if sort_by == "backend":
        matches.sort(key=lambda item: (_natural_sort_key(item[0]), _natural_sort_key(item[1])))
    elif sort_by == "model":
        matches.sort(key=lambda item: (_natural_sort_key(item[1]), _natural_sort_key(item[0])))
    elif sort_by == "language":
        matches.sort(key=lambda item: (
            _natural_sort_key(item[2].get(LANGUAGE_FIELD_NAME) or item[2].get("language_display") or ""),
            _natural_sort_key(item[2].get(LANGUAGE_FIELD_ISO) or ""),
            _natural_sort_key(item[0]),
            _natural_sort_key(item[1])
        ))
    elif sort_by == "iso":
        matches.sort(key=lambda item: (
            _natural_sort_key(item[2].get(LANGUAGE_FIELD_ISO) or ""),
            _natural_sort_key(item[2].get(LANGUAGE_FIELD_NAME) or item[2].get("language_display") or ""),
            _natural_sort_key(item[0]),
            _natural_sort_key(item[1])
        ))
    elif sort_by == "status":
        matches.sort(key=lambda item: (
            _natural_sort_key(item[2].get("status") or ""),
            _natural_sort_key(item[0]),
            _natural_sort_key(item[1])
        ))
    else:
        # Default: sort by backend, then model
        matches.sort(key=lambda item: (_natural_sort_key(item[0]), _natural_sort_key(item[1])))
    
    if output_format == "json":
        import json
        from .model_storage import is_model_installed
        from .backend_registry import get_backend_info
        models_data = []
        backends_seen: set[str] = set()
        for backend, model_name, entry in matches:
            backends_seen.add(backend)
            # Check if model is installed (skip REST backends)
            installed = None
            backend_info = get_backend_info(backend)
            is_rest_backend = backend_info and backend_info.is_rest if backend_info else False
            if not is_rest_backend:
                try:
                    installed = is_model_installed(backend, model_name)
                except Exception:
                    # If check fails, leave as None
                    pass
            
            model_info = {
                "backend": backend,
                "model": model_name,
                "language_iso": entry.get(LANGUAGE_FIELD_ISO),
                "language_name": entry.get(LANGUAGE_FIELD_NAME) or entry.get("language_display"),
                "status": entry.get("status"),
                "version": entry.get("version") or entry.get("date") or entry.get("updated"),
                "features": entry.get("features"),
                "description": entry.get("description"),
                "package": entry.get("package"),
            }
            # Add installed status if available
            if installed is not None:
                model_info["installed"] = installed
            # Remove None values
            model_info = {k: v for k, v in model_info.items() if v is not None}
            models_data.append(model_info)
        
        result = {
            "models": models_data,
            "total": len(models_data),
            "backends": sorted(backends_seen),
        }
        if language:
            result["language"] = language
            result["fuzzy_matching"] = used_fuzzy
            # what `process --language X` without --backend/--model would use now (it changes as
            # models are installed or the registry is updated): {"backend", "model"} or null
            result["auto"] = _auto_choice_for_language(language)
        import sys
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return 0
    
    # Table format
    if language:
        print(f"\nModels matching language '{language}':")
    else:
        print(f"\nAll available models:")
    print(f"{'Backend':<10} {'Model':<35} {'ISO':<6} {'Language':<20} {'Installed':<10} {'Details'}")
    print("=" * 130)

    from .model_storage import is_model_installed
    from .backend_registry import get_backend_info
    backends_seen: set[str] = set()
    for backend, model_name, entry in matches:
        backends_seen.add(backend)
        iso = (entry.get(LANGUAGE_FIELD_ISO) or "-")[:6]
        lang_name = entry.get(LANGUAGE_FIELD_NAME) or entry.get("language_display") or "-"
        
        # Check if model is installed (skip REST backends)
        installed_str = "-"
        backend_info = get_backend_info(backend)
        is_rest_backend = backend_info and backend_info.is_rest if backend_info else False
        if not is_rest_backend:
            try:
                installed = is_model_installed(backend, model_name)
                installed_str = "✓ Yes" if installed else "✗ No"
            except Exception:
                # If check fails, leave as "-"
                pass
        
        details_parts: list[str] = []
        
        # Show preferred flag if available
        if entry.get("preferred", False):
            details_parts.append("★ Preferred")
        
        status = entry.get("status")
        source = entry.get("source", "")
        
        # Format status with appropriate source label
        if status:
            details = status.capitalize()
            # For SpaCy and other backends, show source-specific labels instead of version
            if backend == "spacy" and source:
                if source == "local":
                    details += " (locally trained model)"
                elif source == "flexipipe":
                    details += " (flexipipe model)"
                elif source == "community":
                    details += " (community model)"
                elif source == "official":
                    version = entry.get("version") or entry.get("date") or entry.get("updated")
                    if version:
                        details += f" (v{version})"
                    else:
                        details += " (official model)"
                else:
                    version = entry.get("version") or entry.get("date") or entry.get("updated")
                    if version:
                        details += f" ({version})"
            else:
                # For other backends, show version if available
                version = entry.get("version") or entry.get("date") or entry.get("updated")
                if version:
                    details += f" ({version})"
            details_parts.append(details)
        features = entry.get("features")
        if features and features not in details_parts:
            details_parts.append(features)
        description = entry.get("description")
        if description and description not in details_parts:
            details_parts.append(description)
        package = entry.get("package")
        if package:
            details_parts.append(f"package={package}")
        details_str = "; ".join(details_parts) if details_parts else ""
        print(f"{backend:<10} {model_name:<35} {iso:<6} {lang_name:<20} {installed_str:<10} {details_str}")

    if used_fuzzy:
        print("\nNote: matches were found using fuzzy language matching.")
    print(f"\nTotal: {len(matches)} model(s) across {len(backends_seen)} backend(s)")
    
    # Calculate and display disk space used (only for the filtered models)
    try:
        from .model_storage import get_flexipipe_models_dir, get_backend_models_dir
        from .backend_registry import get_backend_info
        models_dir = get_flexipipe_models_dir(create=False)
        if models_dir.exists() and matches:
            total_size = 0
            models_counted = 0
            try:
                # Use cached model sizes from catalog if available, otherwise calculate
                for backend, model_name, entry in matches:
                    # Skip REST backends - they don't have local files
                    backend_info = get_backend_info(backend)
                    is_rest_backend = backend_info and backend_info.is_rest if backend_info else False
                    if is_rest_backend:
                        continue
                    
                    # Try to get cached size from entry first
                    model_size_bytes = entry.get("model_size_bytes")
                    if model_size_bytes is not None:
                        total_size += model_size_bytes
                        models_counted += 1
                        continue
                    
                    # Fallback: calculate size if not cached
                    backend_dir = get_backend_models_dir(backend, create=False)
                    if not backend_dir or not backend_dir.exists():
                        continue
                    
                    # Look for the model in the backend directory
                    model_path = backend_dir / model_name
                    if model_path.exists():
                        models_counted += 1
                        if model_path.is_file():
                            try:
                                size = model_path.stat().st_size
                                total_size += size
                            except (OSError, PermissionError):
                                pass
                        elif model_path.is_dir():
                            # Sum all files in the directory
                            try:
                                size = 0
                                for file_path in model_path.rglob("*"):
                                    if file_path.is_file():
                                        try:
                                            size += file_path.stat().st_size
                                        except (OSError, PermissionError):
                                            pass
                                total_size += size
                            except (OSError, PermissionError):
                                pass
            except (OSError, PermissionError):
                # If we can't access directories, skip disk space calculation
                pass
            else:
                if models_counted > 0:
                    # Convert to GB and format
                    size_gb = total_size / (1024 ** 3)
                    print(f"Disk space used: {size_gb:.2f} GB for {models_counted} model(s) shown above")
    except Exception:
        # If anything fails, just skip the disk space display
        pass
    
    return 0


def _auto_choice_for_language(language: str) -> Optional[dict]:
    """The backend/model `process` would pick for `language` with neither --backend nor --model
    (_auto_select_model_for_language, without settings.xml preferences), or None."""
    probe = argparse.Namespace(
        language=language, model=None, backend=None, params=None,
        _backend_explicit=False, verbose=False, debug=False, refresh_cache=False,
    )
    try:
        backend = _auto_select_model_for_language(probe, None)
    except Exception:
        return None
    if backend and getattr(probe, "model", None):
        return {"backend": backend, "model": probe.model}
    return None


def _auto_select_model_for_language(
    args: argparse.Namespace,
    backend_type: Optional[str],
    *,
    exclude_backends: Optional[Collection[str]] = None,
) -> Optional[str]:
    backend_locked = bool(getattr(args, "_backend_explicit", False))
    excluded = {name.lower() for name in (exclude_backends or [])}
    language = getattr(args, "language", None)
    if not language:
        return backend_type
    # If both backend and model are already set (e.g., from settings.xml), don't override
    if getattr(args, "model", None) and backend_type and backend_locked:
        return backend_type
    if getattr(args, "model", None):
        return backend_type
    if getattr(args, "params", None) and (not backend_type or backend_type.lower() == "flexitag"):
        return backend_type
    if backend_type and backend_type.lower() == "spacy" and backend_locked:
        return backend_type
    # If backend is locked but no model found yet, only search in that backend
    if backend_locked and backend_type:
        # Don't search other backends, but we still need to find a model for the locked backend
        pass

    requested_backend = None
    if backend_type:
        lowered = backend_type.lower()
        if lowered not in excluded:
            requested_backend = lowered

    search_order: list[str] = []
    if requested_backend:
        search_order.append(requested_backend)
    if backend_locked:
        remaining: list[str] = []
    else:
        backend_priority = _get_language_backend_priority()
        remaining = [b for b in backend_priority if b not in search_order and b not in excluded]
    combined_order = search_order + remaining
    
    # If backend is locked and we have a model, skip all the registry fetching
    if backend_locked and backend_type and getattr(args, "model", None):
        return backend_type

    def _load_backend_entries_for_order(
        order: Collection[str],
        *,
        refresh: bool,
    ) -> dict[str, dict]:
        entries_map: dict[str, dict] = {}
        for backend in order:
            if refresh and (getattr(args, "verbose", False) or getattr(args, "debug", False)):
                print(f"[flexipipe] Fetching model registry for backend '{backend}' (network request)...")
            try:
                entries_map[backend] = _load_backend_entries(
                    backend,
                    args,
                    use_cache=not refresh,
                    refresh_cache=refresh,
                    verbose=False,
                )
            except Exception as exc:
                entries_map.setdefault(backend, {})
                if refresh and (getattr(args, "verbose", False) or getattr(args, "debug", False)):
                    print(f"[flexipipe] Warning: could not refresh model registry for backend '{backend}': {exc}")
        return entries_map

    def ensure_entries(order: list[str], refresh: bool) -> dict[str, dict]:
        # If backend is locked and we only have one backend in order, only fetch for that one
        if backend_locked and len(order) == 1:
            backend = order[0]
            entries_map: dict[str, dict] = {}
            # Try unified catalog first
            try:
                from .model_catalog import build_unified_catalog
                catalog = build_unified_catalog(
                    use_cache=not refresh,
                    refresh_cache=refresh,
                    verbose=False,
                )
                for entry in catalog.values():
                    if entry.get("backend") == backend:
                        model_name = entry.get("model")
                        if model_name:
                            entries_map.setdefault(backend, {})
                            entries_map[backend][model_name] = entry
            except Exception:
                pass
            
            # Only fetch for this specific backend if needed
            if backend not in entries_map or not entries_map.get(backend):
                entries_map.update(_load_backend_entries_for_order([backend], refresh=refresh))
                if not entries_map.get(backend):
                    entries_map.update(_load_backend_entries_for_order([backend], refresh=True))
            else:
                entries_map.setdefault(backend, {})
            return entries_map
        
        # Original logic for multiple backends
        entries_map: dict[str, dict] = {}
        # Try unified catalog first
        try:
            from .model_catalog import build_unified_catalog

            catalog = build_unified_catalog(
                use_cache=not refresh,
                refresh_cache=refresh,
                verbose=False,
            )
            for entry in catalog.values():
                backend = entry.get("backend")
                if not backend or backend not in order:
                    continue
                entries_map.setdefault(backend, {})
                model_name = entry.get("model")
                if model_name:
                    entries_map[backend][model_name] = entry
        except Exception:
            pass

        missing_backends = [backend for backend in order if backend not in entries_map]
        if missing_backends:
            entries_map.update(_load_backend_entries_for_order(missing_backends, refresh=refresh))

        # Ensure all keys exist even if empty
        for backend in order:
            entries_map.setdefault(backend, {})

        empty_backends = [backend for backend in order if not entries_map.get(backend)]
        if empty_backends:
            refreshed = _load_backend_entries_for_order(empty_backends, refresh=True)
            for backend in empty_backends:
                if refreshed.get(backend):
                    entries_map[backend] = refreshed[backend]
        return entries_map

    query = resolve_language_query(language)
    
    # Check if language is a valid ISO code (2 or 3 letters) - if so, only use exact matching
    # This prevents fuzzy matching from incorrectly matching ISO codes to unrelated languages
    is_iso_code = language and len(language.strip()) in {2, 3} and language.strip().isalpha()
    # Disable fuzzy matching: only accept exact/normalized matches (including aliases from language mapping)
    use_fuzzy = False
    
    # Track backend unavailable status for error reporting
    backend_unavailable_status = None

    def pick_best(entries_map: dict[str, dict], allow_fuzzy: bool) -> Optional[tuple[str, dict]]:
        # Never use fuzzy matching for actual model selection
        # (allow_fuzzy parameter is kept for API compatibility but ignored)
        allow_fuzzy = False
        
        # If language is an ISO code, only match on ISO codes (not language names)
        # This prevents matching through normalized names which can cause incorrect matches
        if is_iso_code:
            from .language_mapping import get_language_metadata
            lang_lower = language.strip().lower()
            matches = []
            for backend, entries in entries_map.items():
                if not isinstance(entries, dict) or (len(entries) == 1 and "error" in entries):
                    continue
                for model_name, entry in entries.items():
                    if not isinstance(entry, dict):
                        continue
                    from .benchmark import is_model_disabled
                    if is_model_disabled(backend, model_name):
                        continue
                    # Normalize the entry's language_iso using language mapping
                    # This handles aliases like "old_ch" -> "cu"
                    entry_iso_raw = (entry.get(LANGUAGE_FIELD_ISO) or "").lower()
                    
                    # Check model name to correct incorrect registry data
                    # If model name clearly indicates a different language, use that instead
                    model_name_lower = (model_name or "").lower()
                    corrected_iso = entry_iso_raw
                    
                    # Language indicators from model names
                    name_to_iso = {
                        "old_church": "cu",
                        "old_church_slavonic": "cu",
                        "old_east_slavic": "orv",
                        "birchbark": "orv",
                        "rnc": "orv",
                        "ruthenian": "orv",
                        "torot": "orv",
                    }
                    
                    for name_indicator, correct_iso in name_to_iso.items():
                        if name_indicator in model_name_lower:
                            corrected_iso = correct_iso
                            break
                    
                    # Normalize the (possibly corrected) ISO code
                    entry_metadata = get_language_metadata(corrected_iso) if corrected_iso else {}
                    # Get the normalized ISO-1 code (or ISO-3 if no ISO-1)
                    normalized_entry_iso = (entry_metadata.get("iso_639_1") or entry_metadata.get("iso_639_3") or corrected_iso).lower()
                    
                    # Check if normalized ISO codes match (exact match)
                    if normalized_entry_iso == lang_lower:
                        matches.append((backend, model_name, entry))
                    # Also check if both codes normalize to the same language (handles swh vs swa)
                    elif corrected_iso and lang_lower:
                        from .language_mapping import normalize_language_code
                        entry_iso1, entry_iso2, entry_iso3 = normalize_language_code(corrected_iso)
                        entry_normalized = {entry_iso1, entry_iso2, entry_iso3} - {None}
                        lang_iso1, lang_iso2, lang_iso3 = normalize_language_code(lang_lower)
                        lang_normalized = {lang_iso1, lang_iso2, lang_iso3} - {None}
                        # If they share any normalized ISO code, they're the same language
                        if entry_normalized & lang_normalized:
                            matches.append((backend, model_name, entry))
        else:
            # Never use fuzzy matching for actual model selection
            matches = _collect_language_matches(entries_map, query, allow_fuzzy=False)
        if not matches:
            return None
        
        # If language is an ISO code, apply model name check to filter out incorrect registry data
        # (e.g., OCS models incorrectly marked as "es" in the registry)
        if is_iso_code:
            lang_lower = language.strip().lower()
            # Language indicators to check model names for conflicting languages
            language_indicators = {
                "es": ["spanish", "espanol", "español"],
                "en": ["english"],
                "de": ["german", "deutsch"],
                "fr": ["french", "francais", "français"],
                "it": ["italian", "italiano"],
                "pt": ["portuguese", "portugues"],
                "ru": ["russian", "russkij"],
                "cs": ["czech", "cesky"],
                "pl": ["polish", "polski"],
                "sl": ["slovenian", "slovene"],
                "bg": ["bulgarian"],
                "hr": ["croatian"],
                "sr": ["serbian"],
                "uk": ["ukrainian"],
                "cu": ["church", "slavonic", "old_church", "old_east_slavic", "birchbark", "rnc", "ruthenian", "torot"],  # Old Church Slavonic and Old East Slavic
            }
            filtered_matches = []
            rejected_count = 0
            for backend, model_name, entry in matches:
                # Check model name for conflicting language indicators
                # This catches cases where the registry has incorrect language_iso but the model name is correct
                model_name_lower = (model_name or "").lower()
                has_conflicting_indicator = False
                if lang_lower in language_indicators:
                    for other_lang, other_indicators in language_indicators.items():
                        if other_lang != lang_lower:
                            for indicator in other_indicators:
                                if indicator in model_name_lower:
                                    # Model name indicates a different language - reject it
                                    has_conflicting_indicator = True
                                    rejected_count += 1
                                    if getattr(args, "verbose", False) or getattr(args, "debug", False):
                                        entry_iso = (entry.get(LANGUAGE_FIELD_ISO) or "").lower()
                                        print(f"[flexipipe] DEBUG: Rejecting model '{model_name}' (backend: {backend}) - model name contains '{indicator}' indicating language '{other_lang}', but registry has language_iso='{entry_iso}' (incorrect registry data)", file=sys.stderr)
                                    break
                            if has_conflicting_indicator:
                                break
                if not has_conflicting_indicator:
                    filtered_matches.append((backend, model_name, entry))
            matches = filtered_matches
            if not matches:
                if getattr(args, "verbose", False) or getattr(args, "debug", False):
                    print(f"[flexipipe] No models found with exact ISO code match for language '{language}' (rejected {rejected_count} non-matching models)", file=sys.stderr)
                return None
            elif getattr(args, "verbose", False) or getattr(args, "debug", False):
                print(f"[flexipipe] DEBUG: Found {len(matches)} models with exact ISO code '{lang_lower}' (rejected {rejected_count} non-matching models)", file=sys.stderr)
        
        def sort_key(item: tuple[str, str, dict]):
            backend, model_name, entry = item
            model_name_lower = (model_name or "").lower()
            # Check backend availability first - unavailable backends should be sorted last
            from .backend_registry import is_backend_available
            backend_available = is_backend_available(backend)
            # Also check spacy model availability
            spacy_available = True
            if backend == "spacy" and not backend_locked:
                spacy_available = _spacy_model_available(model_name)
            availability_score = 0 if (backend_available and spacy_available) else 1
            
            # Use preferred flag if available, but ignore stale/unsafe ATIS preference.
            # Also softly prefer EWT for general English UDPipe auto-selection.
            is_udpipe_atis = backend == "udpipe" and "-atis-" in model_name_lower
            is_udpipe_en_ewt = (
                backend == "udpipe"
                and (language or "").strip().lower() == "en"
                and "-ewt-" in model_name_lower
            )
            effective_preferred = bool(entry.get("preferred", False)) and not is_udpipe_atis
            preferred_score = 0 if effective_preferred else 1
            domain_penalty = 1 if is_udpipe_atis else 0
            ewt_bonus = -1 if is_udpipe_en_ewt else 0
            status = (entry.get("status") or "").lower()
            installed_score = 0 if status == "installed" else 1
            backend_score = backend_rank.get(backend, len(combined_order))
            # Sort by: availability, preferred, EWT bonus (en/udpipe), domain penalty, installed, backend rank, model
            return (availability_score, preferred_score, ewt_bonus, domain_penalty, installed_score, backend_score, model_name)

        matches.sort(key=sort_key)
        if getattr(args, "debug", False) and matches:
            from .backend_registry import is_backend_available
            print(f"[flexipipe] DEBUG: Sorted {len(matches)} matching models (showing first 10):", file=sys.stderr)
            for idx, (b, m, e) in enumerate(matches[:10]):
                backend_avail = is_backend_available(b)
                spacy_avail = True
                if b == "spacy" and not backend_locked:
                    spacy_avail = _spacy_model_available(m)
                avail_str = "available" if (backend_avail and spacy_avail) else "UNAVAILABLE"
                print(f"[flexipipe] DEBUG:   {idx+1}. {b}/{m}: {avail_str}, preferred={e.get('preferred', False)}, status={e.get('status', 'unknown')}", file=sys.stderr)
        
        # If language is an ISO code, also check model names for language indicators
        # This catches cases where the registry has incorrect language_iso but the model name is correct
        language_indicators = None
        if is_iso_code:
            lang_lower = language.strip().lower()
            language_indicators = {
                "es": ["spanish", "espanol", "español"],
                "en": ["english"],
                "de": ["german", "deutsch"],
                "fr": ["french", "francais", "français"],
                "it": ["italian", "italiano"],
                "pt": ["portuguese", "portugues"],
                "ru": ["russian", "russkij"],
                "cs": ["czech", "cesky"],
                "pl": ["polish", "polski"],
                "sl": ["slovenian", "slovene"],
                "bg": ["bulgarian"],
                "hr": ["croatian"],
                "sr": ["serbian"],
                "uk": ["ukrainian"],
                "cu": ["church", "slavonic", "old_church", "old_east_slavic", "birchbark", "rnc", "ruthenian", "torot"],  # Old Church Slavonic and Old East Slavic
            }
        
        nonlocal backend_unavailable_status
        for backend, model_name, entry in matches:
            # If backend is locked, only check the requested backend (skip availability check for others)
            if backend_locked and requested_backend and backend != requested_backend:
                if getattr(args, "debug", False):
                    print(f"[flexipipe] DEBUG: Skipping {backend}/{model_name} - backend locked to {requested_backend}", file=sys.stderr)
                continue
            # Skip backends that aren't available (missing required modules)
            from .backend_registry import is_backend_available, get_backend_status
            backend_status = get_backend_status(backend)
            if not backend_status.get("available", False):
                backend_unavailable_status = backend_status
                if getattr(args, "verbose", False) or getattr(args, "debug", False):
                    hint = backend_status.get("install_hint") or ""
                    msg = f"[flexipipe] Skipping backend '{backend}' (required module not available)"
                    if hint:
                        msg += f" - install hint: {hint}"
                    print(msg, file=sys.stderr)
                if getattr(args, "debug", False):
                    print(f"[flexipipe] DEBUG: Skipping {backend}/{model_name} - backend not available", file=sys.stderr)
                continue
            # Skip spacy if model isn't available (unless backend is locked)
            if backend == "spacy" and not backend_locked and not _spacy_model_available(model_name):
                if getattr(args, "debug", False):
                    print(f"[flexipipe] DEBUG: Skipping {backend}/{model_name} - spacy model not available", file=sys.stderr)
                continue
            
            # Check model name for language indicators if we have an ISO code
            skip_model = False
            if is_iso_code and language_indicators and lang_lower in language_indicators:
                model_name_lower = (model_name or "").lower()
                expected_indicators = language_indicators[lang_lower]
                # Check if model name contains indicators for other languages (especially conflicting ones)
                for other_lang, other_indicators in language_indicators.items():
                    if other_lang != lang_lower:
                        for indicator in other_indicators:
                            if indicator in model_name_lower:
                                # This model is for a different language - skip it and try next
                                if getattr(args, "verbose", False) or getattr(args, "debug", False):
                                    print(f"[flexipipe] Skipping model '{model_name}' - model name contains '{indicator}' indicating language '{other_lang}', but requested '{lang_lower}'", file=sys.stderr)
                                skip_model = True
                                break
                        if skip_model:
                            break
            if skip_model:
                continue  # Skip to next model
            
            if getattr(args, "debug", False):
                print(f"[flexipipe] DEBUG: Selected {backend}/{model_name} from {len(matches)} candidates", file=sys.stderr)
            return backend, entry
        if getattr(args, "debug", False) and matches:
            print(f"[flexipipe] DEBUG: All {len(matches)} matching models were skipped (backend availability or other checks)", file=sys.stderr)
        return None

    backend_rank = {name: idx for idx, name in enumerate(combined_order)}

    # First try requested backend (if any)
    primary_entries = ensure_entries(search_order, refresh=getattr(args, "refresh_cache", False))
    # Never use fuzzy matching for actual model selection
    selection = pick_best(primary_entries, allow_fuzzy=False)

    # If nothing found, try remaining backends
    if not selection and remaining:
        secondary_entries = ensure_entries(remaining, refresh=getattr(args, "refresh_cache", False))
        # Never use fuzzy matching for actual model selection
        selection = pick_best(secondary_entries, allow_fuzzy=False)

    if not selection:
        if backend_locked and requested_backend:
            # If the locked backend was unavailable, surface that instead of a generic “no models”
            if backend_unavailable_status:
                install_hint = backend_unavailable_status.get("install_hint") or ""
                status = backend_unavailable_status.get("status") or "unavailable"
                msg = f"[flexipipe] Backend '{requested_backend}' is not available (status={status})."
                if install_hint:
                    msg += f" Install hint: {install_hint}"
                print(msg, file=sys.stderr)
            return backend_type
        # Only emit the “no models” notice in verbose/debug, and make it clear it’s after search.
        if getattr(args, "verbose", False) or getattr(args, "debug", False):
            all_entries = {}
            for backend in combined_order:
                if backend not in excluded:
                    entries = ensure_entries([backend], refresh=getattr(args, "refresh_cache", False))
                    if entries.get(backend):
                        all_entries.update(entries)
            if all_entries:
                print(f"[flexipipe] DEBUG: Available models in registry after search:", file=sys.stderr)
                for backend, entries in all_entries.items():
                    for model_name, entry in entries.items():
                        entry_iso = (entry.get(LANGUAGE_FIELD_ISO) or "").lower()
                        entry_name = entry.get(LANGUAGE_FIELD_NAME) or ""
                        if is_iso_code and entry_iso == (language or "").strip().lower():
                            print(f"[flexipipe] DEBUG:   {backend}/{model_name}: language_iso='{entry_iso}', language_name='{entry_name}' (MATCHES)", file=sys.stderr)
                        elif is_iso_code and getattr(args, "debug", False):
                            print(f"[flexipipe] DEBUG:   {backend}/{model_name}: language_iso='{entry_iso}', language_name='{entry_name}'", file=sys.stderr)
            print(f"[flexipipe] No available models found for language '{language}' after full search.", file=sys.stderr)
        return backend_type

    chosen_backend, entry = selection
    chosen_model = entry.get("model")
    if not chosen_model:
        return backend_type
    if backend_locked and requested_backend and chosen_backend != requested_backend:
            return backend_type

    # Persist the selected backend/model onto args so downstream logic knows a model was found.
    args.backend = chosen_backend
    args.model = chosen_model

    # Final verification: if language is an ISO code, ensure the selected model has that exact ISO code
    # This is a safety check in case the filter above didn't catch something
    if is_iso_code:
        entry_iso = (entry.get(LANGUAGE_FIELD_ISO) or "").lower()
        lang_lower = language.strip().lower()
        
        # Also check model name - if it contains language indicators that don't match, reject it
        # This catches cases where the registry has incorrect language_iso but the model name is correct
        model_name_lower = (chosen_model or "").lower()
        # Common language indicators in model names that should match
        language_indicators = {
            "es": ["spanish", "espanol", "español"],
            "en": ["english"],
            "de": ["german", "deutsch"],
            "fr": ["french", "francais", "français"],
            "it": ["italian", "italiano"],
            "pt": ["portuguese", "portugues"],
            "ru": ["russian", "russkij"],
            "cs": ["czech", "cesky"],
            "pl": ["polish", "polski"],
            "sl": ["slovenian", "slovene"],
            "bg": ["bulgarian"],
            "hr": ["croatian"],
            "sr": ["serbian"],
            "uk": ["ukrainian"],
            "cu": ["church", "slavonic", "old_church", "old_east_slavic", "birchbark", "rnc", "ruthenian", "torot"],  # Old Church Slavonic and Old East Slavic
        }
        
        # Check if model name contains indicators for a different language
        if lang_lower in language_indicators:
            expected_indicators = language_indicators[lang_lower]
            # Check if model name contains indicators for other languages (especially conflicting ones)
            for other_lang, other_indicators in language_indicators.items():
                if other_lang != lang_lower:
                    for indicator in other_indicators:
                        if indicator in model_name_lower:
                            # This model is for a different language - reject it
                            if getattr(args, "verbose", False) or getattr(args, "debug", False):
                                print(f"[flexipipe] Rejecting selected model '{chosen_model}' - model name contains '{indicator}' indicating language '{other_lang}', but requested '{lang_lower}'", file=sys.stderr)
                            print(f"[flexipipe] No available models found for language '{language}' (exact ISO code match required).", file=sys.stderr)
                            return backend_type
        
        # Check if ISO codes match (exact or normalized)
        if entry_iso != lang_lower:
            # Check if both codes normalize to the same language (handles swh vs swa)
            from .language_mapping import normalize_language_code
            entry_iso1, entry_iso2, entry_iso3 = normalize_language_code(entry_iso) if entry_iso else (None, None, None)
            entry_normalized = {entry_iso1, entry_iso2, entry_iso3} - {None}
            lang_iso1, lang_iso2, lang_iso3 = normalize_language_code(lang_lower) if lang_lower else (None, None, None)
            lang_normalized = {lang_iso1, lang_iso2, lang_iso3} - {None}
            # If they share any normalized ISO code, they're the same language
            if not (entry_normalized & lang_normalized):
                if getattr(args, "verbose", False) or getattr(args, "debug", False):
                    print(f"[flexipipe] Rejecting selected model '{chosen_model}' - language_iso mismatch: entry has '{entry_iso}', requested '{lang_lower}'", file=sys.stderr)
                print(f"[flexipipe] No available models found for language '{language}' (exact ISO code match required).", file=sys.stderr)
                return backend_type

    # Prefer ISO code over language name (language names may include incorrect treebank names like "English (EWT)")
    entry_language = (
        entry.get("language_iso")
        or entry.get("language_name")
        or language
    )
    # For display, use ISO code if available, otherwise use language name
    display_language = entry.get("language_iso") or entry_language

    def _log_selection(selected_backend: str, selected_model: Optional[str]) -> None:
        if not getattr(args, "verbose", False):
            return
        message = f"[flexipipe] Auto-selected backend '{selected_backend}'"
        if selected_model:
            message += f" model '{selected_model}'"
        message += f" for language '{display_language}'."
        print(message)

    if chosen_backend == "spacy":
        if backend_type is None or chosen_backend != backend_type.lower():
            setattr(args, "backend", chosen_backend)
            backend_type = chosen_backend
        _log_selection(chosen_backend, entry.get("model"))
        return backend_type

    setattr(args, "model", chosen_model)
    if backend_type is None or chosen_backend != backend_type.lower():
        setattr(args, "backend", chosen_backend)
        backend_type = chosen_backend
    
    _log_selection(chosen_backend, chosen_model)
    return backend_type


def _load_debug_accuracy_module():
    try:
        from .scripts import debug_accuracy
        return debug_accuracy
    except ModuleNotFoundError as exc:
        if exc.name == "tabulate":
            raise SystemExit(
                "[flexipipe] The debug-accuracy command requires the optional 'tabulate' package.\n"
                "Install it with `pip install tabulate` and rerun the command."
            ) from exc
        raise


from .tag_mapping import build_tag_mapping_from_paths
from .train import train_ud_treebank


def detect_input_format(path: str) -> str:
    """Heuristically determine the input format."""
    # Don't handle stdin here - caller should handle it
    if path == "-":
        raise ValueError("detect_input_format cannot handle stdin directly - use run_tag with auto format detection")
    
    try:
        from .file_utils import read_text_file
        from pathlib import Path
        # Read a sample for format detection (first 4096 chars)
        full_text = read_text_file(Path(path))
        sample = full_text[:4096]
    except OSError as exc:
        raise SystemExit(f"Failed to read input file '{path}': {exc}") from exc

    stripped = sample.lstrip()
    if "<tok" in sample or "<TEI" in sample or stripped.startswith("<TEI"):
        return "teitok"

    for line in sample.splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue
        if stripped_line.startswith("#"):
            if stripped_line.startswith("# text") or stripped_line.startswith("# sent_id") or stripped_line.startswith("# newdoc"):
                return "conllu"
            continue
        if "\t" in stripped_line and len(stripped_line.split("\t")) >= 10:
            return "conllu"

    return "raw"


def _document_to_plain_text(document: Document) -> str:
    parts: list[str] = []
    for sentence in document.sentences:
        for token in sentence.tokens:
            form = token.form or ""
            parts.append(form)
            if token.space_after is False:
                continue
            parts.append(" ")
        if sentence.tokens:
            parts.append("\n")
    return "".join(parts).strip()


def _print_detected_language(result: Dict[str, Any]) -> None:
    # Always prefer ISO code - language names may be incorrect (e.g., include treebank names like "English (EWT)")
    iso = result.get("language_iso") or result.get("label") or "unknown"
    name = result.get("language_name") or result.get("label") or "unknown"
    confidence = result.get("confidence")
    conf_str = f"{confidence:.2%}" if confidence is not None else "n/a"
    detector = result.get("detector")
    if not detector:
        from .model_storage import get_language_detector as _get_detector

        detector = _get_detector() or LANGUAGE_DETECTOR_DEFAULT
    # Show ISO code first (primary identifier), then name in parentheses only if different
    if name != iso and name != "unknown":
        print(f"[flexipipe] Detected language ({detector}): {iso} ({name}, confidence {conf_str})")
    else:
        print(f"[flexipipe] Detected language ({detector}): {iso}, confidence {conf_str}")


def _detect_language_from_text(
    text: Optional[str],
    *,
    explicit: bool = False,
    min_length: int = LANGUAGE_DETECTION_MIN_LENGTH,
    log_failures: bool = False,
    detector_override: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    from .model_storage import get_language_detector

    if not text:
        if explicit or log_failures:
            print("[flexipipe] Language detection skipped: no text available.")
        return None
    # Always normalize detection input to NFC so detector scores are stable
    # across decomposed/composed Unicode forms.
    import unicodedata
    snippet = unicodedata.normalize("NFC", text.strip())
    if len(snippet) > 20000:
        snippet = snippet[:20000]
    if len(snippet) < min_length:
        if explicit or log_failures:
            print("[flexipipe] Language detection skipped: input text too short.")
        return None

    detector_name = (detector_override or get_language_detector() or LANGUAGE_DETECTOR_DEFAULT)
    if detector_name.lower() == "none":
        if explicit or log_failures:
            print("[flexipipe] Language detection is disabled (detector set to 'none').")
        return None

    if log_failures:
        print(f"[flexipipe] Attempting language detection with detector: {detector_name}")

    try:
        result = detect_language_with(
            detector_name,
            snippet,
            min_length=min_length,
            confidence_threshold=0.0,
            verbose=explicit or log_failures,
        )
    except ValueError as exc:
        # Unknown detector name
        if explicit or log_failures:
            from .language_detector_registry import list_language_detectors
            available = sorted(list_language_detectors(include_none=False).keys())
            print(f"[flexipipe] Error: Unknown language detector '{detector_name}'.", file=sys.stderr)
            print(f"[flexipipe] Available detectors: {', '.join(available)}", file=sys.stderr)
        return None
    except RuntimeError as exc:
        if explicit or log_failures:
            print(f"[flexipipe] Language detection unavailable ({detector_name}): {exc}")
        return None
    # Fallback: if primary detector failed, try trigram (lightweight) if available
    if not result and detector_name.lower() == "fasttext":
        if log_failures:
            print(f"[flexipipe] Primary detector ({detector_name}) produced no result, trying trigram fallback...")
        try:
            result = detect_language_with(
                "trigram",
                snippet,
                min_length=min_length,
                confidence_threshold=0.0,
                verbose=explicit or log_failures,
            )
            if result and (explicit or log_failures):
                print("[flexipipe] Language detection fallback: trigram detector used.")
        except Exception as exc:
            if log_failures:
                print(f"[flexipipe] Trigram fallback failed: {exc}")
            # Ignore fallback errors
            pass
    if not result:
        if log_failures:
            print(f"[flexipipe] Language detection ({detector_name}) produced no candidates.")
        return None

    # Special handling for trigram detector: use CWALI-style reliability (best vs second-best)
    # instead of a fixed absolute confidence threshold when running explicitly. For implicit
    # detection, we still accept the best guess but surface ambiguity in verbose logs.
    if detector_name.lower() == "trigram":
        sep = result.get("separation_ratio")
        reliable = result.get("reliable")
        if isinstance(reliable, bool) and not reliable:
            if explicit or log_failures:
                print(
                    "[flexipipe] Language could not accurately be detected by trigram detector "
                    "(second-best score is too close to best). Please provide --language."
                )
                candidates = result.get("candidates") or []
                if candidates:
                    best_conf = float(result.get("confidence") or 0.0)
                    print("Top language candidates:")
                    for idx, candidate in enumerate(candidates[:5], start=1):
                        iso = candidate.get("language_iso") or candidate.get("label") or "-"
                        name = candidate.get("language_name") or candidate.get("label") or "-"
                        conf = candidate.get("confidence", 0.0)
                        # For trigram, show raw score and, for the 2nd candidate,
                        # also show its proportion of the best score (CWALI-style).
                        if idx == 2 and best_conf > 0:
                            ratio = conf / best_conf
                            print(f"  {idx}. {name} ({iso}): {conf:.2f} ({ratio:.1%})")
                        else:
                            print(f"  {idx}. {name} ({iso}): {conf:.2f}")
                    if isinstance(sep, (int, float)):
                        print(f"  separation_ratio (2nd/best): {sep:.2%}")
            # For explicit --detect-language, treat an unreliable result as failure.
            if explicit:
                return None
            elif log_failures:
                # In implicit mode with debug/verbose, log that we're using the unreliable result
                detected_iso = result.get("language_iso") or result.get("label") or "unknown"
                detected_name = result.get("language_name") or detected_iso
                best_conf = float(result.get("confidence") or 0.0)
                print(f"[flexipipe] Using best guess from trigram (unreliable, separation {sep:.1%}): {detected_iso} ({detected_name}, score {best_conf:.2f})")
        elif log_failures and not explicit:
            # Log successful trigram detection in implicit mode
            detected_iso = result.get("language_iso") or result.get("label") or "unknown"
            detected_name = result.get("language_name") or detected_iso
            best_conf = float(result.get("confidence") or 0.0)
            print(f"[flexipipe] Trigram detector: {detected_iso} ({detected_name}, score {best_conf:.2f})")
        # For implicit detection, accept trigram result without applying global confidence threshold
        result.setdefault("detector", detector_name)
        return result

    confidence = float(result.get("confidence") or 0.0)
    if confidence < LANGUAGE_DETECTION_CONFIDENCE_THRESHOLD:
        if explicit or log_failures:
            print(
                f"[flexipipe] Language detection ({detector_name}) produced low confidence "
                f"({confidence:.2%}, threshold: {LANGUAGE_DETECTION_CONFIDENCE_THRESHOLD:.2%})."
            )
            if explicit:
                print("Please provide --language.")
            # Show top candidates to help debug
            candidates = result.get("candidates") or []
            if candidates:
                print("Top language candidates:")
                for idx, candidate in enumerate(candidates[:5], start=1):
                    iso = candidate.get("language_iso") or candidate.get("label") or "-"
                    name = candidate.get("language_name") or candidate.get("label") or "-"
                    conf = candidate.get("confidence", 0.0)
                    print(f"  {idx}. {name} ({iso}): {conf:.2%}")
        # For explicit detection commands, treat low confidence as failure.
        # For implicit detection, try trigram cross-check for fasttext before
        # accepting a low-confidence best guess.
        if explicit:
            return None
        if detector_name.lower() == "fasttext":
            try:
                trigram_result = detect_language_with(
                    "trigram",
                    snippet,
                    min_length=min_length,
                    confidence_threshold=0.0,
                    verbose=explicit or log_failures,
                )
            except Exception as exc:
                trigram_result = None
                if log_failures:
                    print(f"[flexipipe] Trigram cross-check failed: {exc}")
            if trigram_result:
                trigram_iso = trigram_result.get("language_iso") or trigram_result.get("label")
                trigram_name = trigram_result.get("language_name") or trigram_iso
                trigram_reliable = trigram_result.get("reliable")
                if log_failures:
                    print(
                        f"[flexipipe] Low-confidence fasttext cross-check with trigram: "
                        f"{trigram_iso} ({trigram_name}, reliable={trigram_reliable})"
                    )
                if trigram_reliable is True:
                    trigram_result.setdefault("detector", "trigram")
                    if log_failures:
                        print("[flexipipe] Using trigram result due to low-confidence fasttext output.")
                    return trigram_result
        elif log_failures:
            # In implicit mode with debug/verbose, still log that we're using the best guess
            detected_iso = result.get("language_iso") or result.get("label") or "unknown"
            detected_name = result.get("language_name") or detected_iso
            print(f"[flexipipe] Using best guess from {detector_name}: {detected_iso} ({detected_name}, confidence {confidence:.2%})")
    result.setdefault("detector", detector_name)
    return result


def _maybe_detect_language(
    args: argparse.Namespace,
    text: Optional[str],
    *,
    min_length: int = LANGUAGE_DETECTION_MIN_LENGTH,
) -> Optional[Dict[str, Any]]:
    explicit = bool(getattr(args, "detect_language", False))
    # Skip language detection if:
    # 1. Language is already provided, OR
    # 2. Model is explicitly provided (implies language is known)
    # Note: REST backends (udmorph, nametag, udpipe) still need language detection when
    # neither model nor language is provided, to select the appropriate model
    model_provided = bool(getattr(args, "model", None))
    language_provided = bool(getattr(args, "language", None))
    
    need_detection = explicit or (not language_provided and not model_provided)
    if not need_detection:
        return None
    log_failures = explicit or getattr(args, "verbose", False) or getattr(args, "debug", False)
    result = _detect_language_from_text(
        text,
        explicit=explicit,
        min_length=min_length,
        log_failures=log_failures,
    )
    if not result:
        return None
    detected_iso = result.get("language_iso") or result.get("label")
    if not getattr(args, "language", None) and detected_iso:
        args.language = detected_iso
    if explicit or getattr(args, "verbose", False):
        _print_detected_language(result)
    return result


TASK_CHOICES = (
    "process",
    "train",
    "convert",
    "config",
    "info",
    "install",
    "benchmark",
    "validate",
)


def _run_detect_language_standalone(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m flexipipe --detect-language",
        description="Detect language using the configured detector without running tagging.",
    )
    parser.add_argument(
        "--detect-language",
        action="store_true",
        required=True,
        help="Detect language of the provided text or STDIN",
    )
    parser.add_argument(
        "--text",
        help="Text snippet to analyze (optional if using --input or STDIN)",
    )
    parser.add_argument(
        "--data",
        dest="text",
        help="Alias for --text (kept for parity with process command)",
    )
    parser.add_argument(
        "--input",
        "-i",
        help="Path to a file whose contents should be analyzed",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=LANGUAGE_DETECTION_MIN_LENGTH,
        help=f"Minimum number of characters required to run detection (default: {LANGUAGE_DETECTION_MIN_LENGTH})",
    )
    parser.add_argument(
        "--detector",
        help="Language detector backend to use (default: configured value)",
    )
    parser.add_argument(
        "--backend",
        help="Alias for --detector to test another detector without changing config",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Show up to K candidate languages (fastText only, default: 3)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed detection info (language name, ISO code, candidates, confidence)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output (implies --verbose).",
    )
    args = parser.parse_args(argv)
    if getattr(args, "debug", False):
        setattr(args, "verbose", True)

    if args.text:
        text = args.text
    elif args.input:
        input_path = Path(args.input).expanduser()
        if not input_path.exists():
            print(f"Error: input file not found: {input_path}", file=sys.stderr)
            return 1
        text = input_path.read_text(encoding="utf-8", errors="ignore")
    else:
        if sys.stdin.isatty():
            print(
                "Error: provide text via --text, --input, or pipe data through STDIN.",
                file=sys.stderr,
            )
            return 1
        text = sys.stdin.read()

    cleaned_text = " ".join(text.strip().split())
    if len(cleaned_text) < args.min_length:
        print(
            f"[flexipipe] Error: Input text is too short ({len(cleaned_text)} characters). "
            f"Minimum length required: {args.min_length} characters.",
            file=sys.stderr,
        )
        return 1

    from .model_storage import get_language_detector

    detector = args.detector or args.backend or get_language_detector() or LANGUAGE_DETECTOR_DEFAULT
    # Normalize common aliases
    if detector == "trigrams":
        detector = "trigram"
    # Check if it's a valid detector before proceeding
    from .language_detector_registry import list_language_detectors
    available_detectors = set(list_language_detectors(include_none=True).keys())
    if detector.lower() not in available_detectors:
        # Common mistakes: backend names that aren't detectors
        common_backends = {"flexipipe", "flexitag", "spacy", "stanza", "udpipe", "udpipe1", "udmorph", "nametag", "transformers", "treetagger", "classla", "flair"}
        if detector.lower() in common_backends:
            print(
                f"[flexipipe] Error: '{detector}' is a backend name, not a language detector.",
                file=sys.stderr,
            )
            print(
                f"[flexipipe] Available language detectors: {', '.join(sorted(available_detectors - {'none'}))}",
                file=sys.stderr,
            )
            return 1
    if detector == "none":
        print(
            "[flexipipe] Error: Language detection is disabled (detector set to 'none'). "
            "Please configure a detector via 'python -m flexipipe config --set-language-detector'.",
            file=sys.stderr,
        )
        return 1

    if detector == "fasttext":
        from .language_utils import detect_language_fasttext

        try:
            result = detect_language_fasttext(
                text,
                min_length=args.min_length,
                confidence_threshold=0.0,
                top_k=max(1, args.top_k),
            )
        except (RuntimeError, ValueError) as exc:
            error_msg = str(exc)
            if "Unable to avoid copy" in error_msg or "copy keyword" in error_msg:
                print(
                    "[flexipipe] Error: fastText failed due to the old wheel being incompatible with NumPy 2.x.\n"
                    "Install the compatibility build with: pip install --upgrade fasttext-numpy2",
                    file=sys.stderr,
                )
            else:
                print(f"[flexipipe] Error: Language detection failed: {exc}", file=sys.stderr)
            return 1
    else:
        try:
            result = _detect_language_from_text(
                text,
                explicit=True,
                min_length=args.min_length,
                log_failures=True,
                detector_override=detector,
            )
        except ValueError:
            # Already handled with helpful message in _detect_language_from_text
            return 1

    if not result:
        print("[flexipipe] Language detection produced no candidates.")
        return 1

    result["detector"] = detector
    if args.verbose:
        _print_detected_language(result)
        candidates = result.get("candidates") or []
        if candidates:
            print("\nTop candidates:")
            print(f"{'Rank':<6} {'ISO':<6} {'Language':<20} {'Score':<12}")
            print("-" * 60)
            detector_is_trigram = detector.lower() == "trigram"
            best_conf = float(result.get("confidence") or 0.0) if detector_is_trigram else None
            for idx, candidate in enumerate(candidates[: args.top_k], start=1):
                iso = candidate.get("language_iso") or candidate.get("label") or "-"
                name = candidate.get("language_name") or candidate.get("label") or "-"
                conf = float(candidate.get("confidence", 0.0))
                if detector_is_trigram:
                    # For trigram: show raw score; for 2nd candidate also show ratio vs best
                    if idx == 2 and best_conf and best_conf > 0:
                        ratio = conf / best_conf
                        print(f"{idx:<6} {iso:<6} {name:<20} {conf:>6.2f} ({ratio:.1%})")
                    else:
                        print(f"{idx:<6} {iso:<6} {name:<20} {conf:>6.2f}")
                else:
                    # For other detectors keep percentage formatting
                    print(f"{idx:<6} {iso:<6} {name:<20} {conf:>8.2%}")
            if detector_is_trigram:
                sep = result.get("separation_ratio")
                if isinstance(sep, (int, float)):
                    print(f"\nseparation_ratio (2nd/best): {sep:.2%}")
        else:
            print(f"[flexipipe] Detector '{detector}' does not expose alternative candidates.")
        return 0

    iso = result.get("language_iso") or result.get("label") or "unknown"
    print(iso)
    return 0


class CustomArgumentParser(argparse.ArgumentParser):
    """Custom ArgumentParser with better error messages for unrecognized arguments."""
    
    def error(self, message: str) -> None:
        # Handle --udpipe1 shorthand for --backend udpipe1
        if "ambiguous option: --udpipe1" in message.lower():
            # User used --udpipe1 shorthand, convert it to --backend udpipe1
            import sys
            if '--udpipe1' in sys.argv:
                idx = sys.argv.index('--udpipe1')
                # Replace --udpipe1 with --backend udpipe1
                sys.argv[idx:idx+1] = ['--backend', 'udpipe1']
                # Retry parsing by calling parse_args again
                try:
                    # This will re-parse with the corrected arguments
                    self.parse_args()
                    return
                except Exception:
                    # If retry fails, fall through to original error
                    pass
        
        # Check if it's an unrecognized arguments error
        if "unrecognized arguments" in message.lower():
            # Extract the unrecognized argument
            import re
            # Match "unrecognized arguments: --whitespace join" or similar
            match = re.search(r"unrecognized arguments?:\s*(.+)", message, re.IGNORECASE | re.DOTALL)
            if match:
                unrecognized = match.group(1).strip()
                # Suggest similar arguments
                suggestions = []
                unrecognized_lower = unrecognized.lower()
                if "whitespace" in unrecognized_lower:
                    suggestions.append("--spaceafter-handling")
                elif "spaceafter" in unrecognized_lower or "space-after" in unrecognized_lower:
                    suggestions.append("--spaceafter-handling")
                elif "join" in unrecognized_lower and "spaceafter" not in message.lower():
                    suggestions.append("--spaceafter-handling join")
                
                if suggestions:
                    message += f"\n\nDid you mean: {', '.join(suggestions)}?"
        
        # Suppress BrokenPipeError when exiting due to argument errors
        # This happens when commands are piped and the second command exits early
        import sys
        try:
            super().error(message)
        except SystemExit:
            # Suppress BrokenPipeError on stdout/stderr when exiting
            try:
                sys.stdout.flush()
            except BrokenPipeError:
                pass
            try:
                sys.stderr.flush()
            except BrokenPipeError:
                pass
            raise


def _backend_choice(value: str) -> str:
    """Validate --backend value; avoid hardcoding the list in help."""
    choices = get_backend_choices()
    if value in choices:
        return value
    raise argparse.ArgumentTypeError(
        f"Unknown backend '{value}'. Use 'flexipipe info backends' to see available backends."
    )


def build_parser() -> argparse.ArgumentParser:
    # Get version from package
    try:
        from . import __version__
        version = __version__
    except ImportError:
        # Fallback: use default
        version = "1.0.0"
    
    parser = CustomArgumentParser(
        prog="flexipipe",
        description="Flexipipe pipeline",
        epilog="Get more help on a subcommand: flexipipe <subcommand> --help (e.g. flexipipe config --help, flexipipe process --help).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,  # Disable prefix matching to prevent --teitok from matching --teitok-settings
    )
    class VersionAction(argparse.Action):
        """Print a clean 'flexipipe X.Y.Z' and exit (avoids 'python -m flexipipe' in output)."""
        def __init__(self, option_strings, version_str, **kwargs):
            super().__init__(option_strings, **kwargs)
            self.version_str = version_str

        def __call__(self, parser, namespace, values, option_string=None):
            print(self.version_str)
            raise SystemExit(0)

    parser.add_argument(
        "--version",
        "-V",
        nargs=0,
        action=VersionAction,
        version_str=f"flexipipe {version}",
        help="Show program version and exit.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Force refresh of model registries and unified catalog (REST backends like UDPipe).",
    )
    # Add global arguments (available in all subcommands)
    parser.add_argument(
        "--backend",
        type=_backend_choice,
        default=None,
        metavar="BACKEND",
        help="Backend type (default: flexitag). Use 'flexipipe info backends' to see available backends; more can be installed separately (e.g. flexipipe install spacy).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=argparse.SUPPRESS,  # Developer aid; keep out of main help
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print high-level progress messages",
    )
    subparsers = parser.add_subparsers(dest="task", required=False)
    
    # Create a parent parser with common arguments that all subcommands inherit
    parent_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parent_parser.add_argument("--debug", action="store_true", help=argparse.SUPPRESS)
    parent_parser.add_argument("--verbose", action="store_true", help="Print high-level progress messages")
    parent_parser.add_argument(
        "--api",
        action="store_true",
        help="Emit a machine-readable JSON status summary on stdout (for API integration).",
    )
    
    def add_logging_args(p: argparse.ArgumentParser) -> None:
        # --debug and --verbose are now in parent_parser, so we don't add them here
        # But we keep this function for backwards compatibility in case any code calls it
        pass

    def add_udpipe_args(p: argparse.ArgumentParser) -> None:
        pass  # Endpoint URL now handled by unified --endpoint-url

    def add_udmorph_args(p: argparse.ArgumentParser) -> None:
        pass  # Endpoint URL now handled by unified --endpoint-url
    
    def add_nametag_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--nametag-model",
            default=None,
            help="NameTag model name (if not provided, --language will be used)",
        )
        p.add_argument(
            "--nametag-version",
            choices=["1", "2", "3"],
            default="3",
            help=argparse.SUPPRESS,  # Hide from help - older versions don't make much sense
        )
    
    def add_treetagger_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--treetagger-model",
            default=None,
            help="TreeTagger model name from the curated registry (e.g., treetagger-english-20211115).",
        )
        p.add_argument(
            "--treetagger-model-path",
            default=None,
            help="Path to a TreeTagger parameter file (.par). Overrides --treetagger-model.",
        )
        p.add_argument(
            "--treetagger-binary",
            default=None,
            help="Path to the tree-tagger executable (defaults to resolving 'tree-tagger' on PATH).",
        )
        p.add_argument(
            "--treetagger-extra-args",
            action="append",
            default=[],
            metavar="ARGS",
            help="Additional command-line arguments to pass to tree-tagger (may be repeated).",
        )

    
    # process -----------------------------------------------------------------
    process_parser = subparsers.add_parser(
        "process",
        help="Run NLP pipeline (tokenization, tagging, parsing, normalization, NER) on input text or files",
        parents=[parent_parser],
        allow_abbrev=False,
    )
    process_parser.add_argument("--input", default=None, help="Input file (TEITOK XML, CoNLL-U, or raw text). If not provided and STDIN has data, reads from STDIN.")
    process_parser.add_argument(
        "input_file",
        nargs="?",
        default=None,
        metavar="FILE",
        help="Input file (optional; same as --input). Omit to read from STDIN.",
    )
    process_parser.add_argument(
        "--output",
        default=None,
        help="Output file (omit to write to stdout). When --input is a directory, --output may be a directory; each input file is then written to output_dir/<same name>.",
    )
    process_parser.add_argument(
        "--input-glob",
        default="*.xml",
        metavar="GLOB",
        help="Glob pattern for files when --input is a directory (default: *.xml).",
    )
    process_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Corpus/dataset profile YAML/JSON with process defaults (backend/model/tasks/writeback/attrs).",
    )
    process_parser.add_argument(
        "--application",
        type=Path,
        default=None,
        metavar="PATH",
        help="Application profile YAML/JSON (TEITOK writeback policy: output format, attrs mapping, ...).",
    )
    process_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        metavar="PATH",
        help="Optional portable model bundle manifest (JSON/YAML). Not needed for TEITOK "
        "settings.xml manifest keys (backend/model/xpres/recond).",
    )
    process_parser.add_argument(
        "--backend",
        type=_backend_choice,
        default=None,
        metavar="BACKEND",
        help="Backend to use (default: flexitag). Use 'flexipipe info backends' to see available backends.",
    )
    process_parser.add_argument(
        "--model",
        default=None,
        help="Model name or path (e.g., 'en_core_web_sm' for SpaCy, path to flexitag model, 'cs_cac' for Stanza, etc.)",
    )
    process_parser.add_argument(
        "--language",
        "--lang",
        dest="language",
        default=None,
        help="Language code for blank model (e.g., 'en', 'es')",
    )
    process_parser.add_argument(
        "--pretokenize",
        action="store_true",
        help="[DEPRECATED] Use --tokenizer instead. Segment and tokenize raw input before sending to the backend.",
    )
    process_parser.add_argument(
        "--segmenter",
        help="Use specified backend for sentence segmentation. Format: 'backend[:model]' (e.g., 'udpipe:yo', 'spacy', 'stanza', 'sentencepiece'). "
             "Options: udpipe, spacy, stanza, classla, flexitag (language-independent), sentencepiece (multilingual, for unknown languages). "
             "If not specified, auto-detects if segmentation is needed and uses preferred tool for the language. "
             "Use empty string (--segmenter '') to disable auto-detection.",
    )
    process_parser.add_argument(
        "--segmenter-language",
        help="Language code for the segmenter backend (if different from main --language).",
    )
    process_parser.add_argument(
        "--tokenizer",
        help="Use specified backend for tokenization. Format: 'backend[:model]' (e.g., 'udpipe:yo', 'flexitag', 'sentencepiece'). "
             "Options: udpipe, spacy, stanza, classla, flexitag (language-independent), sentencepiece (multilingual, for unknown languages). "
             "If not specified, auto-detects if tokenization is needed and uses preferred tool for the language. "
             "Use empty string (--tokenizer '') to disable auto-detection.",
    )
    process_parser.add_argument(
        "--tokenizer-language",
        help="Language code for the tokenizer backend (if different from main --language).",
    )
    process_parser.add_argument(
        "--normalizer",
        help="Use specified backend for orthographic normalization (spelling correction). Format: 'backend[:model]' (e.g., 'hunspell', 'hunspell:en_US'). "
             "Options: hunspell (Hunspell-based spelling correction). "
             "If not specified, auto-detects if normalization is needed and uses preferred tool for the language. "
             "Use empty string (--normalizer '') to disable auto-detection.",
    )
    process_parser.add_argument(
        "--normalizer-language",
        help="Language code for the normalizer backend (if different from main --language).",
    )
    process_parser.add_argument(
        "--norm-profile",
        choices=["typo", "historic", "learner"],
        default=None,
        help="FlexiNorm normalization profile: typo (spelling), historic (diachronic orthography), learner (student text). "
             "Implies normalization when set (use with --normalizer or alone for profile defaults).",
    )
    process_parser.add_argument(
        "--norm-mode",
        choices=["light", "strong"],
        default="light",
        help="Normalization aggressiveness: light applies only high-confidence corrections; strong is more aggressive (default: light).",
    )
    process_parser.add_argument(
        "--norm-subtype",
        choices=["standard_shift", "minority_standard", "deep_diachronic"],
        default=None,
        help="Historic profile subtype: standard_shift (e.g. Czech 1848), minority_standard (new orthography), deep_diachronic (spelling + lexicon).",
    )
    process_parser.add_argument(
        "--norm-lexicon",
        type=Path,
        default=None,
        help="Path to form→reg lexicon TSV/JSON for historic normalization.",
    )
    process_parser.add_argument(
        "--norm-rules",
        type=Path,
        default=None,
        help="Path to YAML rules file for historic normalization.",
    )
    process_parser.add_argument(
        "--with-ocr",
        action="store_true",
        help="Run OCR correction before the main normalization profile (scanned/PressMint text).",
    )
    process_parser.add_argument(
        "--ocr-lexicon",
        type=Path,
        default=None,
        help="Lexicon TSV for OCR pass (form→corrected).",
    )
    process_parser.add_argument(
        "--ocr-rules",
        type=Path,
        default=None,
        help="YAML rules for OCR cleanup.",
    )
    process_parser.add_argument(
        "--ocr-model",
        default=None,
        help="HuggingFace GEC model for contextual OCR correction (target language).",
    )
    process_parser.add_argument(
        "--jamspell-model",
        type=Path,
        default=None,
        help="JamSpell .bin language model for contextual OCR correction.",
    )
    process_parser.add_argument(
        "--use-raw-text",
        action="store_true",
        help="Force backend to process raw text instead of pre-tokenized input (useful for UDPipe to retokenize)",
    )
    process_parser.add_argument(
        "--mode",
        choices=["raw", "pretokenized"],
        default=None,
        help="Backend input mode override: 'raw' to allow retokenization, or 'pretokenized' to preserve existing tokenization (CoNLL-U mode where supported).",
    )
    process_parser.add_argument(
        "--endpoint-url",
        default=None,
        help="REST backend endpoint URL (defaults vary by backend: UDPipe, UDMorph, NameTag)",
    )
    process_parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Timeout for REST backend requests in seconds (default: 30)",
    )
    process_parser.add_argument(
        "--params",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Additional key=value parameters for REST backends (can be repeated, e.g., --params key1=value1 --params key2=value2)",
    )
    process_parser.add_argument(
        "--download-model",
        action="store_true",
        help="Automatically download missing spaCy/Stanza/Flair/TreeTagger models (otherwise prompt when possible)",
    )
    process_parser.add_argument(
        "--stanza-wsd",
        action="store_true",
        help="Enable Stanza word sense disambiguation (requires compatible models)",
    )
    process_parser.add_argument(
        "--stanza-sentiment",
        action="store_true",
        help="Enable Stanza sentiment analysis (requires sentiment models)",
    )
    process_parser.add_argument(
        "--stanza-coref",
        action="store_true",
        help="Enable Stanza coreference resolution (requires coref models)",
    )
    add_udpipe_args(process_parser)
    add_udmorph_args(process_parser)
    add_nametag_args(process_parser)
    process_parser.add_argument(
        "--task-backend",
        action="append",
        default=[],
        metavar="TASK=BACKEND[:MODEL]",
        help="A backend for a step the main backend does not provide (repeatable): e.g. ner=nametag, "
        "pron=light:/models/ortofon, normalize=hunspell:cs_CZ. Default: the corpus's settings.xml <flexipipe><task>.",
    )
    process_parser.add_argument(
        "--pron-backend",
        choices=["light", "phonetisaurus"],
        default=None,
        help="Pronunciation (task pron) after the main backend, from --pron-model: the vocabulary by form "
        "and tag, then light G2P or Phonetisaurus for unknown forms.",
    )
    process_parser.add_argument(
        "--pron-model",
        metavar="PATH",
        help="A pronunciation model: a folder with model_pron.json (and model_pron.fst), e.g. a flexitag "
        "model trained with --pron.",
    )
    process_parser.add_argument(
        "--ner-backend",
        choices=["nametag"],
        default=None,
        help="Run NER with a second backend after the primary backend (e.g. UDPipe then NameTag).",
    )
    process_parser.add_argument(
        "--rejoin-linebreaks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rejoin historic line-break hyphenation before NLP (default: on).",
    )
    add_treetagger_args(process_parser)
    process_parser.add_argument(
        "--transformers-task",
        choices=["tag", "ner"],
        help="Override Transformers token-classification task detection (default: auto-detect based on model labels).",
    )
    process_parser.add_argument(
        "--transformers-adapter",
        help="Adapter name or identifier to load (if the model exposes adapters).",
    )
    process_parser.add_argument(
        "--transformers-device",
        default="cpu",
        help="Device for Transformers backend ('cpu', 'cuda', 'cuda:0', 'mps', etc.).",
    )
    process_parser.add_argument(
        "--transformers-revision",
        help="Specific model revision (branch, tag, or commit hash) to load from HuggingFace.",
    )
    process_parser.add_argument(
        "--transformers-trust-remote-code",
        action="store_true",
        help="Allow executing remote model code when loading a Transformers model (use with caution).",
    )
    process_parser.add_argument(
        "--transformers-context",
        help="Comma-separated list of token attributes to include as context for Transformers models (e.g., 'upos,lemma').",
    )
    process_parser.add_argument(
        "--output-format",
        "--output-form",
        choices=["teitok", "conllu", "conllu-ne", "json", "svg", "html", "latex"],
        default=None,
        help="Output format (default: from config, or teitok). SVG requires dependency relations and spaCy (for displacy). HTML uses udapi for interactive visualization (requires udapi package). LaTeX uses udapi's TikZ format for dependency trees (requires udapi package).",
    )
    process_parser.add_argument(
        "--svg-style",
        default="dep",
        help="SVG visualization style. Base styles: 'dep' (arrow-style using displacy, default), "
             "'displacy' (explicitly use displacy renderer), 'tree' (hierarchical tree). "
             "Options can be comma-separated: 'tree,boxes' (show boxes), 'tree,root' (show root node), "
             "'tree,horizontal' (nodes in sentence order), 'tree,flush_bottom' (flush words to bottom), "
             "'dep,displacy' (force displacy even if backend has native renderer). "
             "Numeric options: 'tree,node_width=100,level_height=150'. "
             "Backends may provide custom renderers via document metadata.",
    )
    process_parser.add_argument(
        "--unicode-normalize",
        choices=["none", "NFC", "NFD"],
        default=None,
        help="Unicode normalization form for input text and document encoding (default: from config, or NFC). "
             "Applied to token forms and lemmas when creating/processing documents.",
    )
    process_parser.add_argument(
        "--output-unicode-normalize",
        choices=["none", "NFC", "NFD"],
        default=None,
        help="Unicode normalization form for output serialization (default: from config, or NFC). "
             "Applied to token forms and lemmas when writing CoNLL-U or TEITOK output.",
    )
    process_parser.add_argument(
        "--pretty-print",
        "--prettyprint",
        action="store_true",
        help="Pretty-print TEITOK XML output with indentation (newlines don't add whitespace between tokens)",
    )
    process_parser.add_argument(
        "--spaceafter-handling",
        choices=["join", "c", "preserve"],
        default="join",
        help="With --pretty-print, how the spacing between tokens is kept (TEITOK's text is the XML's text): "
        "'join' (default) marks tokens without a following space join='right'; 'c' also writes every "
        "whitespace as <c>…</c>; 'preserve' is the same as 'join'. Without --pretty-print nothing is indented.",
    )
    process_parser.add_argument(
        "--skip-spaceafter-for-breaking-elements",
        action="store_true",
        default=True,
        help="Skip SpaceAfter handling if there's a hard-breaking element (like <p>) between tokens (default: True)",
    )
    process_parser.add_argument(
        "--no-skip-spaceafter-for-breaking-elements",
        dest="skip_spaceafter_for_breaking_elements",
        action="store_false",
        help="Don't skip SpaceAfter handling for breaking elements",
    )
    process_parser.add_argument(
        "--create-implicit-mwt",
        action="store_true",
        help="Create implicit MWTs from SpaceAfter=No sequences (CoNLL-U output only, excludes punctuation)",
    )
    process_parser.add_argument(
        "--input-format",
        choices=["auto", "teitok", "conllu", "conllu-ne", "raw"],
        default="auto",
        help="Input format (default: auto-detect)",
    )
    process_parser.add_argument(
        "--nlpform",
        choices=["form", "reg"],
        default="form",
        help="Surface form to run NLP components on (default: use original form). "
             "Use 'reg' to substitute Normalization/reg values when available.",
    )
    process_parser.add_argument(
        "--tasks",
        type=str,
        help="Comma-separated list of tasks to perform (tokenize,segment,lemmatize,tag,parse,normalize,ner). "
             "Defaults to all tasks.",
    )
    process_parser.add_argument(
        "--strip-tags",
        type=str,
        help="Comma/space-separated list of tasks whose annotations should be removed from the result "
             "(e.g., 'parse,normalize' to drop parse/normalization while preserving other layers).",
    )
    process_parser.add_argument(
        "--data",
        nargs="+",
        metavar="TEXT",
        help="Provide raw text directly on the command line instead of --input. "
             "Example: --data This is a test",
    )
    process_parser.add_argument(
        "--example",
        metavar="NAME",
        help="Load example text from tmp/examples.json. Currently supported: 'udhr' (Universal Declaration of Human Rights). "
             "Requires --language to be specified to select the appropriate language version.",
    )
    process_parser.add_argument(
        "--attrs-map",
        action="append",
        metavar="ATTR:VALUES",
        help="Map TEITOK attributes (can be repeated). Format: 'attr:value1,value2' (e.g., 'xpos:msd,pos' or 'reg:nform'). "
             "Supported attributes: xpos, reg, expan, lemma, tokid",
    )
    process_parser.add_argument(
        "--normalization-style",
        choices=["conservative", "aggressive", "enhanced", "balanced"],
        default="conservative",
        help="Normalization style: conservative (skip pattern Normalizer; default), aggressive (pattern-based), "
             "enhanced (morphological + explicit), balanced (patterns + morphological). "
             "Also skipped entirely when 'normalize' is not in --tasks.",
    )
    process_parser.add_argument(
        "--extra-vocab",
        action="append",
        default=[],
        help="Additional vocabulary file(s) to merge with the main model (can be specified multiple times)",
    )
    process_parser.add_argument(
        "--writeback",
        action="store_true",
        default=None,
        help="Update the original TEITOK XML file in-place (only works when input and output are TEITOK XML). Preserves original structure and only updates annotation attributes.",
    )
    process_parser.add_argument(
        "--writeback-insert-sentences",
        action="store_true",
        help="When using writeback on XML that had no <s> elements: insert <s> elements using sentence boundaries from the backend (e.g. UDPipe). Only applies when the original file had tokens but no sentences.",
    )
    process_parser.add_argument(
        "--sentence-layout",
        metavar="PRESET",
        choices=["written", "conversation", "subtitles", "subtitles-standoff"],
        help="How inserted <s> relate to the document's elements: written (p hard, inline elements split), "
        "conversation (u = speaker turn, hard; <s> split inside seg), subtitles (sentences run across u and seg; "
        "<s> split inside them), subtitles-standoff (as token lists). Default: settings.xml "
        "<flexipipe><segmentation>, else written.",
    )
    process_parser.add_argument(
        "--keep",
        metavar="ATTRS",
        help="Writeback: never overwrite existing values of these attributes (comma list of lemma, upos, xpos, "
        "feats, head, deprel, reg; or 'all'), e.g. hand-checked lemmas. Annotation of tasks that do not run is "
        "always left as it is.",
    )
    process_parser.add_argument(
        "--mark-guesses",
        metavar="ATTR",
        help="Writeback: on the tokens this run tagged by guessing (a word the model does not know: tagged "
        "from its ending, or not at all), set ATTR to how (ending, prefix, unknown, fallback), so they can be "
        "found and checked first (e.g. in TEITOK: [ATTR=\".+\"]). Tokens tagged before are left as they are.",
    )
    process_parser.add_argument(
        "--replace",
        metavar="ATTRS",
        help="Replace the existing values of these attributes (comma list as --keep): they are left out of "
        "the input, so the backend assigns them anew (flexitag otherwise keeps existing lemmas and tags).",
    )
    process_parser.add_argument(
        "--nobackup",
        action="store_true",
        help="No effect any more: a backup is always made before a file is overwritten (backups/<name>-YYYYMMDD.xml, then -YYYYMMDDTHHMMSS.xml).",
    )
    process_parser.add_argument(
        "--tokenize",
        action="store_true",
        help="Enable tokenization mode for non-tokenized TEITOK XML files. If the input file has no <tok> elements, extract plain text and tokenize it.",
    )
    process_parser.add_argument(
        "--textnode",
        type=str,
        metavar="XPATH",
        default=".//text",
        help="XPath expression to locate the text node in TEITOK XML when using --tokenize (default: './/text').",
    )
    process_parser.add_argument(
        "--textnotes",
        action="store_true",
        help="Include <note> elements in extracted text when using --tokenize (default: exclude notes).",
    )
    process_parser.add_argument(
        "--insert-tokens-engine",
        type=str,
        choices=("standoff", "minidom", "string", "teitok"),
        default="standoff",
        help="Engine for inserting <s>/<tok> into untokenized TEITOK XML: 'standoff' (default), 'minidom', 'string', or 'teitok' (Python port of xmltokenize.pl: regex/line-based, robust on real TEITOK XML).",
    )
    process_parser.add_argument(
        "--writeback-engine",
        type=str,
        choices=("auto", "flexipipe", "xmltokenizer"),
        default="auto",
        help=(
            "TEITOK writeback: 'auto' uses xmltokenizer when installed (extract/fold) "
            "with flexipipe NLP on xmltokenizer nlp_plaintext; 'flexipipe' uses the "
            "built-in standoff path only."
        ),
    )
    process_parser.add_argument(
        "--no-writeback-fallback",
        action="store_true",
        help="If the writeback fails, write nothing: no fall back to flexipipe standoff writeback or to a regular save.",
    )
    process_parser.add_argument(
        "--option",
        "-O",
        action="append",
        default=[],
        metavar="NS:KEY[=VALUE]",
        help=(
            "Extended option (repeatable). TEITOK xmltokenizer layout: "
            "'tei-layout:normalize' (add tail newlines between adjacent block siblings "
            "when tail is empty); 'tei-layout:separator=\\n' or '\\n\\n'; "
            "'tei-layout:block-tags=p,div,head'. "
            "'punctuation-split:MODE' for UDPipe pre-split (MODE: boundary|quotes, hard, "
            "harder, full). Spaces rare glued punctuation for the model; keeps . - ' ? ; "
            "inside tokens at 'hard' (Mr., A.D.S.L., John's). Surface NLP unchanged; "
            "SpaceAfter=No where XML has no gap. Post-tag peel is fallback."
        ),
    )
    process_parser.add_argument(
        "--teitok",
        action="store_true",
        help="Enable TEITOK mode: automatically load settings from tmp/cqpsettings.xml (merged shared+local) or ./Resources/settings.xml. Auto-enables writeback if settings.xml is found. Use --teitok-settings to specify a custom path.",
    )
    process_parser.add_argument(
        "--teitok-settings",
        type=str,
        metavar="PATH",
        help="Path to TEITOK settings.xml file. If not specified and --teitok is used, flexipipe will look for tmp/cqpsettings.xml (merged shared+local) or ./Resources/settings.xml. Otherwise, it will search for settings.xml in the corpus directory and parent directories. Settings.xml provides attribute mappings, default language, and other corpus-specific configuration.",
    )
    process_parser.add_argument(
        "--known-tags-only",
        action="store_true",
        help="When writing TEITOK XML, only write attributes that are explicitly defined in the TEITOK settings. Attributes not in the settings will be omitted.",
    )
    process_parser.add_argument(
        "--test",
        action="store_true",
        help="Test writeback mode: render TEITOK XML using writeback logic but emit to stdout without modifying files.",
    )
    process_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Alias for --test (dry-run writeback without modifying files).",
    )
    process_parser.add_argument(
        "--validate",
        action="store_true",
        help="Run the UD validator on the produced CoNLL-U output (requires --output and --output-format conllu or conllu-ne).",
    )
    process_parser.add_argument(
        "--validator-rules",
        default=None,
        help="Which validation profile to pass to the UD validator (--validation value, e.g., core, all, experimental). If not set, smart validation filters errors about missing annotations.",
    )
    process_parser.add_argument(
        "--no-smart-validation",
        action="store_true",
        help="Disable smart validation that filters errors about missing annotations. Use this to see all validation errors.",
    )
    process_parser.add_argument(
        "--ud-tools-version",
        default="latest",
        help="UD tools release to download/use for validation (e.g., 2.17). Use 'latest' (default) to follow the registry.",
    )
    process_parser.add_argument(
        "--ud-tools-url",
        help="Override download URL for the ud-tools archive (used when the default release URL changes).",
    )
    process_parser.add_argument(
        "--validator-arg",
        dest="validator_args",
        action="append",
        default=[],
        metavar="ARG",
        help="Additional arguments to forward to the UD validator (repeatable).",
    )
    process_parser.add_argument(
        "--validator-lang",
        default=None,
        help="Language code to pass to the UD validator (e.g., en, de). If omitted, flexipipe tries to infer it from the document metadata.",
    )
    
    # Tag mapping options (for enriching tags from vocabulary)
    process_parser.add_argument(
        "--map-tags-model",
        dest="map_tags_models",
        action="append",
        help="Model vocab JSON file for tag mapping (can be specified multiple times to merge mappings). Enables tag mapping to fill missing XPOS or UPOS/FEATS.",
    )
    process_parser.add_argument(
        "--map-direction",
        choices=["xpos", "upos-feats", "both"],
        default=None,
        help="What to infer when using --map-tags-model: xpos -> fill XPOS, upos-feats -> fill UPOS/FEATS, both -> do both",
    )
    process_parser.add_argument(
        "--fill-xpos",
        dest="fill_xpos",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable filling XPOS from UPOS+FEATS when using --map-tags-model (overrides map direction)",
    )
    process_parser.add_argument(
        "--fill-upos",
        dest="fill_upos",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable filling UPOS from existing XPOS when using --map-tags-model (overrides map direction)",
    )
    process_parser.add_argument(
        "--fill-feats",
        dest="fill_feats",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable filling FEATS from existing XPOS when using --map-tags-model (overrides map direction)",
    )
    process_parser.add_argument(
        "--allow-partial",
        dest="allow_partial",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow partial (subset) matches when inferring tags with --map-tags-model (default: True)",
    )
    
    # info ---------------------------------------------------------------
    info_parser = subparsers.add_parser(
        "info",
        help="List information about available backends and models, or detect language",
        parents=[parent_parser],
    )
    add_logging_args(info_parser)
    info_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format (default: table). Use 'json' for machine-readable output.",
    )
    info_parser.add_argument(
        "--detect-language",
        action="store_true",
        help="Detect language of the provided text or STDIN",
    )
    info_parser.add_argument(
        "--text",
        help="Text snippet to analyze (optional if using --input or STDIN)",
    )
    info_parser.add_argument(
        "--input",
        "-i",
        help="Path to a file whose contents should be analyzed",
    )
    info_parser.add_argument(
        "--min-length",
        type=int,
        default=20,
        help="Minimum number of characters required to run detection (default: 20)",
    )
    info_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Show up to K candidate languages when --verbose is used (default: 3)",
    )
    info_subparsers = info_parser.add_subparsers(dest="info_action", required=False, help="Information to list")
    
    # info backends
    backends_parser = info_subparsers.add_parser(
        "backends",
        help="List all available backends",
        parents=[parent_parser],
    )
    backends_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format (default: table). Use 'json' for machine-readable output.",
    )
    
    # info languages
    languages_parser = info_subparsers.add_parser(
        "languages",
        help="List all languages that have models available",
        parents=[parent_parser],
    )
    languages_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format (default: table). Use 'json' for machine-readable output.",
    )
    languages_parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Force refresh of language mappings and unified catalog cache",
    )
    
    # info models
    models_parser = info_subparsers.add_parser(
        "models",
        help="List available models for a backend or language",
        parents=[parent_parser],
    )
    
    # info sessions
    sessions_parser = info_subparsers.add_parser(
        "sessions",
        help="List currently running training and tagging sessions",
        parents=[parent_parser],
    )
    sessions_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format (default: table). Use 'json' for machine-readable output.",
    )
    sessions_parser.add_argument(
        "--include-completed",
        action="store_true",
        help="Include completed/failed sessions in the output",
    )
    sessions_parser.add_argument(
        "--no-cleanup",
        action="store_true",
        dest="no_cleanup",
        help="Don't automatically clean up stale session files",
    )
    
    # info ud-tags
    ud_tags_parser = info_subparsers.add_parser(
        "ud-tags",
        help="List Universal Dependencies tags repository information",
        parents=[parent_parser],
    )
    ud_tags_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format (default: table). Use 'json' for machine-readable output.",
    )
    ud_tags_parser.add_argument(
        "--category",
        choices=["upos", "feats", "misc", "document", "sentence", "all"],
        default="all",
        help="Category to display (default: all)",
    )
    
    # info examples
    examples_parser = info_subparsers.add_parser(
        "examples",
        help="List locally available example datasets",
        parents=[parent_parser],
    )
    examples_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format (default: table). Use 'json' for machine-readable output.",
    )
    examples_parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force refresh of example metadata (re-download files if needed)",
    )
    examples_parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Alias for --refresh (force re-download of example metadata)",
    )

    # validate -----------------------------------------------------------
    validate_parser = subparsers.add_parser(
        "validate",
        help="Run the official UD validator (ud-tools) on one or more CoNLL-U files or treebank directories",
        parents=[parent_parser],
    )
    validate_parser.add_argument(
        "treebank",
        nargs="+",
        help="Path(s) to CoNLL-U file(s) or directories to validate",
    )
    validate_parser.add_argument(
        "--rules",
        dest="validator_rules",
        default="core",
        help="Validation profile to use (passed as --validation to ud-tools).",
    )
    validate_parser.add_argument(
        "--ud-tools-version",
        default="latest",
        help="UD tools release to download/use (e.g., 2.17). Use 'latest' (default) to follow the registry.",
    )
    validate_parser.add_argument(
        "--ud-tools-url",
        help="Override download URL for the ud-tools archive.",
    )
    validate_parser.add_argument(
        "--validator-arg",
        dest="validator_args",
        action="append",
        default=[],
        metavar="ARG",
        help="Additional arguments passed directly to ud-tools/validate.py (repeatable).",
    )
    validate_parser.add_argument(
        "--validator-lang",
        default=None,
        help="Language code to pass to the UD validator (e.g., en, de). Required when flexipipe cannot infer it from the files.",
    )
    validate_parser.add_argument(
        "--no-smart-validation",
        action="store_true",
        help="Disable smart validation that filters errors about missing annotations. Use this to see all validation errors.",
    )

    # info tasks
    tasks_parser = info_subparsers.add_parser(
        "tasks",
        help="List NLP tasks supported by flexipipe",
        parents=[parent_parser],
    )
    tasks_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format (default: table). Use 'json' for machine-readable output.",
    )
    
    # info renderers
    renderers_parser = info_subparsers.add_parser(
        "renderers",
        help="List all available SVG renderers",
        parents=[parent_parser],
    )
    renderers_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format (default: table). Use 'json' for machine-readable output.",
    )
    
    # info installation
    installation_parser = info_subparsers.add_parser(
        "installation",
        help="Show version, package location, and how flexipipe was installed (pip, editable, git)",
        parents=[parent_parser],
    )
    installation_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format (default: table). Use 'json' for machine-readable output.",
    )
    
    # info document
    document_parser = info_subparsers.add_parser(
        "document",
        help="What a TEITOK document contains and what a run would do (language, model, tasks, what it would overwrite)",
        parents=[parent_parser],
    )
    document_parser.add_argument("--input", required=True, help="The TEITOK XML file")
    document_parser.add_argument("--tasks", help="Tasks of the planned run (default: the backend's defaults)")
    document_parser.add_argument("--backend", help="Backend of the planned run (default: the corpus's, else flexipipe's choice)")
    document_parser.add_argument("--model", help="Model of the planned run")
    document_parser.add_argument("--keep", help="Attributes the run keeps (as process --keep)")
    document_parser.add_argument("--language", help="Language of the planned run (default: the document's, else the corpus's)")
    document_parser.add_argument("--sentence-layout", help="Sentence layout preset of the planned run (default: the corpus's)")
    document_parser.add_argument("--task-backend", action="append", metavar="TASK=BACKEND[:MODEL]", help="Backend (and model) for a step of the planned run the main backend does not do (repeatable)")
    document_parser.add_argument("--output-format", choices=["table", "json"], default="table")

    # info training
    training_parser = info_subparsers.add_parser(
        "training",
        help="What can be trained on a TEITOK corpus: its annotations, and per backend what it would learn or lacks",
        parents=[parent_parser],
    )
    training_parser.add_argument("--corpus", default=".", help="The TEITOK project folder (default: the current folder)")
    training_parser.add_argument("--output-format", choices=["table", "json"], default="table")

    # info corpus-models
    corpus_models_parser = info_subparsers.add_parser(
        "corpus-models",
        help="Models trained on a TEITOK corpus (Resources/flexipipe-models/): when, on what, scores, which is in use",
        parents=[parent_parser],
    )
    corpus_models_parser.add_argument("--corpus", default=".", help="The TEITOK project folder (default: the current folder)")
    corpus_models_parser.add_argument("--output-format", choices=["table", "json"], default="table")

    # info teitok
    teitok_parser = info_subparsers.add_parser(
        "teitok",
        help="Display TEITOK settings.xml configuration (attribute mappings, language, etc.)",
        parents=[parent_parser],
    )
    teitok_parser.add_argument(
        "--teitok",
        action="store_true",
        help="Enable TEITOK mode: automatically load settings from ./Resources/settings.xml (or search for settings.xml). Use --settings to specify a custom path.",
    )
    teitok_parser.add_argument(
        "--settings",
        dest="teitok_settings",
        type=str,
        metavar="PATH",
        help="Path to settings.xml file. If not specified and --teitok is used, looks for tmp/cqpsettings.xml (merged shared+local) or ./Resources/settings.xml. Otherwise, searches for settings.xml in the current directory and parent directories.",
    )
    teitok_parser.add_argument(
        "--corpus",
        type=str,
        metavar="PATH",
        help="Path to TEITOK corpus directory or XML file (used to search for settings.xml)",
    )
    teitok_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format (default: table). Use 'json' for machine-readable output.",
    )
    models_parser.add_argument(
        "--backend",
        choices=get_backend_choices(),
        help="Backend type (required unless --language is provided)",
    )
    models_parser.add_argument(
        "--language",
        help="Filter model listings by language name or ISO code (searches across all backends if --backend not specified)",
    )
    models_parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Force refresh of cached model listings",
    )
    models_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format (default: table). Use 'json' for machine-readable output.",
    )
    # Add REST backend URL arguments for models listing
    models_parser.add_argument(
        "--endpoint-url",
        help="REST backend endpoint URL (for UDPipe, UDMorph, NameTag backends)",
    )
    models_parser.add_argument(
        "--sort",
        choices=["backend", "model", "language", "iso", "status"],
        default="backend",
        help="Sort order for models (default: backend). Options: backend, model, language, iso, status",
    )
    models_parser.add_argument(
        "--include-base-models",
        action="store_true",
        help="Include base/LLM-style Transformers models (without finetuning) when listing --backend transformers",
    )
    
    # config ---------------------------------------------------------------
    config_parser = subparsers.add_parser("config", help="Configure flexipipe settings")
    config_parser.add_argument(
        "--set-model-registry-local-dir",
        type=Path,
        metavar="PATH",
        help="Set the local directory for model registries (e.g., /path/to/flexipipe-models). Registry files should be in registries/ subdirectory.",
    )
    config_parser.add_argument(
        "--set-model-registry-base-url",
        type=str,
        help="Set the base URL for remote model registries (e.g., https://raw.githubusercontent.com/org/repo/main/registries)",
    )
    config_parser.add_argument(
        "--set-model-hub-url",
        type=str,
        metavar="URL",
        help="Set the address of flexipipe-hub, where TEITOK's publish page sends models to be deposited",
    )
    config_parser.add_argument(
        "--set-model-registry-url",
        type=str,
        metavar="BACKEND:URL",
        help="Set a specific registry URL for a backend (format: backend:url, e.g., flexitag:https://example.com/registry.json)",
    )
    config_parser.add_argument(
        "--set-models-dir",
        type=Path,
        metavar="PATH",
        help="Set the models directory (where all backend models are stored)",
    )
    config_parser.add_argument(
        "--refresh-all-caches",
        action="store_true",
        help="Refresh all model caches at once (recommended when caches are outdated)",
    )
    config_parser.add_argument(
        "--set-default-backend",
        choices=get_backend_choices(),
        metavar="BACKEND",
        help="Set the default backend to use",
    )
    config_parser.add_argument(
        "--set-default-output-format",
        choices=["teitok", "conllu", "conllu-ne", "json"],
        metavar="FORMAT",
        help="Set the default output format (teitok, conllu, conllu-ne, or json)",
    )
    detector_choices = sorted(list_language_detectors().keys())
    config_parser.add_argument(
        "--set-language-detector",
        choices=detector_choices,
        metavar="DETECTOR",
        help="Set the default language detector backend (e.g., fasttext, none)",
    )
    config_parser.add_argument(
        "--set-default-tokenizer",
        type=str,
        metavar="TOKENIZER",
        help="Set the default tokenizer (e.g., 'flexitag', 'sentencepiece', 'udpipe:yo', or empty string to disable)",
    )
    config_parser.add_argument(
        "--set-default-segmenter",
        type=str,
        metavar="SEGMENTER",
        help="Set the default segmenter (e.g., 'flexitag', 'sentencepiece', 'udpipe:yo', or empty string to disable)",
    )
    config_parser.add_argument(
        "--set-default-normalizer",
        type=str,
        metavar="NORMALIZER",
        help="Set the default normalizer (e.g., 'hunspell', 'hunspell:en_US', or empty string to disable)",
    )
    config_parser.add_argument(
        "--set-use-reg-for-nlp",
        type=_str_to_bool,
        metavar="true|false",
        help="Set whether to use reg attribute instead of form for NLP processing when reg exists (true or false). When true, backends will use token.reg if available, otherwise token.form.",
    )
    config_parser.add_argument(
        "--set-default-create-implicit-mwt",
        type=_str_to_bool,
        metavar="true|false",
        help="Set whether to create implicit MWTs by default (true or false)",
    )
    config_parser.add_argument(
        "--set-default-writeback",
        type=_str_to_bool,
        metavar="true|false",
        help="Set whether to enable writeback by default (true or false)",
    )
    config_parser.add_argument(
        "--set-auto-install-extras",
        type=_str_to_bool,
        metavar="true|false",
        help="Automatically install missing optional extras when possible (true or false)",
    )
    config_parser.add_argument(
        "--set-prompt-install-extras",
        type=_str_to_bool,
        metavar="true|false",
        help="Prompt before installing optional extras when auto-install is disabled (true or false)",
    )
    config_parser.add_argument(
        "--set-default-download-model",
        type=_str_to_bool,
        metavar="true|false",
        help="Set whether to automatically download missing models by default (true or false)",
    )
    config_parser.add_argument(
        "--wizard",
        action="store_true",
        help="Run interactive configuration wizard",
    )
    config_parser.add_argument(
        "--download-language-model",
        action="store_true",
        help="Download or refresh the fastText language detection model",
    )
    config_parser.add_argument(
        "--show",
        action="store_true",
        help="Show current configuration",
    )
    config_parser.add_argument(
        "--output-format",
        choices=["text", "json"],
        default="text",
        help="Output format for --show (text or json)",
    )
    
    # install ---------------------------------------------------------------
    install_parser = subparsers.add_parser("install", help="Install optional backend dependencies or the wrapper script", parents=[parent_parser])
    add_logging_args(install_parser)
    install_parser.add_argument(
        "backends",
        nargs="+",
        metavar="BACKEND",
        help="Backend(s) to install (e.g., spacy, udapi, all), or 'wrapper' to install the flexipipe launcher script, or 'update' to upgrade flexipipe",
    )
    install_parser.add_argument(
        "--path",
        dest="wrapper_path",
        metavar="DIR",
        help="For 'flexipipe install wrapper': install the script into DIR (or DIR/flexipipe). Without this, you are prompted.",
    )
    install_parser.add_argument("--name", dest="model_name_as", metavar="NAME",
                        help="For 'flexipipe install model FILE': the name to install the package's model under")
    install_parser.add_argument("--backend", dest="model_backend", metavar="BACKEND",
                        help="For 'flexipipe install model FILE': the backend, when the package does not say")
    install_parser.add_argument("--force", action="store_true",
                                help="For 'flexipipe install model': replace a model that is already installed")
    
    # train ---------------------------------------------------------------
    train_parser = subparsers.add_parser("train", help="Train a model from training data", parents=[parent_parser])
    add_logging_args(train_parser)
    train_parser.add_argument(
        "--backend",
        choices=get_backend_choices_for_training(),
        default="flexitag",
        help="Backend to use for training (default: flexitag)",
    )
    train_parser.add_argument(
        "--train-data",
        type=Path,
        help="Training data file or directory (CoNLL-U format). For flexitag: directory containing *-ud-(train|dev|test).conllu files. For neural backends: file or directory with CoNLL-U data.",
    )
    train_parser.add_argument(
        "--dev-data",
        type=Path,
        help="Development/validation data file or directory (CoNLL-U format, for neural backends)",
    )
    train_parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for the trained model (optional for SpaCy; defaults to flexipipe models dir)",
    )
    train_parser.add_argument(
        "--name",
        default=None,
        help="Optional model name to store in metadata (defaults to treebank folder name for flexitag)",
    )
    train_parser.add_argument(
        "--include-dev",
        action="store_true",
        help="Include the dev split when building the vocabulary (in addition to train, for flexitag backend)",
    )
    train_parser.add_argument(
        "--tagpos",
        choices=["xpos", "upos", "utot", "auto"],
        default=None,
        help="Tag attribute to train on (default: auto-select, for flexitag backend)"
    )
    train_parser.add_argument(
        "--finetune",
        choices=["none", "accuracy", "speed", "balanced"],
        default="none",
        help="Run a lightweight grid search over tagger settings (accuracy, speed, balanced, or none; default: none). Available for flexitag and fastText backends.",
    )
    train_parser.add_argument(
        "--finetune-max-evals",
        type=int,
        default=50,
        help="Maximum number of hyperparameter evaluations during finetuning (default: 50, for fastText backend)",
    )
    # fastText-specific hyperparameters
    train_parser.add_argument(
        "--epoch",
        type=int,
        default=30,
        help="Number of training epochs (default: 30, for fastText backend)",
    )
    train_parser.add_argument(
        "--lr",
        type=float,
        default=0.5,
        help="Learning rate (default: 0.5, for fastText backend). Note: fastText uses higher learning rates (0.1-1.0) than deep neural networks because it's based on word2vec/skip-gram architecture. Typical range: 0.1-0.7. Lower values (0.01-0.1) may work for fine-tuning.",
    )
    train_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing model if it already exists (empties the output directory)",
    )
    train_parser.add_argument(
        "--word-ngrams",
        type=int,
        default=3,
        help="Word n-gram order (default: 3, for fastText backend)",
    )
    train_parser.add_argument(
        "--minn",
        type=int,
        default=3,
        help="Minimum character n-gram length (default: 3, for fastText backend)",
    )
    train_parser.add_argument(
        "--maxn",
        type=int,
        default=6,
        help="Maximum character n-gram length (default: 6, for fastText backend)",
    )
    train_parser.add_argument(
        "--dim",
        type=int,
        default=200,
        help="Dimension of word vectors (default: 200, for fastText backend)",
    )
    train_parser.add_argument(
        "--context-window",
        type=int,
        default=2,
        help="Context window size for token-level predictions (default: 2, for fastText backend)",
    )
    train_parser.add_argument(
        "--min-count",
        type=int,
        default=1,
        help="Minimum word count threshold (default: 1, for fastText backend)",
    )
    train_parser.add_argument(
        "--min-count-label",
        type=int,
        default=1,
        help="Minimum label count threshold (default: 1, for fastText backend)",
    )
    train_parser.add_argument(
        "--lr-warmup",
        type=int,
        default=0,
        help="Number of warmup epochs with lower learning rate (default: 0, disabled, for fastText backend)",
    )
    train_parser.add_argument(
        "--lr-warmup-ratio",
        type=float,
        default=0.1,
        help="Learning rate ratio during warmup (default: 0.1, i.e., 10%% of full lr, for fastText backend)",
    )
    train_parser.add_argument(
        "--nlpform",
        choices=["form", "reg"],
        default="form",
        help="Surface form to train on (default: original form). Use 'reg' to substitute Normalization/reg values when present.",
    )
    # Neural backend arguments
    train_parser.add_argument(
        "--model",
        help="Base model name for neural backends (e.g., 'en_core_web_sm' for SpaCy, 'bert-base-uncased' for Transformers). Note: For training, use --name to specify the name of the model being created.",
    )
    train_parser.add_argument(
        "--language",
        help="Language code for the model (stored in flexitag metadata and used by neural backends when required)",
    )
    train_parser.add_argument(
        "--ud-folder",
        type=str,
        default=None,
        help="Output folder for CoNLL-U files created from TEITOK corpora (useful for publishing as UD treebank). If specified, files are kept in this folder instead of a temporary directory.",
    )
    train_parser.add_argument(
        "--xpos",
        help="Attribute name(s) to use for xpos in TEITOK files (comma-separated, e.g., 'pos,msd'). Tried in order, falls back to 'xpos'.",
    )
    train_parser.add_argument(
        "--reg",
        help="Attribute name(s) to use for reg/normalization in TEITOK files (comma-separated, e.g., 'nform,fform'). Tried in order, falls back to 'reg' then 'form'.",
    )
    train_parser.add_argument(
        "--expan",
        help="Attribute name(s) to use for expan/expansion in TEITOK files (comma-separated, e.g., 'fform'). Tried in order, falls back to 'expan' then 'form'.",
    )
    train_parser.add_argument(
        "--lemma",
        help="Attribute name(s) to use for lemma in TEITOK files (comma-separated). Tried in order, falls back to 'lemma' then 'form'.",
    )
    train_parser.add_argument(
        "--trslit",
        help="Attribute name(s) to use for transliteration in TEITOK files (comma-separated, e.g., 'roman'). Exported as Translit= in CoNLL-U.",
    )
    train_parser.add_argument(
        "--pron",
        metavar="ATTR",
        help="flexitag: the TEITOK attribute holding a pronunciation (e.g. ORTOFON's 'phon'): learned per form and "
        "tag, with a light G2P for unknown forms (model_pron.json). 'reg': the pronunciation is in the reg / "
        "Normalization field of existing CoNLL-U splits.",
    )
    train_parser.add_argument(
        "--pron-g2p",
        choices=["light", "phonetisaurus"],
        default="light",
        help="With --pron: the G2P for forms not in the vocabulary — light (built in) or phonetisaurus "
        "(also trains model_pron.fst; needs Phonetisaurus and MITLM's estimate-ngram).",
    )
    train_parser.add_argument(
        "--pron-context",
        choices=["none", "next"],
        default="none",
        help="With --pron: 'next' — the pronunciation may depend on the next word (its first letter): "
        "assimilation across word boundaries in a narrow / realised transcription (tak → tag before a voiced "
        "sound). Leave it off (none) for broad transcriptions.",
    )
    train_parser.add_argument(
        "--pron-feats",
        metavar="FEATS",
        help="With --pron: the morphological features that tell pronunciations apart (comma list, e.g. "
        "'Case,Number'; default: all feats). Used at the form + upos + feats level.",
    )
    _add_corpus_config_args(train_parser)
    train_parser.add_argument(
        "--udpipe1-tokenizer",
        dest="udpipe1_tokenizer",
        help="Override UDPipe CLI tokenizer training options (e.g., 'epochs=50:early_stopping=1').",
    )
    train_parser.add_argument(
        "--udpipe1-tagger",
        dest="udpipe1_tagger",
        help="Override UDPipe CLI tagger training options.",
    )
    train_parser.add_argument(
        "--udpipe1-parser",
        dest="udpipe1_parser",
        help="Override UDPipe CLI parser training options.",
    )
    train_parser.add_argument(
        "--unicode-normalize",
        choices=["none", "NFC", "NFD"],
        default=None,
        help="Normalize training data to specified Unicode form (NFC, NFD, or none). Default: use config setting.",
    )
    train_parser.add_argument(
        "--unimorph-vocab",
        type=Path,
        help="Path to UniMorph vocabulary file (tab-separated: lemma\\tform\\tfeatures). For ClassLA backend.",
    )
    train_parser.add_argument(
        "--tagset-file",
        type=Path,
        help="Path to tagset.xml file for XPOS mapping (used with --unimorph-vocab). For ClassLA backend.",
    )
    train_parser.add_argument(
        "--wordvec-pretrain-file",
        type=Path,
        dest="wordvec_pretrain_file",
        help="Path to pretrain word embeddings file (.pt format). Bypasses automatic download. For ClassLA backend.",
    )
    train_parser.add_argument(
        "--max-steps",
        type=int,
        dest="max_steps",
        default=None,
        help="Maximum number of training steps/iterations. For fastText, this maps to --epoch. For ClassLA/Stanza, this is max_steps (default: 50000). For SpaCy, this sets training.iterations in config.",
    )
    train_parser.add_argument(
        "--patience",
        type=int,
        dest="patience",
        default=None,
        help="Early stopping patience: number of evaluations without improvement before stopping (default: 3 for ClassLA/Stanza). Set to 0 to disable. Not supported for fastText or flexitag.",
    )
    train_parser.add_argument(
        "--eval-interval",
        type=int,
        dest="eval_interval",
        default=None,
        help="Number of steps between evaluations (default: 100 for ClassLA/Stanza). Only applies to ClassLA/Stanza backends.",
    )
    
    # convert ------------------------------------------------------
    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert between formats: tagged files, treebanks (TEITOK to UD), or lexicons"
    )
    add_logging_args(convert_parser)
    convert_parser.add_argument(
        "--type",
        choices=["tagged", "treebank", "lexicon"],
        default="tagged",
        help="Type of conversion: 'tagged' (format conversion), 'treebank' (TEITOK to UD splits), 'lexicon' (external lexicon to vocabulary) (default: tagged)",
    )
    
    # Common arguments
    convert_parser.add_argument(
        "--input",
        "-i",
        help="Input file or directory (default: STDIN for tagged conversion)",
    )
    convert_parser.add_argument(
        "--output",
        "-o",
        help="Output file or directory (default: STDOUT for tagged conversion)",
    )
    
    # Arguments for tagged conversion (format conversion)
    convert_parser.add_argument(
        "--input-format",
        choices=["auto", "teitok", "conllu", "conllu-ne", "raw"],
        default="auto",
        help="Input format for tagged conversion (default: auto-detect)",
    )
    convert_parser.add_argument(
        "--output-format",
        "--output-form",
        choices=["teitok", "conllu", "conllu-ne", "json"],
        help="Output format for tagged conversion (required for --type tagged)",
    )
    convert_parser.add_argument(
        "--tasks",
        help="Comma-separated list of tasks to preserve in output (for tagged conversion)",
    )
    
    # Arguments for treebank conversion (prepare-ud)
    convert_parser.add_argument(
        "--backend",
        choices=get_backend_choices_for_training(),  # Convert uses same backends as training
        default=None,
        help="Target backend for training (sets required annotation filter). "
             "Default: export mode — only xpos/lemma from config (for partially annotated TEITOK like Ladino).",
    )
    convert_parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train split ratio for treebank conversion (default: 0.8)",
    )
    convert_parser.add_argument(
        "--dev-ratio",
        type=float,
        default=0.1,
        help="Dev split ratio for treebank conversion (default: 0.1)",
    )
    convert_parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Test split ratio for treebank conversion (default: 0.1)",
    )
    convert_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sentence splitting in treebank conversion (default: 42)",
    )
    convert_parser.add_argument(
        "--xpos",
        help="Comma-separated TEITOK attribute names for xpos fallback (for treebank conversion)",
    )
    convert_parser.add_argument(
        "--reg",
        help="Comma-separated TEITOK attribute names for reg fallback (for treebank conversion)",
    )
    convert_parser.add_argument(
        "--expan",
        help="Comma-separated TEITOK attribute names for expan fallback (for treebank conversion)",
    )
    convert_parser.add_argument(
        "--lemma",
        help="Comma-separated TEITOK attribute names for lemma fallback (for treebank conversion)",
    )
    convert_parser.add_argument(
        "--trslit",
        help="Comma-separated TEITOK attribute names for transliteration (for treebank conversion, e.g., 'roman')",
    )
    _add_corpus_config_args(convert_parser)
    
    # Arguments for lexicon conversion
    convert_parser.add_argument(
        "--tagset",
        help="Optional tagset.xml file for XPOS to UPOS+FEATS mapping (for lexicon conversion)",
    )
    convert_parser.add_argument(
        "--corpus",
        help="Optional corpus file (CoNLL-U or TEITOK XML) to extract XPOS tags for matching (for lexicon conversion)",
    )
    convert_parser.add_argument(
        "--default-count",
        type=int,
        default=1,
        help="Default count for lexicon entries (for lexicon conversion, default: 1)",
    )
    
    # benchmark -----------------------------------------------------------
    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Benchmark backend/model combinations on available treebanks",
        parents=[parent_parser],
    )
    benchmark_parser.add_argument(
        "--run",
        action="store_true",
        help="Run benchmark sweep across the selected languages/backends",
    )
    benchmark_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run benchmarks even if results already exist (use with --run)",
    )
    benchmark_parser.add_argument(
        "--download-models",
        action="store_true",
        help="Automatically download missing models when needed (use with --run)",
    )
    benchmark_parser.add_argument(
        "--test",
        action="store_true",
        help="Run a single backend/model evaluation for quick validation (can be used standalone like 'check' command)",
    )
    benchmark_parser.add_argument(
        "--show",
        action="store_true",
        help="Display stored benchmark results",
    )
    benchmark_parser.add_argument(
        "--average",
        action="store_true",
        help="Show averaged metrics across all treebanks for each backend/model (use with --show)",
    )
    benchmark_parser.add_argument(
        "--sort-by",
        choices=["upos", "xpos", "feats_partial", "featsp", "lemma", "uas", "las", "tokens_per_second", "tps"],
        default="upos",
        help="Sort results by this metric (default: upos). Use with --show.",
    )
    benchmark_parser.add_argument(
        "--languages",
        nargs="+",
        help="ISO codes of languages to benchmark, or 'all' for all available (default: auto-detect from treebanks)",
    )
    benchmark_parser.add_argument(
        "--language",
        help="Filter results by a single language ISO code (use with --show)",
    )
    benchmark_parser.add_argument(
        "--backends",
        nargs="+",
        help="List of backend names to benchmark (e.g., flexitag spacy stanza), or 'all' for all available",
    )
    benchmark_parser.add_argument(
        "--backend",
        help="Backend name (alternative to --backends for single backend). Example: --backend spacy",
    )
    benchmark_parser.add_argument(
        "--models",
        action="append",
        metavar="BACKEND=MODEL",
        help="Backend-to-model mapping (repeatable). Example: --models spacy=es_core_news_sm",
    )
    benchmark_parser.add_argument(
        "--model",
        help="Model name for --test command (alternative to --models BACKEND=MODEL). Example: --model en_core_news_sm",
    )
    benchmark_parser.add_argument(
        "--use-udapi-eval",
        action="store_true",
        help="Use udapi for evaluation (standardized CoNLL metrics). Default: auto-detect (use udapi if available and dependencies are present).",
    )
    benchmark_parser.add_argument(
        "--no-udapi-eval",
        action="store_true",
        help="Disable udapi evaluation, use flexipipe native evaluation instead.",
    )
    benchmark_parser.add_argument(
        "--treebank",
        action="append",
        help="Explicit treebank file(s) to benchmark (can repeat). Overrides discovery.",
    )
    benchmark_parser.add_argument(
        "--treebank-root",
        help="Root directory containing UD treebanks (for discovery mode).",
    )
    benchmark_parser.add_argument(
        "--treebanks-file",
        help="JSON catalog of treebank test files (language/id/path).",
    )
    benchmark_parser.add_argument(
        "--models-file",
        help="JSON catalog of available models (backend/model/language).",
    )
    benchmark_parser.add_argument(
        "--export-treebanks",
        nargs="?",
        const="__DEFAULT_TREEBANK__",
        help="Write discovered treebank catalog to the given JSON file (omit path to use the default benchmark directory).",
    )
    benchmark_parser.add_argument(
        "--export-models",
        nargs="?",
        const="__DEFAULT_MODEL__",
        help="Write discovered model catalog to the given JSON file (omit path to use the default benchmark directory). Use 'web' to write to web/models.json.",
    )
    benchmark_parser.add_argument(
        "--export-benchmark",
        help="Write benchmark results to the given JSON file. Use 'web' to write to web/benchmark.json.",
    )
    benchmark_parser.add_argument(
        "--list-treebanks",
        action="store_true",
        help="Show treebank catalog and exit (unless another action is specified).",
    )
    benchmark_parser.add_argument(
        "--list-tests",
        action="store_true",
        help="Show combined language coverage (treebanks vs. models) and exit unless another action is specified.",
    )
    benchmark_parser.add_argument(
        "--list-test",
        action="store_true",
        help=argparse.SUPPRESS,
        dest="list_tests",
    )
    add_udpipe_args(benchmark_parser)
    benchmark_parser.add_argument(
        "--tasks",
        help="Comma-separated task profile labels (e.g., tagging,parsing,ner).",
    )
    benchmark_parser.add_argument(
        "--mode",
        choices=["auto", "raw", "tokenized", "split"],
        default="auto",
        help="Evaluation mode: 'auto' (default, tokenized for CoNLL-U, raw for TEI), 'raw' (re-tokenize), 'tokenized' (preserve tokenization), 'split' (preserve MWTs).",
    )
    benchmark_parser.add_argument(
        "--unicode-normalize",
        choices=["none", "NFC", "NFD"],
        default=None,
        help="Unicode normalization form for benchmark evaluation (default: from config, or NFC). "
             "Applied to both gold standard and system output before comparison.",
    )
    benchmark_parser.add_argument(
        "--output-format",
        choices=["table", "json"],
        default="table",
        help="Output format for --show and listing commands (default: table). Use 'json' for machine-readable output.",
    )
    benchmark_parser.add_argument(
        "--debug-flexitag",
        action="store_true",
        help=argparse.SUPPRESS,  # Hide from help - internal use only
    )
    benchmark_parser.add_argument(
        "--debug-flexitag-model",
        help=argparse.SUPPRESS,  # Path to flexitag model for --debug-flexitag
    )
    benchmark_parser.add_argument(
        "--debug-flexitag-test",
        help=argparse.SUPPRESS,  # Path to test file for --debug-flexitag
    )
    benchmark_parser.add_argument(
        "--debug-flexitag-output",
        help=argparse.SUPPRESS,  # Output path for --debug-flexitag
    )
    benchmark_parser.add_argument(
        "--debug-flexitag-endlen",
        type=int,
        default=None,
        help=argparse.SUPPRESS,  # Override endlen for --debug-flexitag
    )
    benchmark_parser.add_argument(
        "--results-file",
        help="Path to benchmark results JSON file (default: ~/.flexipipe/benchmark_results.json)",
    )
    benchmark_parser.add_argument(
        "--output-dir",
        help="Directory to store intermediate benchmark artefacts.",
    )
    benchmark_parser.add_argument(
        "--limit-treebanks",
        type=int,
        default=None,
        help="Limit number of treebanks per language (useful for dry runs).",
    )
    benchmark_parser.add_argument(
        "--limit-jobs",
        type=int,
        default=None,
        help="Limit total benchmark jobs executed in this run.",
    )
    benchmark_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned jobs without executing them.",
    )
    
    return parser


def _parse_key_value_pairs(pairs: Optional[List[str]]) -> Dict[str, str]:
    """Parse KEY=VALUE arguments into a dictionary."""
    params: dict[str, str] = {}
    if not pairs:
        return params
    for item in pairs:
        if "=" not in item:
            raise SystemExit(f"Invalid parameter '{item}'. Expected KEY=VALUE.")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise SystemExit(f"Invalid parameter '{item}'. Key cannot be empty.")
        params[key] = value.strip()
    return params


def _load_and_merge_teitok_settings(
    args: argparse.Namespace,
    input_path: Optional[str],
) -> tuple[Optional[Any], dict[str, str]]:
    """
    Load TEITOK settings.xml and merge with CLI attribute mappings.
    
    Args:
        args: Command-line arguments
        input_path: Path to input file (used to search for settings.xml)
        
    Returns:
        Tuple of (TeitokSettings object or None, merged attribute mappings dict)
    """
    from .teitok_settings import load_teitok_settings, find_settings_xml
    
    # Determine settings.xml path
    settings_path = None
    teitok_mode = getattr(args, "teitok", False)
    
    if getattr(args, "teitok_settings", None):
        # Explicit path provided
        settings_path = Path(args.teitok_settings).expanduser()
    elif teitok_mode:
        # --teitok flag: search from current directory
        # find_settings_xml will prioritize tmp/cqpsettings.xml (merged settings)
        # over Resources/settings.xml
        found_path = find_settings_xml(Path.cwd())
        if found_path:
            settings_path = found_path
    elif input_path:
        # Search from input file location
        found_path = find_settings_xml(Path(input_path))
        if found_path:
            settings_path = found_path
    
    # Load settings
    settings = None
    if settings_path:
        settings = load_teitok_settings(settings_path=settings_path)
        # Apply --known-tags-only flag if specified (overrides settings.xml)
        if getattr(args, "known_tags_only", False):
            settings.known_tags_only = True
        # Only report success if settings.xml actually exists and was loaded
        if settings.settings_path and settings.settings_path.exists():
            if args.verbose or args.debug:
                print(f"[flexipipe] Loaded TEITOK settings from {settings.settings_path}", file=sys.stderr)
        elif teitok_mode:
            # --teitok was used but settings.xml not found
            if args.verbose or args.debug:
                print(f"[flexipipe] --teitok flag used but settings.xml not found at {settings_path}", file=sys.stderr)
    
    # write back under the names the corpus uses (@nform for reg, @tag for xpos …): teitok_names.py
    if settings is not None and input_path and str(input_path) != "-":
        from .corpus_models import corpus_root as _corpus_root
        from .teitok_names import adopt_corpus_names

        _adopted = adopt_corpus_names(settings, Path(str(input_path)), _corpus_root(settings.settings_path) if settings.settings_path else None)
        if _adopted and (args.verbose or args.debug):
            print("[flexipipe] the corpus's names: " + ", ".join(f"{k} as @{v}" for k, v in _adopted.items()), file=sys.stderr)

    # Parse CLI attribute mappings
    cli_attrs_map = _parse_attrs_map(getattr(args, "attrs_map", None))
    
    # Merge: CLI takes precedence, then settings.xml, then defaults
    merged_mappings = {}
    for attr_name in ["xpos", "reg", "expan", "lemma", "tokid"]:
        # Start with settings.xml mapping if available
        if settings:
            settings_mapping = settings.get_attribute_mapping(attr_name)
            # Convert list to comma-separated string for compatibility
            merged_mappings[attr_name] = ",".join(settings_mapping)
        else:
            # Use defaults
            from .teitok_settings import DEFAULT_ATTRIBUTE_MAPPINGS
            default_mapping = DEFAULT_ATTRIBUTE_MAPPINGS.get(attr_name, [attr_name])
            merged_mappings[attr_name] = ",".join(default_mapping)
        
        # CLI overrides settings
        if attr_name in cli_attrs_map:
            merged_mappings[attr_name] = cli_attrs_map[attr_name]
    # ... also in the settings object itself: the writeback (update_teitok) names attributes from it
    if settings and cli_attrs_map:
        settings.apply_cli_mappings(cli_attrs_map)

    return settings, merged_mappings


def _parse_attrs_map(attrs_map: Optional[List[str]]) -> Dict[str, str]:
    """
    Parse --attrs-map arguments into attribute mappings.
    
    Format: 'attr:value1,value2' (e.g., 'xpos:msd,pos' or 'reg:nform'), repeated for more
    attributes; several in one argument also work ('xpos:pos,reg:nform,expan:spa'): a
    comma-separated piece with a colon starts the next attribute (XML attribute names on
    tokens have no colon).
    Returns a dict mapping attribute names to comma-separated value lists.
    """
    mappings: dict[str, str] = {}
    if not attrs_map:
        return mappings
    items: List[str] = []
    for arg in attrs_map:
        for piece in arg.split(","):
            if ":" in piece or not items:
                items.append(piece)
            else:
                items[-1] += "," + piece
    for item in items:
        if ":" not in item:
            raise SystemExit(f"Invalid attrs-map '{item}'. Expected ATTR:VALUES (e.g., 'xpos:msd,pos').")
        attr, values = item.split(":", 1)
        attr = attr.strip().lower()
        values = values.strip()
        if not attr:
            raise SystemExit(f"Invalid attrs-map '{item}'. Attribute name cannot be empty.")
        if not values:
            raise SystemExit(f"Invalid attrs-map '{item}'. Values cannot be empty.")
        # Normalize attribute names
        if attr in ("xpos", "pos", "msd"):
            mappings["xpos"] = values
        elif attr in ("reg", "nform", "normalization"):
            mappings["reg"] = values
        elif attr in ("expan", "fform", "expansion"):
            mappings["expan"] = values
        elif attr in ("lemma", "lem"):
            mappings["lemma"] = values
        elif attr in ("trslit", "translit", "roman"):
            mappings["trslit"] = values
        elif attr in ("tokid", "id", "tokenid"):
            mappings["tokid"] = values
        else:
            raise SystemExit(f"Unknown attribute '{attr}' in attrs-map. Supported: xpos, reg, expan, lemma, trslit, tokid")
    return mappings


def _parse_stanza_model_spec(
    model_name: Optional[str],
    language: Optional[str],
    package: Optional[str],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Parse Stanza model specification.
    
    Supports:
    - --neural-model cs_cac -> language=cs, package=cac
    - --neural-language cs --stanza-package cac -> language=cs, package=cac
    - --neural-model cs -> language=cs, package=None
    
    Returns:
        (language, package, model_name) tuple
    """
    # If package is explicitly set, use it
    final_package = package

    # Normalize common prefix used in registries/docs (e.g., stanza_my).
    normalized_model = model_name
    if normalized_model and normalized_model.lower().startswith("stanza_"):
        normalized_model = normalized_model.split("_", 1)[1] or None

    # If model looks like lang_package (e.g., cs_cac, my_alt), use its package part
    # even when --language is provided.
    if normalized_model and "_" in normalized_model:
        parts = normalized_model.split("_", 1)
        if len(parts) == 2:
            lang_part, pkg_part = parts
            if len(lang_part) <= 3 and len(pkg_part) > 0:
                final_language = language or lang_part
                if not final_package:
                    final_package = pkg_part
                return (final_language, final_package, None)

    # If model is just a language code and --language is absent, treat it as language.
    if normalized_model and len(normalized_model) <= 3 and normalized_model.isalpha() and not language:
        return (normalized_model, final_package, None)

    # Fallback: keep explicit language and pass model_name only when language is absent.
    final_language = language
    final_model_name = normalized_model if normalized_model and not language else None

    return (final_language, final_package, final_model_name)


def _parse_classla_model_spec(
    model_name: Optional[str],
    language: Optional[str],
    package: Optional[str],
    type: Optional[str] = None,
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """
    Parse ClassLA model specification.
    
    Supports:
    - --model mk-standard -> language=mk, type=standard
    - --model sr-nonstandard -> language=sr, type=nonstandard
    - --model mk -> language=mk, type=standard (default)
    - --language mk --classla-type nonstandard -> language=mk, type=nonstandard
    
    Model names should be in format: lang-type (e.g., mk-standard, sr-nonstandard)
    since you need both language and type to download the model.
    
    Returns:
        (language, package, model_name, type) tuple
    """
    # If type is explicitly set, use it
    final_type = type or "standard"
    final_package = package  # Package is usually inferred from language
    
    # If model_name contains hyphen, try to parse as lang-type
    if model_name and "-" in model_name and not language:
        parts = model_name.split("-", 1)
        if len(parts) == 2:
            lang_part, type_part = parts
            if type_part in ("standard", "nonstandard"):
                # Format: lang-type (e.g., mk-standard, sr-nonstandard)
                final_language = lang_part
                final_type = type_part
                # Preserve the original model_name so the backend can use it if needed
                final_model_name = model_name
                return (final_language, final_package, final_model_name, final_type)
            elif len(lang_part) <= 3:
                # Format: lang-something (might be lang-package, treat as lang)
                final_language = lang_part
                final_model_name = None
                return (final_language, final_package, final_model_name, final_type)
    
    # If model_name is just a language code
    if model_name and len(model_name) <= 3 and not language:
        final_language = model_name
        final_model_name = None
        return (final_language, final_package, final_model_name, final_type)
    
    # Otherwise, use model_name as-is or language
    final_language = language
    final_model_name = model_name if model_name and not language else None
    
    return (final_language, final_package, final_model_name, final_type)


def _build_udpipe_backend_kwargs(args: argparse.Namespace) -> dict:
    """Gather UDPipe-specific backend kwargs from CLI args."""
    backend = getattr(args, "backend", None)
    if not backend or backend.lower() != "udpipe":
        return {}
    endpoint_url = getattr(args, "endpoint_url", None) or "https://lindat.mff.cuni.cz/services/udpipe/api/process"
    kwargs: dict[str, object] = {
        "endpoint_url": endpoint_url,
        "timeout": getattr(args, "timeout", 30.0),  # Use unified --timeout
        "log_requests": bool(getattr(args, "debug", False)),
    }
    model_name = getattr(args, "model", None)
    if model_name:
        kwargs["model"] = model_name
    # Use unified --params for REST backend parameters
    extra_params = _parse_key_value_pairs(getattr(args, "params", []))
    if extra_params:
        kwargs["extra_params"] = extra_params
    return kwargs


def _build_udmorph_backend_kwargs(args: argparse.Namespace) -> dict:
    """Gather UDMorph-specific backend kwargs from CLI args."""
    backend = getattr(args, "backend", None)
    if not backend or backend.lower() != "udmorph":
        return {}
    endpoint_url = getattr(args, "endpoint_url", None) or "https://lindat.mff.cuni.cz/services/teitok-live/udmorph/index.php?action=tag&act=tag"
    kwargs: dict[str, object] = {
        "endpoint_url": endpoint_url,
        "timeout": getattr(args, "timeout", 30.0),  # Use unified --timeout
        "log_requests": bool(getattr(args, "debug", False)),
    }
    model_name = getattr(args, "model", None)
    if model_name:
        entry = get_udmorph_model_entry(model_name)
        if not entry:
            print(
                f"[flexipipe] UDMorph model '{model_name}' is not available or not supported via the UDMorph backend. "
                "UDPIPE2-based models should be used with --backend udpipe.",
                file=sys.stderr
            )
            sys.exit(1)
        endpoint_override = entry.get("endpoint_url")
        if endpoint_override:
            kwargs["endpoint_url"] = endpoint_override
        kwargs["model"] = model_name
    # Use unified --params for REST backend parameters
    extra_params = _parse_key_value_pairs(getattr(args, "params", []))
    if extra_params:
        kwargs["extra_params"] = extra_params
    return kwargs


def _build_nametag_backend_kwargs(args: argparse.Namespace) -> dict:
    """Gather NameTag-specific backend kwargs from CLI args."""
    backend = getattr(args, "backend", None)
    if not backend or backend.lower() != "nametag":
        return {}
    endpoint_url = getattr(args, "endpoint_url", None) or "https://lindat.mff.cuni.cz/services/nametag/api/recognize"
    kwargs: dict[str, object] = {
        "endpoint_url": endpoint_url,
        "timeout": getattr(args, "timeout", 30.0),  # Use unified --timeout
        "log_requests": bool(getattr(args, "debug", False)),
        "version": getattr(args, "nametag_version", "3"),
    }
    model_name = getattr(args, "nametag_model", None) or getattr(args, "model", None)
    if model_name:
        kwargs["model"] = model_name
    language = getattr(args, "language", None)
    if language:
        kwargs["language"] = language
    # Use unified --params for REST backend parameters
    extra_params = _parse_key_value_pairs(getattr(args, "params", []))
    if extra_params:
        kwargs["extra_params"] = extra_params
    return kwargs


def _build_treetagger_backend_kwargs(args: argparse.Namespace) -> dict:
    """Gather TreeTagger-specific backend kwargs from CLI args."""
    backend = getattr(args, "backend", None)
    if not backend or backend.lower() != "treetagger":
        return {}

    extra_args = []
    for chunk in getattr(args, "treetagger_extra_args", []) or []:
        extra_args.extend(shlex.split(chunk))

    kwargs: dict[str, object] = {
        "model_name": getattr(args, "treetagger_model", None) or getattr(args, "model", None),
        "model_path": getattr(args, "treetagger_model_path", None),
        "binary": getattr(args, "treetagger_binary", None),
        "download_model": bool(getattr(args, "download_model", False)),
        "treetagger_extra_args": extra_args or None,
        "verbose": bool(getattr(args, "debug", False)),
    }
    language = getattr(args, "language", None)
    if language and not kwargs.get("model_name"):
        kwargs["language"] = language
    return {k: v for k, v in kwargs.items() if v is not None}


def _require_spacy_module():
    try:
        import spacy  # type: ignore
    except ImportError as exc:  # pragma: no cover - handled at runtime
        raise SystemExit(
            "SpaCy backend requires the optional 'spacy' extra. Install it with: pip install \"flexipipe[spacy]\""
        ) from exc
    return spacy


def _download_spacy_model(model_name: str) -> bool:
    spacy = _require_spacy_module()
    from spacy.cli import download as spacy_download  # type: ignore
    from .model_storage import get_backend_models_dir
    
    # Download to flexipipe directory
    spacy_dir = get_backend_models_dir("spacy")
    
    # Check if this is a HuggingFace model (contains /)
    if "/" in model_name:
        # Download from HuggingFace
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            print(f"[flexipipe] Error: HuggingFace model '{model_name}' requires 'huggingface_hub' package.")
            print(f"[flexipipe] Install it with: pip install huggingface_hub")
            return False
        
        model_path = spacy_dir / model_name.replace("/", "_")
        if model_path.exists():
            # Already downloaded
            print(f"[flexipipe] Model already exists at {model_path}")
            return True
        
        print(f"[flexipipe] Downloading SpaCy model from HuggingFace: '{model_name}'...")
        try:
            # Download to a temporary location first
            import tempfile
            temp_dir = tempfile.mkdtemp()
            try:
                downloaded_path = snapshot_download(model_name, cache_dir=temp_dir)
                # Copy to flexipipe directory
                import shutil
                shutil.copytree(downloaded_path, model_path, dirs_exist_ok=False)
                print(f"[flexipipe] Model downloaded to {model_path}")
                return True
            finally:
                # Clean up temp directory
                import shutil
                try:
                    shutil.rmtree(temp_dir)
                except Exception:
                    pass
        except Exception as exc:
            print(f"[flexipipe] Failed to download HuggingFace model '{model_name}': {exc}")
            return False
    
    # Standard SpaCy model download
    model_path = spacy_dir / model_name
    print(f"[flexipipe] Downloading spaCy model '{model_name}' to {spacy_dir}...")
    try:
        # SpaCy's download command installs to site-packages by default
        # We'll download it there first, then copy/link to our directory
        spacy_download(model_name)
        
        # Try to find the downloaded model and copy it to our directory
        try:
            import spacy.util
            downloaded_path = spacy.util.get_package_path(model_name)
            if downloaded_path and Path(downloaded_path).exists():
                import shutil
                if model_path.exists():
                    shutil.rmtree(model_path)
                # Copy the entire model directory, preserving all files including config.cfg
                shutil.copytree(downloaded_path, model_path, dirs_exist_ok=False)
                # Verify that config.cfg was copied
                if not (model_path / "config.cfg").exists():
                    print(f"[flexipipe] Warning: config.cfg not found after copying model. Model may be incomplete.")
                else:
                    print(f"[flexipipe] Copied model to {model_path}")
        except Exception as e:
            # If copying fails, that's okay - model is still available via spacy.load()
            print(f"[flexipipe] Note: Could not copy model to flexipipe directory: {e}")
            print(f"[flexipipe] Model is still available via standard SpaCy location")
    except SystemExit as exc:  # spaCy CLI may call sys.exit
        if exc.code not in (0, None):
            print(f"[flexipipe] Failed to download spaCy model '{model_name}'.")
            return False
    except Exception as exc:  # pragma: no cover - runtime feedback
        print(f"[flexipipe] Failed to download spaCy model '{model_name}': {exc}")
        return False
    return True


def _spacy_model_available(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    if Path(model_name).exists():
        return True
    
    # Check flexipipe models directory first
    try:
        from .model_storage import get_spacy_model_path
        flexipipe_model_path = get_spacy_model_path(model_name)
        if flexipipe_model_path and flexipipe_model_path.exists():
            return True
    except Exception:
        pass
    
    # Check standard spaCy location
    try:
        import importlib.util
        spec = importlib.util.find_spec(model_name)
        if spec is not None:
            return True
    except Exception:
        pass
    try:
        import spacy.util  # type: ignore
    except Exception:
        return False
    is_package = getattr(spacy.util, "is_package", None)
    if callable(is_package) and is_package(model_name):
        try:
            spacy.util.get_package_path(model_name)
            return True
        except (OSError, IOError, ImportError):
            return False
    try:
        package_path = spacy.util.get_package_path(model_name)
        return bool(package_path and Path(package_path).exists())
    except (OSError, IOError, ImportError):
        return False


def _ensure_spacy_model_available(model_name: str, *, auto_download: bool, allow_prompt: bool) -> None:
    if not model_name or Path(model_name).exists():
        return

    # Check flexipipe models directory first
    try:
        from .model_storage import get_spacy_model_path
        flexipipe_model_path = get_spacy_model_path(model_name)
        if flexipipe_model_path and flexipipe_model_path.exists():
            return
    except Exception:
        pass

    # Check standard spaCy location
    spacy = _require_spacy_module()
    is_package = getattr(spacy.util, "is_package", None)
    if callable(is_package) and is_package(model_name):
        return
    try:
        spacy.util.get_package_path(model_name)
        return
    except (OSError, IOError, ImportError):
        pass

    if auto_download:
        if _download_spacy_model(model_name):
            return
        raise SystemExit(
            f"Failed to download spaCy model '{model_name}'. Please install it manually (python -m spacy download {model_name})."
        )

    prompt_msg = f"spaCy model '{model_name}' is not installed. Download it now? [Y/n]: "
    if allow_prompt:
        answer = input(prompt_msg).strip().lower()
        if answer in ("", "y", "yes"):
            if _download_spacy_model(model_name):
                return
            raise SystemExit(
                f"Failed to download spaCy model '{model_name}'. Please install it manually."
            )
        raise SystemExit(
            f"spaCy model '{model_name}' is required but not installed. "
            "Install it manually or rerun the command with --download-model."
        )

    raise SystemExit(
        f"spaCy model '{model_name}' is required but not installed, and prompting is not possible. "
        "Re-run with --download-model to fetch it automatically."
    )


def _prepare_spacy_model_if_needed(args: argparse.Namespace) -> None:
    backend = getattr(args, "backend", None)
    if not backend or backend.lower() != "spacy":
        return
    model_name = getattr(args, "model", None)
    if not model_name or Path(model_name).exists():
        return
    _ensure_spacy_model_available(
        model_name,
        auto_download=bool(getattr(args, "download_model", False)),
        allow_prompt=sys.stdin.isatty(),
    )


def _get_process_entries(args: argparse.Namespace) -> List[Tuple[Optional[Path], Optional[Path]]]:
    """
    When --input is a directory, return one (input_path, output_path) per file;
    when --input is a file, return one tuple; when stdin/inline, return one (None, None).
    output_path is set only when --output is a directory (for batch).
    """
    inp = getattr(args, "input", None)
    if not inp or inp in ("-", "<inline-data>"):
        return [(None, None)]
    path = Path(inp).expanduser().resolve()
    if not path.exists():
        return [(path, None)]  # let downstream report file not found
    if path.is_dir():
        glob_pattern = getattr(args, "input_glob", "*.xml")
        files = sorted(path.glob(glob_pattern))
        if not files:
            return []  # caller will error
        out = getattr(args, "output", None)
        output_dir = Path(out).expanduser().resolve() if out and Path(out).expanduser().resolve().is_dir() else None
        return [(f, (output_dir / f.name) if output_dir else None) for f in files]
    return [(path, None)]


def run_tag(args: argparse.Namespace) -> int:
    import copy as _copy
    _args_as_given = _copy.copy(args)   # per-file runs of a directory start from these (see below)
    # Apply defaults from config if not specified
    from .model_storage import get_default_backend, get_default_output_format, get_default_create_implicit_mwt, get_default_writeback, get_default_download_model, get_unicode_normalization
    from .doc import Document
    from .language_mapping import get_language_metadata
    from .unicode_utils import normalize_unicode
    from .session_tracker import create_session, update_session, delete_session
    
    # Create session for tracking
    session = None
    try:
        session = create_session(
            command="process",
            backend=getattr(args, "backend", None),
            model=getattr(args, "model", None),
            language=getattr(args, "language", None),
            input_file=getattr(args, "input", None),
            output_file=getattr(args, "output", None),
        )
    except Exception:
        # If session creation fails, continue anyway (non-critical)
        pass
    
    # Get Unicode normalization form (from args or config, default NFC)
    unicode_normalize = getattr(args, "unicode_normalize", None)
    if unicode_normalize is None:
        unicode_normalize = get_unicode_normalization()
    output_unicode_normalize = getattr(args, "output_unicode_normalize", None)
    if output_unicode_normalize is None:
        output_unicode_normalize = get_unicode_normalization()
    
    # Debug output for normalization settings
    if args.debug:
        print(f"[flexipipe] DEBUG: Input Unicode normalization: {unicode_normalize}", file=sys.stderr)
        print(f"[flexipipe] DEBUG: Output Unicode normalization: {output_unicode_normalize}", file=sys.stderr)
    
    profile = _corpus_profile_from_args(args) if getattr(args, "config", None) else None

    application_path = getattr(args, "application", None)
    if application_path:
        from .profile_config import load_application_profile, apply_application_profile_defaults

        application_profile = load_application_profile(Path(application_path))
        apply_application_profile_defaults(args, application_profile)

    from .task_routing import routes_from_args

    try:
        args._task_routes = routes_from_args(args)
    except ValueError as exc:
        print(f"[flexipipe] Error: {exc}", file=sys.stderr)
        return 1
    if "normalize" in args._task_routes and not getattr(args, "normalizer", None):
        _nb, _nm = args._task_routes["normalize"]
        args.normalizer = _nb + (f":{_nm}" if _nm else "")

    manifest_path = getattr(args, "manifest", None)
    if manifest_path:
        from .profile_config import load_model_manifest, apply_model_manifest_defaults

        model_manifest = load_model_manifest(Path(manifest_path))
        apply_model_manifest_defaults(args, model_manifest)

    _apply_process_profile_defaults(args, profile)

    backend_type = args.backend
    if backend_type:
        setattr(args, "_backend_explicit", True)
    # a model given (command line, manifest, profile) — not one auto-selection picks later
    setattr(args, "_model_given", bool(getattr(args, "model", None)))
    if not backend_type and getattr(args, "model", None):
        if _looks_like_transformers_model(args.model):
            args.backend = "transformers"
            backend_type = "transformers"
            setattr(args, "_backend_explicit", True)
    if args.backend is None:
        default_backend = get_default_backend()
        if default_backend:
            args.backend = default_backend
            backend_type = default_backend
    
    auto_selected = False
    teitok_settings_obj: Optional[TeitokSettings] = None
    merged_attrs_map: dict[str, str] = _parse_attrs_map(getattr(args, "attrs_map", None))

    # Parse tasks as requested by the user (for header/reporting),
    # before adding mandatory defaults. If --tasks was not provided,
    # leave header_tasks_for_run as None so downstream code can fall
    # back to heuristic detection.
    raw_tasks_arg = getattr(args, "tasks", None)
    try:
        if raw_tasks_arg is None:
            requested_tasks = _default_tasks_for_backend(getattr(args, "backend", None))
        else:
            requested_tasks = _parse_tasks_argument(raw_tasks_arg)
    except ValueError as exc:
        print(f"[flexipipe] {exc}", file=sys.stderr)
        return 1
    header_tasks_for_run: Optional[set[str]] = None
    if raw_tasks_arg is not None:
        header_tasks_for_run = set(requested_tasks)

    # Optional: strip specific annotation layers from the result document
    strip_tasks: set[str] = set()
    strip_arg = getattr(args, "strip_tags", None)
    if strip_arg:
        try:
            strip_tasks = _parse_tasks_argument(strip_arg)
        except ValueError as exc:
            print(f"[flexipipe] {exc}", file=sys.stderr)
            return 1
    mandatory_missing = (TASK_MANDATORY - {"segment"} if getattr(args, "_skip_segment_task", False) else TASK_MANDATORY) - requested_tasks
    if mandatory_missing:
        if args.verbose or args.debug:
            missing_list = ", ".join(sorted(mandatory_missing))
            print(f"[flexipipe] Always including mandatory tasks: {missing_list}")
        requested_tasks.update(mandatory_missing)
    
    test_requested = bool(getattr(args, "test", False) or getattr(args, "dry_run", False))
    args.test = test_requested
    language_arg = getattr(args, "language", None)
    if isinstance(language_arg, str) and language_arg.strip().lower() == "auto":
        args.language = None
    elif isinstance(language_arg, str) and language_arg.strip():
        # Normalize language to canonical ISO (prefer iso_639_1, fall back to iso_639_3)
        lang_meta = get_language_metadata(language_arg)
        canonical_lang = (
            lang_meta.get("iso_639_1")
            or lang_meta.get("iso_639_3")
            or language_arg.strip().lower()
        )
        args.language = canonical_lang
        # Keep a display name for user messages
        args.language_name = lang_meta.get("primary_name") or language_arg
    output_explicit = args.output_format is not None
    writeback_explicit = args.writeback is not None
    if args.output_format is None:
        default_output_format = get_default_output_format()
        args.output_format = default_output_format if default_output_format else "teitok"
    args.output_format = _normalize_format_name(args.output_format)
    
    # Apply default create_implicit_mwt if not explicitly set
    if not args.create_implicit_mwt:
        args.create_implicit_mwt = get_default_create_implicit_mwt()
    
    # Apply default writeback if not explicitly set
    # Note: We'll auto-enable writeback when teitok-settings is detected later,
    # after we've loaded the settings and confirmed they exist
    if args.writeback is None:
        args.writeback = get_default_writeback()
    
    # Handle --example option
    example_name = getattr(args, "example", None)
    if example_name:
        if args.input not in (None, "-", "<inline-data>"):
            print("[flexipipe] Error: --example cannot be combined with --input.", file=sys.stderr)
            return 1
        if getattr(args, "data", None):
            print("[flexipipe] Error: --example cannot be combined with --data.", file=sys.stderr)
            return 1
        language = getattr(args, "language", None)
        
        # If language is not set, try to extract it from the model name
        if not language:
            model_name = getattr(args, "model", None)
            backend_type = getattr(args, "backend", None)
            
            if model_name and backend_type:
                backend_lower = backend_type.lower()
                
                # For ClassLA, model names are like "bg-standard" or "sr-nonstandard"
                # Extract both language and type from the model name
                if backend_lower == "classla":
                    if "-" in model_name:
                        parts = model_name.split("-", 1)
                        if len(parts) == 2:
                            lang_part, type_part = parts
                            if len(lang_part) <= 3:  # Valid language code
                                if type_part in ("standard", "nonstandard"):
                                    language = lang_part
                                    args.language = language
                                    # Set classla_type if not already set
                                    if not hasattr(args, "classla_type") or not getattr(args, "classla_type", None):
                                        args.classla_type = type_part
                                    if args.verbose or args.debug:
                                        print(f"[flexipipe] Extracted language '{language}' and type '{type_part}' from ClassLA model '{model_name}'", file=sys.stderr)
                                elif len(lang_part) <= 3:
                                    # Format: lang-something (might be lang-package, treat as lang only)
                                    language = lang_part
                                    args.language = language
                                    if args.verbose or args.debug:
                                        print(f"[flexipipe] Extracted language '{language}' from ClassLA model '{model_name}'", file=sys.stderr)
                
                # For other backends, try to look up language from model catalog
                elif model_name:
                    try:
                        from .model_catalog import build_unified_catalog
                        catalog = build_unified_catalog(use_cache=True, refresh_cache=False, verbose=False)
                        # Look for model in catalog
                        for entry in catalog.values():
                            if (entry.get("backend", "").lower() == backend_lower and 
                                entry.get("model", "").lower() == model_name.lower()):
                                model_lang = entry.get("language_iso")
                                if model_lang:
                                    language = model_lang
                                    args.language = language
                                    if args.verbose or args.debug:
                                        print(f"[flexipipe] Extracted language '{language}' from model '{model_name}' in catalog", file=sys.stderr)
                                    break
                    except Exception:
                        pass  # If catalog lookup fails, try model file
                    
                    # If still no language, try reading from model file directly (for flexitag models)
                    if not language and backend_lower == "flexitag":
                        try:
                            import json
                            # Try model_name as direct path first
                            model_path = Path(model_name)
                            if not model_path.exists() or not model_path.suffix == ".json":
                                # Try to find model in default locations
                                from .model_storage import get_models_dir
                                models_dir = get_models_dir("flexitag")
                                # Try as filename in models directory
                                candidate_path = models_dir / model_name
                                if candidate_path.exists() and candidate_path.suffix == ".json":
                                    model_path = candidate_path
                                elif not model_name.endswith(".json"):
                                    # Try adding .json extension
                                    candidate_path = models_dir / f"{model_name}.json"
                                    if candidate_path.exists():
                                        model_path = candidate_path
                            
                            if model_path.exists() and model_path.suffix == ".json":
                                with open(model_path, "r", encoding="utf-8") as f:
                                    model_data = json.load(f)
                                    metadata = model_data.get("metadata", {})
                                    model_lang = metadata.get("language") or metadata.get("lang")
                                    if model_lang:
                                        language = model_lang
                                        args.language = language
                                        if args.verbose or args.debug:
                                            print(f"[flexipipe] Extracted language '{language}' from flexitag model file '{model_path}'", file=sys.stderr)
                        except Exception:
                            pass  # If model file read fails, continue to error
        
        if not language:
            print("[flexipipe] Error: --example requires --language to be specified.", file=sys.stderr)
            return 1
        example_text = _load_example_text(example_name, language)
        if not example_text:
            print(f"[flexipipe] Error: Could not load example '{example_name}' for language '{language}'.", file=sys.stderr)
            return 1
        # Set as inline data
        args.data = [example_text]
        args.input = "<inline-data>"
    
    # If --input is not provided, check if STDIN has data
    inline_data_tokens = getattr(args, "data", None)
    inline_data_text = " ".join(inline_data_tokens).strip() if inline_data_tokens else ""
    # Normalize input text before processing
    if inline_data_text and unicode_normalize != "none":
        inline_data_text = normalize_unicode(inline_data_text, unicode_normalize) or ""
    
    # Try to extract language from model name before falling back to ALI
    if not getattr(args, "language", None):
        model_name = getattr(args, "model", None)
        backend_type_for_extraction = getattr(args, "backend", None) or backend_type
        
        if model_name and backend_type_for_extraction:
            backend_lower = backend_type_for_extraction.lower()
            
            # For ClassLA, model names are like "bg-standard" or "sr-nonstandard"
            # Extract both language and type from the model name
            if backend_lower == "classla":
                if "-" in model_name:
                    parts = model_name.split("-", 1)
                    if len(parts) == 2:
                        lang_part, type_part = parts
                        if len(lang_part) <= 3:  # Valid language code
                            if type_part in ("standard", "nonstandard"):
                                args.language = lang_part
                                # Set classla_type if not already set
                                if not hasattr(args, "classla_type") or not getattr(args, "classla_type", None):
                                    args.classla_type = type_part
                                if args.verbose or args.debug:
                                    print(f"[flexipipe] Extracted language '{lang_part}' and type '{type_part}' from ClassLA model '{model_name}'", file=sys.stderr)
                            elif len(lang_part) <= 3:
                                # Format: lang-something (might be lang-package, treat as lang only)
                                args.language = lang_part
                                if args.verbose or args.debug:
                                    print(f"[flexipipe] Extracted language '{lang_part}' from ClassLA model '{model_name}'", file=sys.stderr)
            
            # For other backends, try to look up language from model catalog
            elif model_name:
                try:
                    from .model_catalog import build_unified_catalog
                    catalog = build_unified_catalog(use_cache=True, refresh_cache=False, verbose=False)
                    # Look for model in catalog
                    for entry in catalog.values():
                        if (entry.get("backend", "").lower() == backend_lower and 
                            entry.get("model", "").lower() == model_name.lower()):
                            model_lang = entry.get("language_iso")
                            if model_lang:
                                args.language = model_lang
                                if args.verbose or args.debug:
                                    print(f"[flexipipe] Extracted language '{model_lang}' from model '{model_name}' in catalog", file=sys.stderr)
                                break
                except Exception:
                    pass  # If catalog lookup fails, continue to ALI
    
    # Try language detection early if we have inline data and no language specified
    if inline_data_text and not getattr(args, "language", None):
        detection_result = _maybe_detect_language(args, inline_data_text)
        if detection_result and not auto_selected:
            backend_type = _auto_select_model_for_language(args, backend_type)
            args.backend = backend_type
            auto_selected = True
    
    # For stdin input, read early to extract language from CoNLL-U (before model check)
    # This allows chaining: flexipipe ... | flexipipe ...
    read_from_stdin_early = (args.input == "-" or (args.input is None and not sys.stdin.isatty())) and not inline_data_text
    stdin_content_early = None
    if read_from_stdin_early and not getattr(args, "language", None):
        # Read stdin content to extract language from CoNLL-U comments
        stdin_content_early = sys.stdin.read()
        # Look for # language = ... in the content
        for line in stdin_content_early.split('\n'):
            if line.strip().startswith('#') and 'language' in line.lower() and '=' in line:
                match = re.match(r'#\s*language\s*=\s*(.+)', line, re.IGNORECASE)
                if match:
                    lang_from_input = match.group(1).strip()
                    if lang_from_input:
                        args.language = lang_from_input
                        if args.verbose or args.debug:
                            print(f"[flexipipe] Using language from input CoNLL-U: {lang_from_input}", file=sys.stderr)
                        break
    
    # A TEITOK file without --language: its language (teiHeader, else settings.xml) is needed here
    # already, for choosing the model — it is otherwise only read later, after this check
    if (
        not getattr(args, "language", None)
        and (getattr(args, "teitok", False) or (getattr(args, "input_format", None) or "").lower() == "teitok")
        and args.input
        and str(args.input).lower().endswith(".xml")
        and Path(args.input).is_file()
    ):
        from .teitok_status import document_language

        early_lang = document_language(args.input)
        if early_lang:
            args.language = early_lang
            if args.verbose or args.debug:
                print(f"[flexipipe] Using language {early_lang} (TEITOK document / settings.xml)", file=sys.stderr)

    # If no model was selected for a locked/explicit backend, try auto-selection once
    # But skip if backend was explicitly set - let the backend factory handle model selection from language
    model_name = getattr(args, "model", None)
    backend_explicit = getattr(args, "_backend_explicit", False)
    if backend_type and not model_name and not backend_explicit:
        if not auto_selected:
            backend_type = _auto_select_model_for_language(args, backend_type)
            args.backend = backend_type
            auto_selected = True
            model_name = getattr(args, "model", None)
        if backend_type and not model_name:
            # If backend is unavailable, surface that explicitly
            from .backend_registry import get_backend_status
            status = get_backend_status(backend_type)
            if not status.get("available", False):
                hint = status.get("install_hint") or ""
                msg = f"[flexipipe] Backend '{backend_type}' is not available (status={status.get('status') or 'unavailable'})."
                if hint:
                    msg += f" Install hint: {hint}"
                print(msg, file=sys.stderr)
            else:
                lang_display = getattr(args, "language", None)
                if not lang_display:
                    # Check if we're reading from stdin (chaining scenario)
                    is_stdin = args.input == "-" or (args.input is None and not sys.stdin.isatty())
                    if is_stdin:
                        print("[flexipipe] Unable to automatically detect the language and no language was specified.", file=sys.stderr)
                        print("[flexipipe] When chaining commands, ensure the first command outputs language in CoNLL-U comments (# language = ...).", file=sys.stderr)
                        print("[flexipipe] Alternatively, provide --language to specify the language explicitly.", file=sys.stderr)
                    else:
                        print("[flexipipe] Unable to automatically detect the language and no language was specified. Provide --language to specify the language explicitly.", file=sys.stderr)
                else:
                    print(f"[flexipipe] No available models found for language '{lang_display}'.", file=sys.stderr)
            return 1
    if inline_data_text:
        if args.input not in (None, "-", "<inline-data>"):
            print("Error: --data cannot be combined with --input.", file=sys.stderr)
            return 1
        args.input = args.input or "<inline-data>"
    
    note_source_path: Optional[str] = None
    if args.input not in (None, "-", "<inline-data>"):
        note_source_path = args.input
    
    if not inline_data_text and args.input is None:
        # Check if stdin is not a TTY (meaning it's piped/redirected)
        if not sys.stdin.isatty():
            args.input = "-"
        else:
            print("Error: No input specified. Provide --input <file> or pipe data to STDIN.", file=sys.stderr)
            return 1
    
    _process_entries = _get_process_entries(args)
    if not _process_entries:
        print("[flexipipe] No files matched. When --input is a directory, use --input-glob to specify a pattern (default: *.xml).", file=sys.stderr)
        return 1
    # Several files (--input a directory): each on its own, so one that fails does not stop the others;
    # the backend is loaded once and reused (avoids loading the model N times)
    if len(_process_entries) > 1:
        _backend_cache: dict = {}
        _failed = []
        for _inp, _out in _process_entries:
            _one = _copy.copy(_args_as_given)
            _one._backend_cache = _backend_cache
            _one.input = str(_inp)
            if _out is not None:
                _one.output = str(_out)
            try:
                _rc = run_tag(_one)
            except Exception as _exc:   # a file the pipeline cannot handle: reported, the others go on
                print(f"[flexipipe] {_inp}: {_exc}", file=sys.stderr)
                _rc = 1
            if _rc != 0:
                _failed.append(str(_inp))
        if _failed:
            print(f"[flexipipe] {len(_failed)} of {len(_process_entries)} files failed: " + ", ".join(_failed),
                  file=sys.stderr)
            return 1
        return 0
    for _inp, _out in _process_entries:
        if _inp is not None:
            args.input = str(_inp)
        if _out is not None:
            args.output = str(_out)
        # Handle stdin (reuse content if already read for language extraction)
        read_from_stdin = (args.input == "-") and not inline_data_text
        stdin_content = stdin_content_early if stdin_content_early is not None else None
    
        input_format = _normalize_format_name(args.input_format)
        if inline_data_text:
            input_format = "raw"
    
        if input_format == "auto" and not inline_data_text:
            if read_from_stdin:
                # For stdin, we need to read the content first to detect format
                # But we can't rewind stdin, so we'll read it all and use it
                if stdin_content is None:
                    stdin_content = sys.stdin.read()
                # Create a temporary approach: try to detect from content
                sample = stdin_content[:4096] if len(stdin_content) > 4096 else stdin_content
                stripped = sample.lstrip()
                if "<tok" in sample or "<TEI" in sample or stripped.startswith("<TEI"):
                    input_format = "teitok"
                else:
                    for line in sample.splitlines():
                        stripped_line = line.strip()
                        if not stripped_line:
                            continue
                        if stripped_line.startswith("#"):
                            if stripped_line.startswith("# text") or stripped_line.startswith("# sent_id") or stripped_line.startswith("# newdoc"):
                                input_format = "conllu"
                                break
                            continue
                        if "\t" in stripped_line and len(stripped_line.split("\t")) >= 10:
                            input_format = "conllu"
                            break
        if inline_data_text:
            input_format = "raw"
        elif input_format == "auto":
            if read_from_stdin:
                input_format = "raw"
            else:
                input_format = detect_input_format(args.input)
                if args.debug or args.verbose:
                    print(f"[flexipipe] detected input format: {input_format}")

        if args.debug or args.verbose:
            destination = args.output if args.output else "stdout"
            if inline_data_text:
                input_source = "<inline data>"
            else:
                input_source = "stdin" if read_from_stdin else args.input
            print(f"[flexipipe] treating {input_source} -> {destination}")

        detection_attempted = False
        detection_result = None
        detection_source_text: Optional[str] = None
        validator_source_doc: Optional[Document] = None

        input_entry = None
        if not inline_data_text:
            input_entry = io_registry.get_input(input_format)

        if (not output_explicit) and (input_format == "teitok" or getattr(args, "test", False)):
            args.output_format = "teitok"

        if args.test and input_format != "teitok":
            if args.verbose or args.debug:
                print("[flexipipe] --test is currently supported for TEITOK writeback only; ignoring for this input format.", file=sys.stderr)
            args.test = False

        if inline_data_text:
            input_format = "raw"
            detection_source_text = inline_data_text
            detection_attempted = True
            # Only try detection again if we don't already have a language (from earlier detection)
            if not getattr(args, "language", None):
                detection_result = _maybe_detect_language(args, detection_source_text)
                if detection_result and not auto_selected:
                    backend_type = _auto_select_model_for_language(args, backend_type)
                    args.backend = backend_type
                    auto_selected = True
            else:
                detection_result = None
            backend_type = getattr(args, "backend", None) or "flexitag"
            segment_locally = backend_type == "flexitag" or bool(getattr(args, "pretokenize", False))
            tokenize_locally = segment_locally and backend_type != "treetagger"
            doc = Document.from_plain_text(
                inline_data_text,
                doc_id="",
                segment=segment_locally,
                tokenize=tokenize_locally,
            )
            # For treetagger, clear any whitespace-split tokens so maybe_apply_tokenization can properly tokenize
            if backend_type == "treetagger" and not tokenize_locally:
                for sent in doc.sentences:
                    sent.tokens = []
            doc.meta.setdefault("source", "inline-data")
            # Normalize document encoding
            if unicode_normalize != "none":
                doc.normalize_unicode(unicode_normalize)
        elif input_entry:
            stdin_payload = stdin_content if read_from_stdin else None
            doc = input_entry.load(args=args, stdin_content=stdin_payload)
            # Normalize document encoding
            if unicode_normalize != "none":
                doc.normalize_unicode(unicode_normalize)
            if not read_from_stdin and args.input not in (None, "-"):
                note_source_path = note_source_path or args.input
            elif read_from_stdin:
                doc.meta.setdefault("source", "stdin")
                # When piping, extract backend info from CoNLL-U headers
                # Check for backend-specific model attributes (udpipe_model, nametag_model, etc.)
                if "_file_level_attrs" in doc.meta:
                    file_attrs = doc.meta["_file_level_attrs"]
                    for key in file_attrs.keys():
                        if key.endswith("_model"):
                            backend_name = key.replace("_model", "").lower()
                            if backend_name in ["udpipe", "nametag", "udmorph", "treetagger"]:
                                if "_backends_used" not in doc.meta:
                                    doc.meta["_backends_used"] = []
                                if backend_name not in doc.meta["_backends_used"]:
                                    doc.meta["_backends_used"].append(backend_name)
                # Also check document.attrs for model info
                for key in doc.attrs.keys():
                    if key.endswith("_model"):
                        backend_name = key.replace("_model", "").lower()
                        if backend_name in ["udpipe", "nametag", "udmorph", "treetagger"]:
                            if "_backends_used" not in doc.meta:
                                doc.meta["_backends_used"] = []
                            if backend_name not in doc.meta["_backends_used"]:
                                doc.meta["_backends_used"].append(backend_name)
            detection_source_text = _document_to_plain_text(doc)
        elif input_format == "raw":
            if read_from_stdin:
                if stdin_content is None:
                    stdin_content = sys.stdin.read()
                raw_text = stdin_content
            else:
                from .file_utils import read_text_file
                if args.debug:
                    raw_text, detected_encoding = read_text_file(Path(args.input), return_encoding=True)
                    print(f"[flexipipe] DEBUG: Detected file encoding: {detected_encoding}", file=sys.stderr)
                else:
                    raw_text = read_text_file(Path(args.input))
            # Normalize input text before processing
            if unicode_normalize != "none":
                if args.debug:
                    print(f"[flexipipe] DEBUG: Normalizing input text to {unicode_normalize}", file=sys.stderr)
                raw_text = normalize_unicode(raw_text, unicode_normalize) or ""
            elif args.debug:
                print(f"[flexipipe] DEBUG: Input text normalization: none", file=sys.stderr)
            detection_source_text = raw_text
            detection_attempted = True
            detection_result = _maybe_detect_language(args, detection_source_text)
            if not auto_selected:
                backend_type = _auto_select_model_for_language(args, backend_type)
                args.backend = backend_type
                auto_selected = True
        
            # Determine which backend to use (needed to decide on segmentation)
            backend_type = getattr(args, "backend", None)
            if not backend_type:
                backend_type = "flexitag"  # Default backend
        
            # For flexitag we always segment/tokenize. For other backends, only do so when --pretokenize is requested.
            # Exception: treetagger needs tokenization but we'll let maybe_apply_tokenization handle it
            # (so we don't create whitespace-split tokens that would prevent proper tokenization)
            segment_locally = backend_type == "flexitag" or bool(getattr(args, "pretokenize", False))
            tokenize_locally = segment_locally and backend_type != "treetagger"

            doc = Document.from_plain_text(
                raw_text,
                doc_id="",
                segment=segment_locally,
                tokenize=tokenize_locally,
            )
        
            # For treetagger, clear any whitespace-split tokens so maybe_apply_tokenization can properly tokenize
            if backend_type == "treetagger" and not tokenize_locally:
                for sent in doc.sentences:
                    sent.tokens = []
            # Normalize document encoding
            if unicode_normalize != "none":
                doc.normalize_unicode(unicode_normalize)
            assign_doc_id_from_path(doc, args.input if not read_from_stdin else None)
            if not read_from_stdin and args.input not in (None, "-"):
                note_source_path = note_source_path or args.input
                doc.meta.setdefault("source_path", args.input)
            elif read_from_stdin:
                doc.meta.setdefault("source", "stdin")
        else:
            # TEITOK XML input
            if read_from_stdin:
                if stdin_content is None:
                    stdin_content = sys.stdin.read()
                # For TEI, we need to pass the content to load_teitok
                # Check if load_teitok accepts content or only file paths
                from io import StringIO
                import tempfile
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.xml', delete=False) as tmp:
                    tmp.write(stdin_content)
                    tmp_path = tmp.name
                try:
                    # Check if file has tokens
                    from .teitok import teitok_has_tokens
                    from .teitok_writeback_xt import (
                        apply_teitok_layout_meta,
                        nlp_plaintext_for_flexipipe,
                        teitok_layout_options_from_args,
                    )
                    has_tokens = teitok_has_tokens(tmp_path)
                
                    if not has_tokens:
                        if not args.tokenize:
                            print(
                                f"Error: TEITOK XML file has no <tok> elements. "
                                f"Use --tokenize to enable tokenization mode.",
                                file=sys.stderr
                            )
                            return 1
                        # Extract plain text using same logic as insert_tokens so backend and writeback match
                        textnode_xpath = getattr(args, "textnode", ".//text")
                        include_notes = getattr(args, "textnotes", False)
                        raw_text, _xt_session = nlp_plaintext_for_flexipipe(
                            tmp_path,
                            writeback_engine=getattr(args, "writeback_engine", "auto"),
                            textnode_xpath=textnode_xpath,
                            include_notes=include_notes,
                            rejoin_linebreaks=getattr(args, "rejoin_linebreaks", True),
                            unicode_normalize=unicode_normalize,
                            **teitok_layout_options_from_args(args),
                        )
                        # Normalize input text before processing (not on xmltokenizer path)
                        if _xt_session is None and unicode_normalize != "none":
                            raw_text = normalize_unicode(raw_text, unicode_normalize) or ""
                        from .punctuation_split import maybe_prepare_nlp_plaintext_for_backend

                        surface_nlp = raw_text
                        udpipe_nlp, _punct_pre = maybe_prepare_nlp_plaintext_for_backend(
                            raw_text,
                            parsed=getattr(args, "_parsed_options", None),
                            xt_session=_xt_session,
                        )
                        if args.debug:
                            print(f"[flexipipe] Extracted raw text from TEITOK XML (xpath={textnode_xpath}, include_notes={include_notes}):")
                            print("=" * 80)
                            print(surface_nlp if _punct_pre else udpipe_nlp)
                            if _punct_pre and udpipe_nlp != surface_nlp:
                                print(
                                    "[flexipipe] UDPipe input (punctuation-split):",
                                    file=sys.stderr,
                                )
                                print(udpipe_nlp, file=sys.stderr)
                            print("=" * 80)
                        # Store original input path for potential writeback
                        original_input_path = tmp_path
                        # Treat as raw text input
                        detection_source_text = surface_nlp
                        # Note: Language detection will happen later after checking settings.xml
                        # We don't set detection_attempted here so that settings.xml can be checked first
                    
                        # Determine which backend to use (needed to decide on segmentation)
                        backend_type = getattr(args, "backend", None)
                        if not backend_type:
                            backend_type = "flexitag"  # Default backend
                    
                        # Treat extracted text as raw input - let the backend handle segmentation/tokenization
                        # For flexitag we always segment/tokenize. For other backends, only do so when --pretokenize is requested.
                        # Exception: treetagger needs tokenization but we'll let maybe_apply_tokenization handle it
                        segment_locally = backend_type == "flexitag" or bool(getattr(args, "pretokenize", False))
                        tokenize_locally = segment_locally and backend_type != "treetagger"
                    
                        if _xt_session is not None:
                            from .teitok_writeback_xt import document_from_xmltokenizer_nlp_plaintext

                            doc = document_from_xmltokenizer_nlp_plaintext(udpipe_nlp)
                        else:
                            doc = Document.from_plain_text(
                                udpipe_nlp,
                                doc_id="",
                                segment=segment_locally,
                                tokenize=tokenize_locally,
                            )
                        doc.meta["_teitok_extracted_nlp"] = surface_nlp
                        doc.meta["_teitok_attr_map"] = dict(merged_attrs_map)
                        if _punct_pre:
                            doc.meta["_teitok_nlp_udpipe"] = udpipe_nlp
                            doc.meta["_punctuation_split"] = "pre"
                        if _xt_session is not None:
                            doc.meta["_xt_session"] = _xt_session
                        apply_teitok_layout_meta(doc, args)
                        # For treetagger, clear any whitespace-split tokens so maybe_apply_tokenization can properly tokenize
                        if backend_type == "treetagger" and not tokenize_locally:
                            for sent in doc.sentences:
                                sent.tokens = []
                        # Do not NFC token forms when xmltokenizer writeback owns alignment —
                        # forms must stay byte-identical to session.nlp_plaintext.
                        if unicode_normalize != "none" and _xt_session is None:
                            doc.normalize_unicode(unicode_normalize)
                        doc.meta["original_input_path"] = original_input_path
                        doc.meta.setdefault("source_path", original_input_path)
                        if read_from_stdin:
                            doc.meta.setdefault("source", "tei-stdin")
                        doc.meta["original_input_xpath"] = textnode_xpath
                        if not read_from_stdin:
                            assign_doc_id_from_path(doc, original_input_path)
                    
                        # Load TEITOK settings even when file has no tokens (needed for writeback and language)
                        # Note: For stdin, settings won't be available, but that's OK
                        if not read_from_stdin:
                            teitok_settings, merged_attrs_map = _load_and_merge_teitok_settings(args, tmp_path)
                            # the writeback names attributes from this map: now with the corpus's names (@tag for xpos …)
                            doc.meta["_teitok_attr_map"] = dict(merged_attrs_map)
                            if teitok_settings:
                                if not teitok_settings_obj:
                                    teitok_settings_obj = teitok_settings
                                if not writeback_explicit:
                                    args.writeback = True
                                if args.verbose or args.debug:
                                    print("[flexipipe] Loaded TEITOK settings for untokenized file", file=sys.stderr)
                                # Set language from settings.xml if not already set
                                if not getattr(args, "language", None):
                                    settings_lang = teitok_settings.get_language()
                                    if settings_lang:
                                        args.language = settings_lang
                                        if args.verbose or args.debug:
                                            print(f"[flexipipe] Using language from settings.xml: {settings_lang}", file=sys.stderr)
                    else:
                        # Load TEITOK settings and merge with CLI mappings
                        teitok_settings, merged_attrs_map = _load_and_merge_teitok_settings(args, tmp_path)
                        if teitok_settings:
                            if not teitok_settings_obj:
                                teitok_settings_obj = teitok_settings
                            if not writeback_explicit:
                                args.writeback = True
                        xpos_attr = merged_attrs_map.get("xpos")
                        reg_attr = merged_attrs_map.get("reg")
                        expan_attr = merged_attrs_map.get("expan")
                        lemma_attr = merged_attrs_map.get("lemma")
                        doc = _load_teitok_for_process(args, tmp_path, merged_attrs_map)
                        # Normalize document encoding
                        if unicode_normalize != "none":
                            doc.normalize_unicode(unicode_normalize)
                        # Auto-enable writeback if teitok-settings is detected and writeback not explicitly set
                        # Note: For stdin input, writeback is not supported, so we skip this
                        # Store settings for later language resolution
                        # (Language will be resolved after document is loaded to check teiHeader first)
                        detection_source_text = _document_to_plain_text(doc)
                finally:
                    # Always clean up temp file (stdin doesn't support writeback anyway)
                    os.unlink(tmp_path)
            else:
                # Check if file has tokens
                from .teitok import teitok_has_tokens
                from .teitok_writeback_xt import (
                    apply_teitok_layout_meta,
                    nlp_plaintext_for_flexipipe,
                    teitok_layout_options_from_args,
                )
                # Refuse inputs we cannot handle now, not after the NLP has run.
                from .teitok_writeback_xt import (
                    XmltokenizerWritebackError,
                    check_xmltokenizer_version,
                    refuse_existing_tokenization,
                )

                try:
                    # the engine as requested: under "auto" a tokenized file goes to
                    # the flexipipe engine, so only an explicit xmltokenizer counts
                    _engine_arg = (getattr(args, "writeback_engine", "auto") or "auto").strip().lower()
                    _engine = (
                        "xmltokenizer"
                        if getattr(args, "writeback", None) is not False
                        and _engine_arg in ("xmltokenizer", "xt")
                        else "other"
                    )
                    if _engine == "xmltokenizer":
                        check_xmltokenizer_version()
                    refuse_existing_tokenization(args.input, engine=_engine)
                except XmltokenizerWritebackError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    return 1
                has_tokens = teitok_has_tokens(args.input)
            
                if not has_tokens:
                    # Allow either explicit --tokenize or a tasks list that includes 'tokenize'
                    wants_tokenize = bool(getattr(args, "tokenize", False))
                    try:
                        if not wants_tokenize:
                            raw_tasks = getattr(args, "tasks", None)
                            if raw_tasks is not None:
                                requested_for_header = _parse_tasks_argument(raw_tasks)
                                wants_tokenize = "tokenize" in requested_for_header
                    except Exception:
                        # Fall back to requiring --tokenize on parse errors
                        pass

                    if not wants_tokenize:
                        print(
                            f"Error: TEITOK XML file '{args.input}' has no <tok> elements. "
                            f"Use --tokenize or include 'tokenize' in --tasks to enable tokenization mode.",
                            file=sys.stderr
                        )
                        return 1
                    # Extract plain text using same logic as insert_tokens so backend and writeback match
                    textnode_xpath = getattr(args, "textnode", ".//text")
                    include_notes = getattr(args, "textnotes", False)
                    raw_text, _xt_session = nlp_plaintext_for_flexipipe(
                        args.input,
                        writeback_engine=getattr(args, "writeback_engine", "auto"),
                        textnode_xpath=textnode_xpath,
                        include_notes=include_notes,
                        rejoin_linebreaks=getattr(args, "rejoin_linebreaks", True),
                        unicode_normalize=unicode_normalize,
                        **teitok_layout_options_from_args(args),
                    )
                    _rejoin_meta = None
                    if _xt_session is None:
                        from .insert_tokens import get_rejoin_meta

                        _rejoin_meta = get_rejoin_meta(args.input)
                        if _rejoin_meta:
                            raw_text = _rejoin_meta.get("nlp_plaintext", raw_text)
                    from .punctuation_split import maybe_prepare_nlp_plaintext_for_backend

                    surface_nlp = raw_text
                    udpipe_nlp, _punct_pre = maybe_prepare_nlp_plaintext_for_backend(
                        raw_text,
                        parsed=getattr(args, "_parsed_options", None),
                        xt_session=_xt_session,
                    )
                    if args.debug:
                        src = "xmltokenizer nlp_plaintext" if _xt_session else "flexipipe extract"
                        print(
                            f"[flexipipe] Extracted NLP text from TEITOK XML ({src}, "
                            f"xpath={textnode_xpath}, include_notes={include_notes}):"
                        )
                        print("=" * 80)
                        print(surface_nlp if _punct_pre else udpipe_nlp)
                        if _punct_pre and udpipe_nlp != surface_nlp:
                            print(
                                "[flexipipe] UDPipe input (punctuation-split):",
                                file=sys.stderr,
                            )
                            print(udpipe_nlp, file=sys.stderr)
                        print("=" * 80)
                    # Treat as raw text input
                    detection_source_text = surface_nlp
                    # Note: Language detection will happen later after checking settings.xml
                    # We don't set detection_attempted here so that settings.xml can be checked first
                
                    # Determine which backend to use (needed to decide on segmentation)
                    backend_type = getattr(args, "backend", None)
                    if not backend_type:
                        backend_type = "flexitag"  # Default backend
                
                    # Treat extracted text as raw input - let the backend handle segmentation/tokenization
                    # For flexitag we always segment/tokenize. For other backends, only do so when --pretokenize is requested.
                    # Exception: treetagger needs tokenization but we'll let maybe_apply_tokenization handle it
                    segment_locally = backend_type == "flexitag" or bool(getattr(args, "pretokenize", False))
                    tokenize_locally = segment_locally and backend_type != "treetagger"
                
                    if _xt_session is not None:
                        from .teitok_writeback_xt import document_from_xmltokenizer_nlp_plaintext

                        doc = document_from_xmltokenizer_nlp_plaintext(udpipe_nlp)
                    else:
                        doc = Document.from_plain_text(
                            udpipe_nlp,
                            doc_id="",
                            segment=segment_locally,
                            tokenize=tokenize_locally,
                        )
                    doc.meta["_teitok_extracted_nlp"] = surface_nlp
                    doc.meta["_teitok_attr_map"] = dict(merged_attrs_map)
                    if _punct_pre:
                        doc.meta["_teitok_nlp_udpipe"] = udpipe_nlp
                        doc.meta["_punctuation_split"] = "pre"
                    if _xt_session is not None:
                        doc.meta["_xt_session"] = _xt_session
                    apply_teitok_layout_meta(doc, args)
                    if _xt_session is None and _rejoin_meta:
                        doc.meta["_teitok_rejoin_meta"] = _rejoin_meta
                        doc.meta["_teitok_block_nlp_ranges"] = _rejoin_meta.get(
                            "block_nlp_ranges", []
                        )
                        doc.meta["_teitok_block_display_ranges"] = _rejoin_meta.get(
                            "block_display_ranges", []
                        )
                    # Store original input path in doc metadata for writeback
                    doc.meta["original_input_path"] = args.input
                    doc.meta["original_input_xpath"] = textnode_xpath
                    doc.meta.setdefault("source_path", args.input)
                    assign_doc_id_from_path(doc, args.input)
                    note_source_path = note_source_path or args.input
                
                    # Load TEITOK settings even when file has no tokens (needed for writeback and language)
                    teitok_settings, merged_attrs_map = _load_and_merge_teitok_settings(args, args.input)
                    # the writeback names attributes from this map: now with the corpus's names (@tag for xpos …)
                    doc.meta["_teitok_attr_map"] = dict(merged_attrs_map)
                    if teitok_settings:
                        if not teitok_settings_obj:
                            teitok_settings_obj = teitok_settings
                        if not writeback_explicit:
                            args.writeback = True
                        if args.verbose or args.debug:
                            print("[flexipipe] Loaded TEITOK settings for untokenized file", file=sys.stderr)
                        # Set language from settings.xml if not already set
                        if not getattr(args, "language", None):
                            settings_lang = teitok_settings.get_language()
                            if settings_lang:
                                args.language = settings_lang
                                if args.verbose or args.debug:
                                    print(f"[flexipipe] Using language from settings.xml: {settings_lang}", file=sys.stderr)
                else:
                    # Load TEITOK settings and merge with CLI mappings
                    teitok_settings, merged_attrs_map = _load_and_merge_teitok_settings(args, args.input)
                    if teitok_settings:
                        if not teitok_settings_obj:
                            teitok_settings_obj = teitok_settings
                        if not writeback_explicit:
                            args.writeback = True
                    xpos_attr = merged_attrs_map.get("xpos")
                    reg_attr = merged_attrs_map.get("reg")
                    expan_attr = merged_attrs_map.get("expan")
                    lemma_attr = merged_attrs_map.get("lemma")
                    doc = _load_teitok_for_process(args, args.input, merged_attrs_map)
                    # Normalize document encoding
                    if unicode_normalize != "none":
                        doc.normalize_unicode(unicode_normalize)
                    # Auto-enable writeback if teitok-settings is detected and writeback not explicitly set
                    # Only enable if settings.xml actually exists (we're in a TEITOK project)
                    if args.writeback is None and teitok_settings and teitok_settings.settings_path and teitok_settings.settings_path.exists():
                        args.writeback = True
                        if args.verbose or args.debug:
                            print("[flexipipe] Auto-enabled writeback mode (TEITOK settings.xml found)", file=sys.stderr)
                    # Store settings for later language resolution
                    # (Language will be resolved after document is loaded to check teiHeader first)
            detection_source_text = _document_to_plain_text(doc)
        if args.debug:
            sent_count = len(doc.sentences)
            tok_count = sum(len(sent.tokens) for sent in doc.sentences)
            print(f"[flexipipe] loaded document: sentences={sent_count} tokens={tok_count}")

        if not detection_attempted:
            # Language resolution priority:
            # 1. CLI --language (already checked)
            # 2. Document metadata (from teiHeader)
            # 3. TEITOK settings.xml (if available)
            # 4. Language detection
        
            # Check document metadata first (from teiHeader)
            # teiHeader language takes priority over settings.xml
            doc_lang = None
        
            # First, try to extract language from TEI header's profileDesc/langUsage/language
            if input_format == "teitok" and args.input and args.input not in ("-", "<inline-data>"):
                try:
                    import xml.etree.ElementTree as ET
                    tree = ET.parse(args.input)
                    root = tree.getroot()
                    # Look for <profileDesc><langUsage><language ident="...">
                    profile_desc = root.find(".//{http://www.tei-c.org/ns/1.0}profileDesc")
                    if profile_desc is None:
                        profile_desc = root.find(".//profileDesc")
                    if profile_desc is not None:
                        lang_usage = profile_desc.find("{http://www.tei-c.org/ns/1.0}langUsage")
                        if lang_usage is None:
                            lang_usage = profile_desc.find("langUsage")
                        if lang_usage is not None:
                            lang_elem = lang_usage.find("{http://www.tei-c.org/ns/1.0}language")
                            if lang_elem is None:
                                lang_elem = lang_usage.find("language")
                            if lang_elem is not None:
                                # Get language from @ident attribute (preferred) or text content
                                doc_lang = lang_elem.get("ident") or lang_elem.text
                                if doc_lang:
                                    doc_lang = doc_lang.strip()
                except Exception:
                    # If parsing fails, continue with other methods
                    pass
        
            # Also check doc.attrs and doc.meta (may have been set during loading)
            if not doc_lang and hasattr(doc, "attrs") and doc.attrs:
                doc_lang = doc.attrs.get("language") or doc.attrs.get("lang")
            if not doc_lang and hasattr(doc, "meta") and doc.meta:
                doc_lang = doc.meta.get("language") or doc.meta.get("lang")
        
            # If we have a language from document teiHeader, use it (overrides settings.xml)
            if doc_lang:
                # Override any language that was set from settings.xml
                args.language = doc_lang
                if args.verbose or args.debug:
                    print(f"[flexipipe] Using language from document metadata (teiHeader): {doc_lang}", file=sys.stderr)
        
            # Check TEITOK settings.xml if still no language (only if teiHeader didn't provide one)
            if not getattr(args, "language", None) and input_format == "teitok":
                # Try to load settings if we haven't already
                if args.input and args.input not in ("-", "<inline-data>"):
                    if not teitok_settings_obj:
                        teitok_settings_obj, _ = _load_and_merge_teitok_settings(args, args.input)
                    teitok_settings = teitok_settings_obj
                    if teitok_settings:
                        settings_lang = teitok_settings.get_language()
                        if settings_lang:
                            args.language = settings_lang
                            if args.verbose or args.debug:
                                print(f"[flexipipe] Using language from settings.xml: {settings_lang}", file=sys.stderr)
        
            # Try language detection if still no language
            if not getattr(args, "language", None):
                detection_result = _maybe_detect_language(args, detection_source_text)
                detection_attempted = True
                # Store detected language in document.meta
                if detection_result and isinstance(detection_result, dict) and detection_result.get("language"):
                    doc.meta["language"] = detection_result["language"]
                    # Prefer language_iso for settings.xml matching (e.g., "en" instead of "English (EWT)")
                    detected_lang = detection_result.get("language_iso") or detection_result.get("language")
                    args.language = detected_lang
            else:
                detection_attempted = True
        
            # Store final language in document.meta
            if getattr(args, "language", None):
                doc.meta["language"] = args.language

        # Apply settings.xml preferences BEFORE auto-selection, but only if not overridden by CLI
        # Priority: CLI arguments > settings.xml > auto-selection
        if teitok_settings_obj and getattr(args, "language", None):
            # Try to get preference using the language as-is, and also try extracting ISO code
            from .language_utils import resolve_language_query
            lang_query = resolve_language_query(args.language)
            lang_iso = lang_query.get("raw_normalized") or lang_query.get("iso", set())
            if isinstance(lang_iso, set) and lang_iso:
                lang_iso = next(iter(lang_iso))
        
            # Try both the full language string and the ISO code
            pref = teitok_settings_obj.get_flexipipe_preference(args.language)
            if not pref and lang_iso and lang_iso != args.language:
                pref = teitok_settings_obj.get_flexipipe_preference(lang_iso)
        
            if args.verbose or args.debug:
                print(f"[flexipipe] Checking settings.xml preferences for language '{args.language}' (ISO: {lang_iso}): {pref}", file=sys.stderr)
            if pref:
                pref_backend = pref.get("backend")
                pref_model = pref.get("model")
                # Only apply settings.xml backend if not explicitly set via CLI
                if pref_backend and not getattr(args, "_backend_explicit", False):
                    if pref_backend != args.backend and not getattr(args, "_model_given", False):
                        # backend and model are a pair: a model auto-selected for the default backend
                        # (UDPipe's czech-cac…) is not a model of the corpus's backend
                        args.model = None
                    args.backend = pref_backend
                    backend_type = pref_backend
                    setattr(args, "_backend_explicit", True)
                    setattr(args, "_settings_xml_backend_set", True)
                    if args.verbose or args.debug:
                        print(f"[flexipipe] Using preferred backend '{pref_backend}' for language '{args.language}' from settings.xml", file=sys.stderr)
                elif pref_backend and (args.verbose or args.debug):
                    print(f"[flexipipe] Settings.xml specifies backend '{pref_backend}' but CLI argument overrides it", file=sys.stderr)
                # Only apply settings.xml model if not explicitly set via CLI
                if pref_model and not getattr(args, "model", None):
                    args.model = pref_model
                    if args.verbose or args.debug:
                        print(f"[flexipipe] Using preferred model '{pref_model}' for language '{args.language}' from settings.xml", file=sys.stderr)
            elif (args.verbose or args.debug) and teitok_settings_obj:
                print(f"[flexipipe] No settings.xml preferences found for language '{args.language}'", file=sys.stderr)

        if args.test:
            args.writeback = True

        # Only auto-select if backend and model aren't already set (e.g., from settings.xml)
        # Skip auto-selection if:
        # 1. Backend is explicitly set (from CLI or settings.xml) - always skip if backend is set
        # 2. Settings.xml set a backend (even if model isn't set yet)
        backend_explicit = getattr(args, "_backend_explicit", False)
        model_set = bool(getattr(args, "model", None))
        settings_xml_backend_set = getattr(args, "_settings_xml_backend_set", False)
        # Skip auto-selection if backend is explicitly set (CLI or settings.xml)
        skip_auto_select = backend_explicit or settings_xml_backend_set
    
        if not auto_selected and not skip_auto_select:
            backend_type = _auto_select_model_for_language(args, backend_type)
            args.backend = backend_type
            auto_selected = True
            if backend_type is None:
                print(f"[flexipipe] No available models found for language '{language_arg or args.language}'.", file=sys.stderr)
                return 1
        elif skip_auto_select and (args.verbose or args.debug):
            print(f"[flexipipe] Skipping auto-selection (backend explicitly set: {backend_explicit}, model set: {model_set}, settings.xml backend: {settings_xml_backend_set})", file=sys.stderr)
            if backend_type:
                print(f"[flexipipe] Using backend: {backend_type}", file=sys.stderr)

        # a model trained on the normalized forms tags those (unless --nlpform says otherwise)
        if (getattr(args, "nlpform", "form") or "form") == "form" and getattr(args, "model", None):
            from .model_card import model_nlpform

            _trained_on = model_nlpform(args.model)
            if _trained_on:
                args.nlpform = _trained_on
                if args.verbose or args.debug:
                    print(f"[flexipipe] the model was trained on the normalized forms: tagging those (--nlpform {_trained_on})", file=sys.stderr)

        # Apply normalization strategy for NLP components if requested
        if getattr(args, "nlpform", "form") != "form":
            doc = apply_nlpform(doc, args.nlpform)

        # Track model information for output
        model_str = None
    
        # Check if we need a backend at all - if no tasks are requested (or only mandatory tasks),
        # we can skip backend processing and just do format conversion
        tasks_requiring_backend = requested_tasks - TASK_MANDATORY
        needs_backend = len(tasks_requiring_backend) > 0
        if args.writeback and input_format == "teitok":
            # Always ensure default tasks are requested for writeback to guarantee tagging happens
            # This ensures the document gets properly annotated even if user didn't specify --tasks
            if not needs_backend:
                requested_tasks = _default_tasks_for_backend(backend_type)
                tasks_requiring_backend = requested_tasks - TASK_MANDATORY
                needs_backend = True
                if args.verbose or args.debug:
                    tasks_str = ", ".join(sorted(requested_tasks))
                    print(f"[flexipipe] writeback requested; running default tagging tasks: {tasks_str}", file=sys.stderr)
            else:
                needs_backend = True
                if args.verbose or args.debug:
                    tasks_str = ", ".join(sorted(requested_tasks))
                    print(f"[flexipipe] writeback requested; forcing backend execution with tasks: {tasks_str}", file=sys.stderr)
    
        # If no backend is needed, skip all backend processing
        if not needs_backend:
            # Just use the document as-is for format conversion
            from .engine import FlexitagResult
            result = FlexitagResult(document=doc, stats={})
            model_str = None  # No model used for format conversion
        else:
            neural_components = _tasks_to_backend_components(requested_tasks, backend_type)
        
            # backend_type now reflects any auto-selected backend after language detection
        
            excluded_backends: set[str] = set()
            backend_kwargs: dict[str, object] = {}

            while True:
                # Always use args.backend if set (from CLI, settings.xml, or auto-selection)
                # This ensures settings.xml preferences are respected
                backend_type = args.backend or backend_type
                backend_kwargs = {}

                if backend_type and backend_type != "flexitag":
                    backend_type_lower = backend_type.lower()
                    # Precedence: CLI > TEITOK settings > config default
                    download_model_explicit = hasattr(args, "download_model") and args.download_model is not None
                    if download_model_explicit:
                        backend_kwargs["download_model"] = bool(args.download_model)
                    elif teitok_settings_obj and teitok_settings_obj.download_model:
                        backend_kwargs["download_model"] = True
                    else:
                        backend_kwargs["download_model"] = get_default_download_model()
                    if backend_type_lower == "stanza":
                        backend_kwargs["enable_wsd"] = bool(getattr(args, "stanza_wsd", False))
                        backend_kwargs["enable_sentiment"] = bool(getattr(args, "stanza_sentiment", False))
                        backend_kwargs["enable_coref"] = bool(getattr(args, "stanza_coref", False))
                        # --stanza-package removed: use --model lang_package format instead (e.g., --model cs_cac)
                        model_name = getattr(args, "model", None)
                        language = getattr(args, "language", None)
                        stanza_lang, stanza_pkg, stanza_model = _parse_stanza_model_spec(
                            model_name, language, None  # No longer support --stanza-package
                        )
                        if stanza_lang:
                            backend_kwargs["language"] = stanza_lang
                        if stanza_pkg:
                            backend_kwargs["package"] = stanza_pkg
                        if stanza_model:
                            backend_kwargs["model_name"] = stanza_model
                    # Parse ClassLA model specification (lang-type format, e.g., mk-standard, sr-nonstandard)
                    elif backend_type_lower == "classla":
                        classla_package = getattr(args, "classla_package", None)
                        classla_type = getattr(args, "classla_type", None)
                        model_name = getattr(args, "model", None)
                        language = getattr(args, "language", None)
                        classla_lang, classla_pkg, classla_model, classla_type_parsed = _parse_classla_model_spec(
                            model_name, language, classla_package, classla_type
                        )
                        if classla_lang:
                            backend_kwargs["language"] = classla_lang
                        if classla_pkg:
                            backend_kwargs["package"] = classla_pkg
                        if classla_type_parsed:
                            backend_kwargs["type"] = classla_type_parsed
                        if classla_model:
                            backend_kwargs["model_name"] = classla_model
                        # Precedence: CLI > TEITOK settings > config default
                        download_model_explicit = hasattr(args, "download_model") and args.download_model is not None
                        if download_model_explicit:
                            backend_kwargs["download_model"] = bool(args.download_model)
                        elif teitok_settings_obj and teitok_settings_obj.download_model:
                            backend_kwargs["download_model"] = True
                        else:
                            backend_kwargs["download_model"] = get_default_download_model()
                    elif backend_type_lower == "transformers":
                        if not getattr(args, "model", None):
                            print("[flexipipe] Transformers backend requires --model to specify a HuggingFace model.", file=sys.stderr)
                            return 1
                        backend_kwargs["task"] = getattr(args, "transformers_task", None)
                        backend_kwargs["adapter_name"] = getattr(args, "transformers_adapter", None)
                        backend_kwargs["device"] = getattr(args, "transformers_device", "cpu")
                        backend_kwargs["revision"] = getattr(args, "transformers_revision", None)
                        backend_kwargs["trust_remote_code"] = bool(getattr(args, "transformers_trust_remote_code", False))
                        context_override = _parse_transformers_context_arg(getattr(args, "transformers_context", None))
                        if context_override:
                            backend_kwargs["context_attrs"] = context_override
                        else:
                            entry = _get_transformers_model_entry(getattr(args, "model", None))
                            default_context = entry.get("context_attrs") if entry else None
                            if default_context:
                                backend_kwargs["context_attrs"] = default_context
                
                    # Add UDPipe-specific kwargs (only for udpipe REST backend, not udpipe1)
                    if backend_type_lower == "udpipe":
                        backend_kwargs.update(_build_udpipe_backend_kwargs(args))
                    # Add UDMorph-specific kwargs
                    if backend_type_lower == "udmorph":
                        backend_kwargs.update(_build_udmorph_backend_kwargs(args))
                    # Add NameTag-specific kwargs
                    if backend_type_lower == "nametag":
                        backend_kwargs.update(_build_nametag_backend_kwargs(args))
                    # Add TreeTagger-specific kwargs
                    if backend_type_lower == "treetagger":
                        backend_kwargs.update(_build_treetagger_backend_kwargs(args))

                try:
                    _prepare_spacy_model_if_needed(args)
                except SystemExit as exc:
                    backend_type_lower = backend_type.lower() if backend_type else None
                    backend_locked = bool(getattr(args, "_backend_explicit", False))
                    if (
                        backend_type_lower == "spacy"
                        and not backend_locked
                    ):
                        missing_model = getattr(args, "model", None)
                        args.model = None
                        args.backend = None
                        excluded_backends.add("spacy")
                        fallback_backend = _auto_select_model_for_language(
                            args,
                            None,
                            exclude_backends=excluded_backends,
                        )
                        if fallback_backend and fallback_backend.lower() not in excluded_backends:
                            msg = exc.code if isinstance(exc.code, str) else str(exc)
                            if msg:
                                print(f"[flexipipe] {msg}")
                            print(
                                f"[flexipipe] Falling back to backend '{fallback_backend}' "
                                f"because spaCy model '{missing_model}' is not installed."
                            )
                            backend_type = fallback_backend
                            args.backend = fallback_backend
                            continue
                    raise

                if backend_type and backend_type != "flexitag":
                    # Check if we need flexitag fallback (use_neural_primary means neural is primary, flexitag is fallback)
                    needs_flexitag_fallback = getattr(args, 'use_neural_primary', False)
                    if not needs_flexitag_fallback:
                        # Neural backend only, no flexitag fallback
                        from .backend_registry import create_backend
                    
                        # Resolve flexitag model path if needed for fallback (from --model, not --params)
                        flexitag_model_path = None
                    
                        # Extract Stanza-specific args if present
                        stanza_lang = backend_kwargs.pop("language", None)
                        stanza_pkg = backend_kwargs.pop("package", None)
                        stanza_model = backend_kwargs.pop("model_name", None)
                    
                        # Build create_backend arguments
                        create_kwargs = dict(backend_kwargs)
                        model_name = getattr(args, "model", None)
                        language = getattr(args, "language", None)
                    
                        if backend_type_lower == "stanza":
                            create_kwargs["package"] = stanza_pkg
                            create_kwargs["language"] = stanza_lang
                            create_kwargs["model_name"] = stanza_model
                        elif backend_type_lower == "udpipe1":
                            # For udpipe1, pass model directly (not model_name or model_path)
                            if model_name:
                                create_kwargs["model"] = model_name
                            create_kwargs.pop("model_name", None)
                            create_kwargs.pop("model_path", None)
                        else:
                            create_kwargs["model_name"] = model_name
                            if backend_type_lower == "flair":
                                create_kwargs["language"] = language or "en"
                            else:
                                create_kwargs["language"] = language if not model_name else None
                    
                        # Only pass verbose to backends that support it (stanza, flair, udpipe1, transformers, ctext)
                        backend_kwargs_final = dict(create_kwargs)
                        if backend_type.lower() in ("stanza", "classla", "flair", "udpipe1", "spacy", "transformers", "ctext"):
                            backend_kwargs_final["verbose"] = args.verbose or args.debug
                        # Pass debug separately for backends that support it (udkanbun)
                        if backend_type.lower() == "udkanbun":
                            backend_kwargs_final["debug"] = args.debug
                            backend_kwargs_final["verbose"] = args.verbose
                    
                        # For udpipe1, don't use model_path - pass model directly
                        model_path_arg = None
                        if backend_type_lower != "udpipe1":
                            model_path_arg = model_name if model_name and Path(model_name).exists() else None
                    
                        _cache = getattr(args, "_backend_cache", None)
                        _cache_key = (backend_type, model_name, getattr(args, "language", None)) if _cache is not None else None
                        if _cache_key is not None and _cache_key in _cache:
                            neural_backend = _cache[_cache_key]
                            if args.verbose or args.debug:
                                print(f"[flexipipe] Reusing backend: {backend_type} (model: {model_name or 'auto'})", file=sys.stderr)
                        else:
                            if args.verbose or args.debug:
                                print(f"[flexipipe] Creating backend: {backend_type} (model: {model_name or 'auto'})", file=sys.stderr)
                            try:
                                neural_backend = create_backend(
                                    backend_type,
                                    training=False,
                                    model_path=model_path_arg,
                                    **backend_kwargs_final,
                                )
                                if _cache_key is not None:
                                    _cache[_cache_key] = neural_backend
                            except (ImportError, RuntimeError, ValueError) as exc:
                                # Check if this is a JSON parsing error (from corrupted cache files)
                                error_msg = str(exc)
                                if "Expecting value" in error_msg or "JSONDecodeError" in error_msg:
                                    if args.debug:
                                        import traceback
                                        print("[flexipipe] Full traceback for JSON error:", file=sys.stderr)
                                        traceback.print_exc(file=sys.stderr)
                                    print(
                                        "[flexipipe] Error: Corrupted JSON file detected. "
                                        "Try running with --refresh-cache or delete ~/.flexipipe/cache/ and ~/.flexipipe/models/examples/",
                                        file=sys.stderr
                                    )
                                    return 1
                                # Backend not available (missing module) - try to find an alternative
                                backend_locked = bool(getattr(args, "_backend_explicit", False))
                                if not backend_locked:
                                    # Only fallback if backend wasn't explicitly requested
                                    if "requires the" in error_msg and "module" in error_msg:
                                        # Missing module - try alternative backend
                                        excluded_backends.add(backend_type_lower)
                                        fallback_backend = _auto_select_model_for_language(
                                            args,
                                            None,
                                            exclude_backends=excluded_backends,
                                        )
                                        if fallback_backend and fallback_backend.lower() not in excluded_backends:
                                            print(f"[flexipipe] {error_msg}", file=sys.stderr)
                                            print(
                                                f"[flexipipe] Falling back to backend '{fallback_backend}' "
                                                f"because '{backend_type}' is not available.",
                                                file=sys.stderr
                                            )
                                            backend_type = fallback_backend
                                            backend_type_lower = backend_type.lower()
                                            args.backend = fallback_backend
                                            # Retry with fallback backend
                                            continue
                                # If backend was explicitly requested or no fallback found, raise the error
                                raise
                            except (ValueError, FileNotFoundError, RuntimeError) as e:
                                error_msg = str(e)
                                # Check if this is a JSON parsing error (from corrupted cache files)
                                if "Expecting value" in error_msg or "JSONDecodeError" in error_msg:
                                    if args.debug:
                                        import traceback
                                        print("[flexipipe] Full traceback:", file=sys.stderr)
                                        traceback.print_exc(file=sys.stderr)
                                    print(
                                        "[flexipipe] Error: Corrupted JSON file detected. "
                                        "Try running with --refresh-cache or delete ~/.flexipipe/cache/ and ~/.flexipipe/models/examples/",
                                        file=sys.stderr
                                    )
                                    return 1
                                # Check if language detection was attempted and failed
                                if detection_attempted and detection_result is None and not getattr(args, "language", None):
                                    # Language detection failed - enhance the error message
                                    if "requires" in error_msg and ("model" in error_msg or "language" in error_msg):
                                        print(
                                            "[flexipipe] Language detection (ALI) failed - could not automatically detect the language. "
                                            "Please provide --language or --model explicitly.",
                                            file=sys.stderr
                                        )
                                print(f"[flexipipe] {error_msg}", file=sys.stderr)
                                return 1
                    
                        if backend_type_lower == "spacy" and not getattr(args, "model", None):
                            auto_model = getattr(neural_backend, "auto_model", None)
                            if auto_model:
                                setattr(args, "model", auto_model)
                                model_name = auto_model
                        # Successfully created backend - break out of loop
                        break
                    else:
                        # Needs flexitag fallback - break to continue with flexitag setup
                        break
                else:
                    # No backend needed or flexitag - break out of loop
                    break

            # After loop, continue with backend usage (neural_backend should be set if we got here)
            if backend_type and backend_type != "flexitag":
                # For raw text input, use raw text mode to let backend do its own tokenization
                # For other formats (conllu, teitok), use tokenized mode to preserve existing tokenization
                # Exception: if text was extracted from TEITOK XML with --tokenize, treat as raw text
                # Or if --use-raw-text is explicitly set (CLI flag), force raw text mode
                # Or if use_raw_text is set in TEITOK settings.xml, use that (unless CLI flag overrides)
                # CRITICAL: For TEITOK files with existing tokens, we MUST use pretokenized mode
                # to preserve tokenization and prevent misalignment with XML nodes
                is_extracted_text = doc.meta.get("original_input_path") is not None
                has_existing_tokens = (
                    input_format == "teitok" and not is_extracted_text and
                    any(sent.tokens for sent in doc.sentences)
                )
                # CLI flag has highest priority, but if TEITOK file has tokens, warn if trying to use raw text
                mode_override = getattr(args, "mode", None)
                use_raw_text_cli = getattr(args, "use_raw_text", False) or mode_override == "raw"
                if use_raw_text_cli and has_existing_tokens and (args.verbose or args.debug):
                    print(
                        "[flexipipe] WARNING: --use-raw-text is set but TEITOK file has existing tokens. "
                        "The backend will retokenize the text, which may cause token misalignment with existing XML tokens. "
                        "The character-level alignment check will verify correctness before writing.",
                        file=sys.stderr
                    )
                use_raw_text = (
                    use_raw_text_cli or  # CLI flag (highest priority, but warned above if problematic)
                    (teitok_settings_obj and teitok_settings_obj.use_raw_text and not has_existing_tokens) or  # Settings.xml (only if no existing tokens)
                    (input_format == "raw" and not getattr(args, "pretokenize", False)) or
                    (is_extracted_text and not getattr(args, "pretokenize", False))
                )
                if mode_override == "pretokenized":
                    use_raw_text = False
                if backend_type_lower == "udmorph":
                    use_raw_text = True
                # If the file already has tokens and the user did not request tokenize, use
                # pretokenized mode so the backend does not retokenize. Otherwise we send
                # reconstructed text, the backend retokenizes (possibly with different spacing,
                # e.g. "senátuStále" -> "senátu Stále"), and writeback alignment fails.
                if has_existing_tokens and "tokenize" not in requested_tasks and use_raw_text:
                    use_raw_text = False
                    if args.verbose or args.debug:
                        print(
                            "[flexipipe] Using pretokenized mode (tokenize not in --tasks); "
                            "preserving existing tokenization for writeback.",
                            file=sys.stderr
                        )
                # Set create_implicit_mwt flag in document.meta so backend can use it when parsing CoNLL-U
                create_implicit_mwt = getattr(args, "create_implicit_mwt", False)
                if create_implicit_mwt:
                    doc.meta["_create_implicit_mwt"] = True
            
                # Apply pre-segmentation and pre-tokenization if needed (before backend processing)
                from .segmentation import maybe_apply_segmentation
                from .tokenization import maybe_apply_tokenization
            
                # Handle --pretokenize for backwards compatibility (maps to --tokenizer)
                pretokenize = getattr(args, "pretokenize", False)
                tokenizer_spec = getattr(args, "tokenizer", None)
                if pretokenize and tokenizer_spec is None:
                    # --pretokenize without --tokenizer: use auto-detection
                    tokenizer_spec = None  # Will auto-detect
                elif pretokenize and tokenizer_spec == "":
                    # --pretokenize with --tokenizer '' (disabled): ignore --pretokenize
                    tokenizer_spec = ""
            
                # Get model name for registry lookups
                model_name = getattr(args, "model", None)
            
                # Apply segmentation (sentence splitting) when segment task is requested
                segmenter_spec = getattr(args, "segmenter", None)
                if "segment" not in requested_tasks:
                    segmenter_spec = ""
                segmenter_lang = getattr(args, "segmenter_language", None) or language
                doc, segmentation_applied = maybe_apply_segmentation(
                    doc,
                    backend_type,
                    segmenter_spec=segmenter_spec,
                    language=segmenter_lang,
                    model_name=model_name,
                    use_cache=True,
                    verbose=args.verbose or args.debug,
                )
            
                # Apply tokenization (word tokenization)
                tokenizer_lang = getattr(args, "tokenizer_language", None) or language
                doc, tokenization_applied = maybe_apply_tokenization(
                    doc,
                    backend_type,
                    tokenizer_spec=tokenizer_spec,
                    language=tokenizer_lang,
                    model_name=model_name,
                    use_cache=True,
                    verbose=args.verbose or args.debug,
                )
            
                # Apply normalization BEFORE backend processing (so backend uses corrected forms)
                from .normalization import maybe_apply_normalization
                normalizer_spec = getattr(args, "normalizer", None)
                if not normalizer_spec and teitok_settings_obj and "normalize" in requested_tasks:
                    _corpus_norm = (getattr(teitok_settings_obj, "task_backends", None) or {}).get("normalize")
                    from .task_routing import backend_tasks as _backend_tasks

                    if "reg" in (getattr(teitok_settings_obj, "excluded_layers", None) or ()):
                        _corpus_norm = None  # the corpus leaves out normalized forms
                    if _corpus_norm and "normalize" not in _backend_tasks(backend_type, getattr(args, "model", None)):
                        normalizer_spec = _corpus_norm[0] + (f":{_corpus_norm[1]}" if _corpus_norm[1] else "")
                normalizer_lang = getattr(args, "normalizer_language", None) or language
                doc, normalization_applied = maybe_apply_normalization(
                    doc,
                    backend_type,
                    normalizer_spec=normalizer_spec,
                    norm_profile=getattr(args, "norm_profile", None),
                    norm_mode=getattr(args, "norm_mode", "light") or "light",
                    norm_subtype=getattr(args, "norm_subtype", None),
                    lexicon_path=str(args.norm_lexicon) if getattr(args, "norm_lexicon", None) else None,
                    rules_path=str(args.norm_rules) if getattr(args, "norm_rules", None) else None,
                    with_ocr=getattr(args, "with_ocr", False),
                    ocr_lexicon_path=str(args.ocr_lexicon) if getattr(args, "ocr_lexicon", None) else None,
                    ocr_rules_path=str(args.ocr_rules) if getattr(args, "ocr_rules", None) else None,
                    ocr_model_name=getattr(args, "ocr_model", None),
                    jamspell_model_path=str(args.jamspell_model)
                    if getattr(args, "jamspell_model", None)
                    else None,
                    language=normalizer_lang,
                    model_name=model_name,
                    use_cache=True,
                    verbose=args.verbose or args.debug,
                )
            
                if normalization_applied and (args.verbose or args.debug):
                    print("[flexipipe] Orthographic normalization applied. Backend will process corrected forms.", file=sys.stderr)
            
                # Note: We no longer force pretokenized mode when normalization is applied.
                # Backends should use raw_text mode by default and reconstruct text using effective forms (reg attribute).
                # This allows the NLP model to do its own tokenization, which is usually better.
                # The backend will map results back to the original pretokenized document.
            
                # Note: We no longer force pretokenized mode when tokenization is applied.
                # Backends should use raw_text mode by default and map results back to the original pretokenized Doc.
                # This allows the NLP model to do its own tokenization, which is usually better.
                if segmentation_applied:
                    # Only segmentation applied - sentences have text but no tokens
                    # Keep use_raw_text=True so backend processes the text
                    if args.verbose or args.debug:
                        print("[flexipipe] Pre-segmentation applied. Main backend will process sentence text.", file=sys.stderr)
            
                try:
                    if args.verbose or args.debug:
                        components_str = ", ".join(sorted(neural_components)) if neural_components else "none"
                        mode_str = "raw text" if use_raw_text else "pretokenized"
                        print(f"[flexipipe] Running backend '{backend_type}' with components: {components_str} (mode: {mode_str})", file=sys.stderr)
                    neural_result = neural_backend.tag(
                        doc,
                        use_raw_text=use_raw_text,
                        components=neural_components,
                    )
                    # Store whether this was processed from raw text for alignment verification
                    neural_result.document.meta["_processed_from_raw_text"] = use_raw_text
                    if args.verbose or args.debug:
                        sent_count = len(neural_result.document.sentences)
                        tok_count = sum(len(sent.tokens) for sent in neural_result.document.sentences)
                        print(f"[flexipipe] Backend completed: {sent_count} sentences, {tok_count} tokens", file=sys.stderr)
                except (
                    ValueError,
                    FileNotFoundError,
                    RuntimeError,
                    requests.exceptions.HTTPError,
                    requests.exceptions.RequestException,
                ) as e:
                    print(f"[flexipipe] {e}", file=sys.stderr)
                    return 1
                from .engine import FlexitagResult
                result = FlexitagResult(document=neural_result.document, stats=neural_result.stats)
                _propagate_sentence_metadata(result.document, doc)
                _propagate_token_ids(result.document, doc)
                _propagate_teitok_writeback_meta(result.document, doc)

                if doc.meta.get("_teitok_block_nlp_ranges"):
                    from .teitok_block_align import (
                        build_block_sentence_map,
                        build_sentence_nlp_offsets,
                    )
                    nlp_for_map = doc.meta.get("_teitok_extracted_nlp", "")
                    sent_spans = build_sentence_nlp_offsets(
                        result.document,
                        nlp_for_map,
                        verbose=bool(args.verbose or args.debug),
                    )
                    result.document.meta["_teitok_sentence_nlp_spans"] = sent_spans
                    result.document.meta["_teitok_block_sentence_map"] = build_block_sentence_map(
                        result.document,
                        nlp_for_map,
                        doc.meta["_teitok_block_nlp_ranges"],
                        verbose=bool(args.verbose or args.debug),
                    )
                    if doc.meta.get("_teitok_rejoin_meta"):
                        result.document.meta["_teitok_rejoin_meta"] = doc.meta["_teitok_rejoin_meta"]
                        result.document.meta["_teitok_extracted_nlp"] = nlp_for_map
                        result.document.meta["_teitok_block_nlp_ranges"] = doc.meta[
                            "_teitok_block_nlp_ranges"
                        ]
                    if args.verbose or args.debug:
                        bmap = result.document.meta["_teitok_block_sentence_map"]
                        mapped = sum(1 for b in bmap if b)
                        anchored = len(sent_spans)
                        total_s = len(result.document.sentences)
                        print(
                            f"[flexipipe] Block map: {mapped}/{len(bmap)} blocks, "
                            f"sentences anchored {anchored}/{total_s}",
                            file=sys.stderr,
                        )
            
                # Copy normalization map from original doc to result doc meta if it exists
                # (needed for restoration after backend processing)
                if normalization_applied and "_normalization_map" in doc.meta:
                    result.document.meta["_normalization_map"] = doc.meta["_normalization_map"].copy()
            
                # If normalization was applied, restore original forms and preserve reg attributes
                # Backends may create new tokens, so we need to match them back to original tokens
                normalization_map = None
                if normalization_applied:
                    # Check result document meta (should have been copied above)
                    if "_normalization_map" in result.document.meta:
                        normalization_map = result.document.meta["_normalization_map"].copy()
                    # Fallback to original doc meta
                    elif "_normalization_map" in doc.meta:
                        normalization_map = doc.meta["_normalization_map"].copy()
            
                if normalization_map:
                    import re
                    if args.debug:
                        print(f"[flexipipe] DEBUG: Normalization map has {len(normalization_map)} entries: {normalization_map}", file=sys.stderr)
                    for sent_idx, sentence in enumerate(result.document.sentences):
                        for token in sentence.tokens:
                            # Try to match token form to normalization map
                            # The normalization map keys are (sentence_idx, normalized_form)
                            # We need to match the backend's output (which has normalized forms) back to original forms
                        
                            # Try exact match first (case-sensitive)
                            key = (sent_idx, token.form)
                            if key in normalization_map:
                                original_form, reg_value = normalization_map[key]
                                if args.debug:
                                    print(f"[flexipipe] DEBUG: Exact match token '{token.form}' -> '{original_form}' (reg={reg_value})", file=sys.stderr)
                                # Restore original form and set reg attribute
                                token.form = original_form
                                # Only set reg if it's different from the original form
                                if reg_value and reg_value != original_form:
                                    token.reg = reg_value
                            else:
                                # Try case-insensitive match (in case backend changed case)
                                matched = False
                                for (map_sent_idx, map_form), (orig_form, reg_val) in normalization_map.items():
                                    if map_sent_idx == sent_idx and map_form.lower() == token.form.lower():
                                        if args.debug:
                                            print(f"[flexipipe] DEBUG: Case-insensitive match token '{token.form}' -> '{orig_form}' (reg={reg_val})", file=sys.stderr)
                                        token.form = orig_form
                                        if reg_val and reg_val != orig_form:
                                            token.reg = reg_val
                                        matched = True
                                        break
                            
                                # If still no match, try stripping punctuation (for cases where backend attached punctuation)
                                if not matched:
                                    token_form_clean = re.sub(r'[.!?,:;]+$', '', token.form)
                                    key_clean = (sent_idx, token_form_clean)
                                    if key_clean in normalization_map:
                                        original_form, reg_value = normalization_map[key_clean]
                                        if args.debug:
                                            print(f"[flexipipe] DEBUG: Matched (stripped punctuation) token '{token.form}' -> '{original_form}' (reg={reg_value})", file=sys.stderr)
                                        token.form = original_form
                                        if reg_value and reg_value != original_form:
                                            token.reg = reg_value
                                        matched = True
                
                    # Clean up the normalization map
                    if "_normalization_map" in result.document.meta:
                        del result.document.meta["_normalization_map"]
                    if "_normalization_map" in doc.meta:
                        del doc.meta["_normalization_map"]
            
                # Track backend used
                if "_backends_used" not in result.document.meta:
                    result.document.meta["_backends_used"] = []
                result.document.meta["_backends_used"].append(backend_type_lower)
            
                # Determine model string for backend
                display_backend = backend_type_lower.upper()
                backend_descriptor = getattr(neural_backend, "model_descriptor", None)
                if backend_type_lower == "spacy":
                    # Get the actual model name from the backend
                    spacy_model_name = getattr(neural_backend, "_model_name", None) or getattr(neural_backend, "_auto_model", None) or model_name
                    if spacy_model_name and Path(spacy_model_name).exists():
                        model_display = Path(spacy_model_name).name
                    elif spacy_model_name:
                        model_display = spacy_model_name
                    elif language:
                        model_display = f"{language} (blank)"
                    else:
                        model_display = backend_descriptor or "unknown"
                    model_str = f"{display_backend}: {model_display}"
                    # Also set model information in document meta for CoNLL-U output
                    if spacy_model_name and "_file_level_attrs" not in result.document.meta:
                        result.document.meta["_file_level_attrs"] = {}
                    if spacy_model_name:
                        result.document.meta["_file_level_attrs"]["spacy_model"] = spacy_model_name
                elif backend_type_lower == "nametag":
                    # For NameTag, if a specific model/language is set, show it; otherwise just show the version
                    backend_model = getattr(neural_backend, "model", None)
                    backend_language = getattr(neural_backend, "language", None)
                    if backend_model:
                        model_str = f"{display_backend}: {backend_model}"
                    elif backend_language:
                        model_str = f"{display_backend}: {backend_language}"
                    else:
                        # No specific model - just show the version (e.g., "NameTag3")
                        model_str = backend_descriptor or f"NameTag{getattr(neural_backend, 'version', '3')}"
                elif backend_type_lower == "ctext":
                    # For CTexT, get model name from backend's model_name property
                    # This is accessed after tag() runs, so _actual_techs_used should be set
                    backend_model_name = getattr(neural_backend, "model_name", None)
                    if backend_model_name:
                        model_str = f"{display_backend}: {backend_model_name}"
                    elif language:
                        # Fallback to language name if model name not available
                        model_str = f"{display_backend}: {language}"
                    else:
                        model_str = f"{display_backend}: unknown"
                elif backend_type_lower == "udkanbun":
                    # UD-Kanbun uses a single default model, so just show the backend name
                    model_str = "UD-Kanbun"
                else:
                    model_display = model_name or backend_descriptor or "unknown"
                    model_str = f"{display_backend}: {model_display}"
            elif backend_type == "flexitag":
                # Use flexitag only
                from .backend_registry import create_backend
            
                flexitag_options = build_flexitag_options_from_args(args)
                # Enhanced lexicon normalization is only useful when normalize is requested.
                if "normalize" not in requested_tasks:
                    flexitag_options["skip_enhanced_normalization"] = "1"
                profile_options = getattr(args, "_profile_backend_options", None)
                if isinstance(profile_options, dict):
                    flexitag_options.update(profile_options)
                    if "normalize" not in requested_tasks:
                        flexitag_options["skip_enhanced_normalization"] = "1"
            
                try:
                    flexitag_backend = create_backend(
                        "flexitag",
                        training=False,
                        model_name=getattr(args, "model", None),
                        language=getattr(args, "language", None),
                        params_path=None,  # --params removed, use --model instead
                        options=flexitag_options,
                        debug=args.debug,
                    )
                except (ValueError, RuntimeError) as e:
                    error_msg = str(e)
                    # Check if language detection was attempted and failed
                    if detection_attempted and detection_result is None and not getattr(args, "language", None):
                        # Language detection failed - enhance the error message
                        if "requires a model" in error_msg or "Provide --model or --language" in error_msg:
                            print(
                                "[flexipipe] Language detection (ALI) failed - could not automatically detect the language. "
                                "Please provide --language or --model explicitly.",
                                file=sys.stderr
                            )
                            print(f"[flexipipe] {error_msg}", file=sys.stderr)
                        else:
                            print(f"[flexipipe] {error_msg}", file=sys.stderr)
                    else:
                        print(f"[flexipipe] {error_msg}", file=sys.stderr)
                    return 1
            
                neural_result = flexitag_backend.tag(doc)
                result = neural_result  # FlexitagBackend returns NeuralResult
                _propagate_sentence_metadata(result.document, doc)
                _propagate_token_ids(result.document, doc)
                _propagate_teitok_writeback_meta(result.document, doc)
            
                # Model string for flexitag only
                if args.model:
                    model_str = f"FLEXITAG: {args.model}"
                else:
                    model_str = "FLEXITAG: unknown"
            elif not backend_type:
                # Backend needed but not specified
                print("Error: Backend required for requested tasks but none specified. Use --backend to specify a backend.", file=sys.stderr)
                return 1

        validator_source_doc = result.document

        output_format = args.output_format
        output_path = args.output

        # Ensure "ner" is in tasks if entities exist (preserve NER from backends)
        has_entities = False
        for sent in result.document.sentences:
            if sent.entities:
                has_entities = True
                break
        if not has_entities and getattr(result.document, "spans", None):
            if result.document.spans.get("ner"):
                has_entities = True
        if has_entities and "ner" not in requested_tasks:
            requested_tasks.add("ner")

        # tokenizing was asked for, the input has text, and no token came back: a step failed quietly
        # (e.g. the text extraction for TEITOK without xmltokenizer) — stop before anything is written
        if "tokenize" in requested_tasks and not any(s.tokens for s in result.document.sentences):
            _src = Path(str(args.input)) if args.input and str(args.input) != "-" else None
            if _src is not None and _src.suffix.lower() == ".xml" and _src.is_file():
                from .teitok_text_check import plain_text
                from .teitok_writeback_xt import xmltokenizer_version

                try:
                    _has_text = bool(plain_text(_src.read_bytes()).strip())
                except Exception:
                    _has_text = False
                if _has_text:
                    print(f"[flexipipe] Error: the text of {_src.name} was not split into tokens (no token came back "
                          f"from the tokenizer); nothing written. xmltokenizer: {xmltokenizer_version()}", file=sys.stderr)
                    return 1

        # who does which step (task_routing): steps the main backend does not provide go to the backend
        # chosen for them (command line, else the corpus's settings); steps nobody provides are named
        # and left out instead of coming out empty
        from .task_routing import plan as _plan_tasks, run_secondary as _run_secondary_tasks

        # layers the user leaves out (settings.xml <layers><item key exclude="yes">): the step that only
        # produces one is not run (pron, normalize, lemmatize); the others are not written (below)
        _excluded = set(getattr(teitok_settings_obj, "excluded_layers", None) or ()) if teitok_settings_obj else set()
        for _layer, _task in (("pron", "pron"), ("reg", "normalize"), ("lemma", "lemmatize")):
            if _layer in _excluded and _task in requested_tasks:
                requested_tasks.discard(_task)
                if args.verbose or args.debug:
                    print(f"[flexipipe] the step '{_task}' is left out (the corpus leaves out @{_layer})", file=sys.stderr)

        _routes, _missing = _plan_tasks(
            requested_tasks,
            getattr(args, "backend", None),
            getattr(args, "model", None),
            getattr(args, "_task_routes", None) or {},
            (getattr(teitok_settings_obj, "task_backends", None) or {}) if teitok_settings_obj else {},
            language=getattr(args, "language", None),
            corpus_model=_corpus_model_in_use(teitok_settings_obj),
        )
        for _task in _missing:
            print(f"[flexipipe] no backend for the step '{_task}': {getattr(args, 'backend', None) or 'the main backend'} "
                  f"does not do it; choose one with --task-backend {_task}=BACKEND[:MODEL] or in the corpus's settings "
                  f"— the step is left out", file=sys.stderr)
            requested_tasks.discard(_task)
        try:
            _done = _run_secondary_tasks(
                result.document, _routes, getattr(args, "backend", None),
                language=getattr(args, "language", None), verbose=bool(args.verbose or args.debug),
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(f"[flexipipe] Error: {exc}", file=sys.stderr)
            return 1
        _main = (getattr(args, "backend", None) or "").lower()
        if _main and _main not in result.document.meta.setdefault("_backends_used", []):
            result.document.meta["_backends_used"].append(_main)  # every branch: the <change> names the main backend
        if _done:  # provenance per step, for the <change> entry (task_routing.routed_note)
            result.document.meta.setdefault("_task_routes_used", []).extend(_done)

        _filter_document_by_tasks(result.document, requested_tasks)
        if _excluded:  # nothing of a left-out layer reaches the writer
            _clear_layers(result.document, _excluded)

        parsed_opts = getattr(args, "_parsed_options", None)
        if parsed_opts:
            from .punctuation_split import apply_punctuation_split_from_options

            apply_punctuation_split_from_options(result.document, parsed_opts)
            if args.verbose or args.debug:
                from .punctuation_split import punctuation_split_mode_from_options

                ps_mode = punctuation_split_mode_from_options(parsed_opts)
                if ps_mode:
                    n_tok = sum(len(s.tokens) for s in result.document.sentences)
                    print(
                        f"[flexipipe] punctuation-split:{ps_mode} applied ({n_tok} tokens)",
                        file=sys.stderr,
                    )

        # If validation is requested but no output file is specified, use a temp file
        validation_temp_file = None
        if getattr(args, "validate", False) and not output_path and output_format in ("conllu", "conllu-ne"):
            import tempfile
            validation_temp_file = tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".conllu",
                delete=False,
                encoding="utf-8",
            )
            output_path = validation_temp_file.name
            validation_temp_file.close()

        output_entry = io_registry.get_output(output_format)
        if output_entry:
            # Ensure language is preserved in result document (for chaining)
            if getattr(args, "language", None) and "language" not in result.document.meta:
                result.document.meta["language"] = args.language
            elif "language" in doc.meta and "language" not in result.document.meta:
                # Copy language from original document if not already in result
                result.document.meta["language"] = doc.meta["language"]
            # Normalize output document before serialization
            if output_unicode_normalize != "none":
                if args.debug:
                    print(f"[flexipipe] DEBUG: Normalizing output document to {output_unicode_normalize}", file=sys.stderr)
                result.document.normalize_unicode(output_unicode_normalize)
            elif args.debug:
                print(f"[flexipipe] DEBUG: Output document normalization: none", file=sys.stderr)
            # If we're using a temp file for validation, save to it but don't print yet
            actual_output_path = output_path if not validation_temp_file else output_path
            output_entry.save(
                result.document,
                args=args,
                output_path=actual_output_path,
                model_info=model_str,
            )
        elif output_format == "teitok":
            # Normalize output document before serialization.
            # Skip when xmltokenizer writeback must align CoNLL-U forms to nlp_plaintext.
            if (
                output_unicode_normalize != "none"
                and result.document.meta.get("_xt_session") is None
            ):
                if args.debug:
                    print(f"[flexipipe] DEBUG: Normalizing output document to {output_unicode_normalize}", file=sys.stderr)
                result.document.normalize_unicode(output_unicode_normalize)
            elif args.debug:
                if result.document.meta.get("_xt_session") is not None:
                    print(
                        "[flexipipe] DEBUG: Skipping output Unicode normalize "
                        "(xmltokenizer writeback alignment)",
                        file=sys.stderr,
                    )
                else:
                    print(f"[flexipipe] DEBUG: Output document normalization: none", file=sys.stderr)
            # Apply create_implicit_mwt if requested (for TEITOK output with <dtok> elements)
            # But defer this until we know if we're in writeback mode and updating existing tokens
            output_doc = result.document
            if getattr(args, "debug", False):
                output_doc.meta["_flexipipe_debug"] = True
            # Record which tasks were requested for this run (as provided by the user),
            # so downstream consumers (e.g. TEITOK header writer) can report what was
            # asked for rather than inferring tasks from whatever annotations happen
            # to be present. If the user did not provide --tasks, leave this unset so
            # the header can fall back to heuristic detection.
            try:
                if header_tasks_for_run is not None:
                    output_doc.meta["_requested_tasks_for_run"] = sorted(header_tasks_for_run)
            except Exception:
                pass
            validator_source_doc = output_doc
        
            # Apply tag mapping if requested
            map_tags_models = getattr(args, "map_tags_models", None)
            if map_tags_models:
                model_paths = [Path(p) for p in map_tags_models]
                mapping = build_tag_mapping_from_paths(model_paths)
            
                direction = getattr(args, "map_direction", None)
                fill_xpos = getattr(args, "fill_xpos", None)
                fill_upos = getattr(args, "fill_upos", None)
                fill_feats = getattr(args, "fill_feats", None)
                allow_partial = getattr(args, "allow_partial", True)
            
                # Apply direction defaults unless user explicitly overrode via --fill-* options
                if direction == "xpos":
                    if fill_xpos is None:
                        fill_xpos = True
                    if fill_upos is None:
                        fill_upos = False
                    if fill_feats is None:
                        fill_feats = False
                elif direction == "upos-feats":
                    if fill_xpos is None:
                        fill_xpos = False
                    if fill_upos is None:
                        fill_upos = True
                    if fill_feats is None:
                        fill_feats = True
                elif direction == "both":
                    if fill_xpos is None:
                        fill_xpos = True
                    if fill_upos is None:
                        fill_upos = True
                    if fill_feats is None:
                        fill_feats = True
            
                # If no direction specified and no explicit fill options, default to both
                if direction is None and fill_xpos is None and fill_upos is None and fill_feats is None:
                    fill_xpos = True
                    fill_upos = True
                    fill_feats = True
            
                fill_xpos = bool(fill_xpos) if fill_xpos is not None else False
                fill_upos = bool(fill_upos) if fill_upos is not None else False
                fill_feats = bool(fill_feats) if fill_feats is not None else False
            
                if fill_xpos or fill_upos or fill_feats:
                    changes = mapping.enrich_document(
                        output_doc,
                        fill_xpos=fill_xpos,
                        fill_upos=fill_upos,
                        fill_feats=fill_feats,
                        allow_partial=allow_partial,
                    )
                    if args.verbose or args.debug:
                        direction_desc = []
                        if fill_xpos:
                            direction_desc.append("XPOS")
                        if fill_upos or fill_feats:
                            parts = ["UPOS" if fill_upos else None, "FEATS" if fill_feats else None]
                            direction_desc.append("+".join(p for p in parts if p))
                        direction_text = ", ".join(direction_desc) or "nothing"
                        print(f"[flexipipe] tag mapping ({direction_text}) updated {changes} tokens")
        
            # Apply task-based filtering: keep only annotations for requested tasks,
            # then drop any explicitly stripped tasks (if --strip-tags was used).
            try:
                from .task_registry import TASK_DESCRIPTIONS
                # Start from requested tasks (already includes mandatory tasks).
                keep_tasks = set(requested_tasks)
                if strip_tasks:
                    keep_tasks -= strip_tasks
                # Only pass known/recognized tasks to the filter.
                known_tasks = set(TASK_DESCRIPTIONS.keys())
                keep_tasks &= known_tasks
                if keep_tasks:
                    _filter_document_by_tasks(output_doc, keep_tasks)
            except Exception:
                # Filtering is best-effort; never fail the pipeline because of it.
                pass

            validator_source_doc = output_doc
        
            # Check if writeback should be used
            use_writeback = False
            original_input_path = None
            is_extracted_text = False
            if input_format == "teitok" and not read_from_stdin and args.input:
                original_input_path = Path(args.input)
                if original_input_path.exists():
                    from .teitok import teitok_has_tokens

                    file_untokenized = not teitok_has_tokens(str(original_input_path))
                    same_in_out = (
                        output_path
                        and str(original_input_path.resolve())
                        == str(Path(output_path).resolve())
                    )
                    if args.writeback and (not output_path or same_in_out):
                        use_writeback = True
                    elif (
                        file_untokenized
                        and output_format == "teitok"
                        and (output_path or args.test)
                    ):
                        # Untokenized XML: fold tags into --output (or --test preview)
                        # without requiring in-place --writeback.
                        use_writeback = True

                    if use_writeback:
                        if file_untokenized:
                            is_extracted_text = True
                        elif output_doc.meta.get("original_input_path") and not teitok_has_tokens(
                            output_doc.meta["original_input_path"]
                        ):
                            is_extracted_text = True
                        elif output_doc.meta.get("_processed_from_raw_text", False):
                            if not teitok_has_tokens(str(original_input_path)):
                                is_extracted_text = True
        
            # Apply create_implicit_mwt if requested, but only when:
            # 1. Not in writeback mode (regular output), OR
            # 2. In writeback mode but inserting new tokens (is_extracted_text is True)
            # Don't apply when updating existing tokens in writeback mode
            # When updating existing tokens, the backend might create MWTs from SpaceAfter=No sequences,
            # but we don't want to apply _create_implicit_mwt as it would break token alignment
            # Also don't apply if backend explicitly disables it (e.g., UD-Kanbun)
            if args.create_implicit_mwt and output_format == "teitok":
                # Check if backend explicitly disables create_implicit_mwt
                if output_doc.meta.get("_disable_create_implicit_mwt", False):
                    should_apply_mwt = False
                else:
                    should_apply_mwt = False
                    if not use_writeback:
                        # Regular output - always apply if requested
                        should_apply_mwt = True
                    elif use_writeback and is_extracted_text:
                        # Writeback mode but inserting new tokens (untokenized file)
                        should_apply_mwt = True
                    elif use_writeback and output_doc.meta.get("_processed_from_raw_text", False) and original_input_path:
                        # Processed from raw text - check if file has no tokens
                        from .teitok import teitok_has_tokens
                        if not teitok_has_tokens(str(original_input_path)):
                            should_apply_mwt = True
                # Explicitly don't apply when updating existing tokens in writeback mode
                # (is_extracted_text is False and we're in writeback mode)
                if should_apply_mwt:
                    from .conllu import _create_implicit_mwt
                    from .doc import Document, Sentence
                    # Create a new document with MWTs created
                    new_doc = Document(id=output_doc.id, meta=dict(output_doc.meta), attrs=dict(output_doc.attrs))
                    # Copy spans from original document
                    for layer, spans in output_doc.spans.items():
                        for span in spans:
                            new_doc.add_span(layer, span)
                    for sent in output_doc.sentences:
                        new_sent = _create_implicit_mwt(sent)
                        new_doc.sentences.append(new_sent)
                    output_doc = new_doc
                    validator_source_doc = output_doc
        
            writeback_rendered = False
            if use_writeback and original_input_path:
                target_writeback_path = original_input_path
                temp_writeback_path: Optional[Path] = None
                if args.test:
                    import tempfile
                    import shutil
                    suffix = original_input_path.suffix or ".xml"
                    fd, temp_name = tempfile.mkstemp(prefix="flexipipe-test-", suffix=suffix)
                    os.close(fd)
                    shutil.copy2(original_input_path, temp_name)
                    target_writeback_path = Path(temp_name)
                    temp_writeback_path = target_writeback_path
                # The backup is made by the write itself (xml_safe_write → teitok_backup): before
                # every replacement of a file, in the project's backups/ folder; no write without it.
            
                from .teitok import update_teitok
                from .insert_tokens import insert_tokens_into_teitok
                use_xmltokenizer_writeback = False
                wb_engine_arg = getattr(args, "writeback_engine", "auto") or "auto"
                if wb_engine_arg.strip().lower() not in (
                    "auto",
                    "flexipipe",
                    "standoff",
                    "native",
                ):
                    try:
                        from .teitok_writeback_xt import resolve_writeback_engine

                        use_xmltokenizer_writeback = (
                            resolve_writeback_engine(wb_engine_arg) == "xmltokenizer"
                        )
                    except Exception:
                        use_xmltokenizer_writeback = False
                # Note: create_implicit_mwt is already applied earlier if needed (when not in writeback mode
                # or when inserting new tokens in writeback mode)
                try:
                    if is_extracted_text or use_xmltokenizer_writeback:
                        if output_doc.meta.get("_xt_session") is not None:
                            from .teitok_writeback_xt import sync_document_spacing_to_nlp_plaintext

                            nlp_ref = output_doc.meta.get("_teitok_extracted_nlp") or ""
                            if nlp_ref:
                                sync_document_spacing_to_nlp_plaintext(output_doc, nlp_ref)
                        textnode_xpath = output_doc.meta.get("original_input_xpath", ".//text")
                        include_notes = getattr(args, "textnotes", False)
                        engine = getattr(args, "insert_tokens_engine", "standoff")
                        if use_xmltokenizer_writeback and (args.verbose or args.debug):
                            print(
                                "[flexipipe] writeback-engine xmltokenizer: using xmltokenizer fold "
                                "(not update_teitok)",
                                file=sys.stderr,
                            )
                        if getattr(args, "mark_guesses", None):  # all tokens are this run's
                            output_doc.meta["_mark_guesses"] = args.mark_guesses
                        insert_tokens_into_teitok(
                            output_doc,
                            str(target_writeback_path),
                            output_path if output_path else None,
                            textnode_xpath=textnode_xpath,
                            include_notes=include_notes,
                            settings=teitok_settings_obj,
                            use_minidom_rebuild=(engine == "minidom"),
                            use_string_rebuild=(engine == "string"),
                            use_teitok_rebuild=(engine == "teitok"),
                            align_debug=bool(getattr(args, "debug", False)),
                            writeback_engine=getattr(args, "writeback_engine", "auto"),
                            writeback_fallback=not getattr(
                                args, "no_writeback_fallback", False
                            ),
                        )
                        if args.verbose or args.debug:
                            target = str(target_writeback_path) if not output_path else output_path
                            print(f"[flexipipe] Inserted tokens into TEITOK file: {target}")
                    else:
                        # Determine if this was processed from raw text
                        # Check if use_raw_text was used (stored in document metadata)
                        processed_from_raw = output_doc.meta.get("_processed_from_raw_text", False)
                        if getattr(args, "debug", False) and output_doc.sentences:
                            dbg_sent = output_doc.sentences[0]
                            dbg_rows = [
                                (
                                    tok.id,
                                    tok.tokid,
                                    tok.head,
                                    tok.deprel,
                                )
                                for tok in dbg_sent.tokens
                            ]
                            print(
                                f"[flexipipe] DEBUG pre-writeback sentence1 token map: sent_id={dbg_sent.sent_id or dbg_sent.id} rows={dbg_rows}",
                                file=sys.stderr,
                            )
                        # Decide whether to insert <s> elements on writeback.
                        # If the original TEITOK XML had tokens but no <s>, and the user
                        # requested segmentation, auto-enable sentence insertion so that
                        # backend sentence boundaries are reflected in the XML.
                        auto_insert_sentences = getattr(args, "writeback_insert_sentences", False)
                        if not auto_insert_sentences:
                            # Safely check document metadata populated by load_teitok
                            meta = getattr(output_doc, "meta", {}) or {}
                            tokens_only_xml = bool(meta.get("_teitok_tokens_only_xml"))
                            if not tokens_only_xml:
                                # the backend's document may not carry load_teitok's metadata: the file itself
                                from .teitok_status import has_tokens_without_sentences

                                tokens_only_xml = has_tokens_without_sentences(target_writeback_path)
                            if tokens_only_xml and "segment" in requested_tasks:
                                auto_insert_sentences = True
                    
                        _update_settings = teitok_settings_obj
                        if _update_settings is None and getattr(args, "attrs_map", None):
                            # no settings.xml: the --attrs-map names still decide the attributes
                            from .teitok_settings import TeitokSettings

                            _update_settings = TeitokSettings()
                            _update_settings.apply_cli_mappings(_parse_attrs_map(args.attrs_map))
                        update_teitok(
                            output_doc,
                            str(target_writeback_path),
                            output_path if output_path else None,
                            settings=_update_settings,
                            from_raw_text=processed_from_raw,
                            strict_alignment=True,  # Always use strict alignment to prevent incorrect writes
                            unicode_normalization=output_unicode_normalize,
                            insert_sentences=auto_insert_sentences,
                            verbose=bool(getattr(args, "verbose", False) or getattr(args, "debug", False)),
                            keep_ohead=bool(getattr(args, "debug", False)),
                            pretty_print=bool(getattr(args, "pretty_print", False)),
                            spacing="c" if getattr(args, "spaceafter_handling", "join") == "c" else "join",
                            keep=[k for k in (getattr(args, "keep", None) or "").split(",") if k.strip()],
                            tasks=requested_tasks,
                            sentence_layout=_sentence_layout_from_args(args),
                            mark_guesses=getattr(args, "mark_guesses", None),
                        )
                        if args.verbose or args.debug:
                            target = str(target_writeback_path) if not output_path else output_path
                            print(f"[flexipipe] Updated TEITOK file in-place: {target}")
                except Exception as e:
                    if getattr(args, "debug", False):
                        dump_hint = output_doc.meta.get("_xt_fold_debug_dump")
                        if dump_hint:
                            print(
                                f"[flexipipe] inspect malformed folded XML: {dump_hint}",
                                file=sys.stderr,
                            )
                    from . import __version__ as _fp_version
                    from .teitok_writeback_xt import xmltokenizer_version

                    _versions = f" [flexipipe {_fp_version}, xmltokenizer {xmltokenizer_version()}]"
                    from .xml_safe_write import InvalidXMLError
                    from .teitok_backup import BackupError

                    # the fallback rebuilds the document (inline markup flattened): never over the
                    # input file, and not when the writeback refused invalid XML
                    _output_is_input = False
                    if output_path:
                        try:
                            _out = Path(output_path).resolve()
                            _output_is_input = _out == Path(target_writeback_path).resolve() or (
                                bool(getattr(args, "input", None)) and _out == Path(args.input).expanduser().resolve()
                            )
                        except OSError:
                            _output_is_input = True
                    _no_fallback = bool(getattr(args, "no_writeback_fallback", False))
                    _refuse_fallback = (use_writeback and not output_path) or _output_is_input or _no_fallback or isinstance(
                        e, (InvalidXMLError, BackupError, PermissionError)
                    )
                    if _refuse_fallback:
                        _why = (
                            "the result was not valid XML" if isinstance(e, InvalidXMLError)
                            else "no backup could be made" if isinstance(e, BackupError)
                            else "the file cannot be written" if isinstance(e, PermissionError)
                            else "--output is the input file" if _output_is_input
                            else "--no-writeback-fallback was given" if _no_fallback
                            else "--writeback was requested without --output"
                        )
                        print(
                            f"[flexipipe] Writeback failed for {target_writeback_path}: {e}. Refusing fallback save because {_why}; the input file is unchanged.{_versions}",
                            file=sys.stderr,
                        )
                    else:
                        print(
                            f"[flexipipe] Writeback failed for {target_writeback_path}: {e}, falling back to regular save{_versions}",
                            file=sys.stderr,
                        )
                    if args.test and temp_writeback_path:
                        temp_writeback_path.unlink(missing_ok=True)
                    if _refuse_fallback:
                        return 1
                else:
                    if args.test and temp_writeback_path:
                        # Writeback may target --output while --test used a temp copy of
                        # the original as the "source" path. Always print the file that
                        # was actually written (otherwise stdout looks untokenized).
                        result_path = (
                            Path(output_path) if output_path else temp_writeback_path
                        )
                        with open(result_path, "r", encoding="utf-8") as tf:
                            sys.stdout.write(tf.read())
                        temp_writeback_path.unlink(missing_ok=True)
                        return 0
                    writeback_rendered = True
            emit_teitok_output = True
            if use_writeback and not args.test and not output_path:
                emit_teitok_output = args.verbose or args.debug
            # dump_teitok rebuilds <tok> text from CoNLL-U forms and drops inline
            # markup (<pc>, <lb/>, …). Never use it after xmltokenizer/standoff writeback.
            if writeback_rendered and (args.verbose or args.debug):
                wb_target = output_path or str(original_input_path or args.input)
                print(
                    f"[flexipipe] TEITOK written via writeback ({wb_target}); "
                    "not emitting dump_teitok (would flatten inline markup)",
                    file=sys.stderr,
                )
            if (
                not writeback_rendered
                and (emit_teitok_output or output_path or args.test or not use_writeback)
            ):
                tei_tasks = _detect_performed_tasks(output_doc)
                from .task_routing import routed_note, routed_tasks

                tei_tasks = set(tei_tasks) | routed_tasks(output_doc)  # steps another backend did (task_routing)
                tasks_summary_str = ",".join(sorted(tei_tasks)) if tei_tasks else "segment,tokenize"
                pretty_print = getattr(args, "pretty_print", False)
                spaceafter_handling = getattr(args, "spaceafter_handling", "preserve")
                skip_spaceafter_for_breaking = getattr(args, "skip_spaceafter_for_breaking_elements", True)
                tei_output = dump_teitok(
                    output_doc,
                    pretty_print=pretty_print,
                    spaceafter_handling=spaceafter_handling,
                    skip_spaceafter_for_breaking_elements=skip_spaceafter_for_breaking,
                    settings=teitok_settings_obj,
                    unicode_normalization=output_unicode_normalize,
                )
                note_candidate = (
                    note_source_path
                    or output_doc.meta.get("original_input_path")
                    or output_doc.meta.get("source_path")
                )
                note_value = None
                if note_candidate and str(note_candidate) not in ("-", "<inline-data>"):
                    note_value = f"{Path(str(note_candidate)).stem}.xml"
                change_when = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
            
                # Collect all backends used (from piping or single backend)
                backends_used = output_doc.meta.get("_backends_used", [])
                if backend_type and backend_type.lower() not in backends_used:
                    backends_used.append(backend_type.lower())
                if not backends_used:
                    backends_used = ["flexipipe"]
            
                # Build backend string - show all backends
                backend_names = [b.upper() for b in backends_used]
                change_source = ", ".join(backend_names) if len(backend_names) > 1 else (model_str or backend_names[0] if backend_names else "flexipipe")
                change_text = f"Tagged via {change_source} (tasks={tasks_summary_str}){routed_note(output_doc)}"
            
                # Collect model/license info and acknowledgements for notes
                api_notes = []
            
                # Extract model and license info from file-level attributes
                file_level_attrs = output_doc.meta.get("_file_level_attrs", {})
                model_info_lines = []
            
                # Collect all model and license pairs
                model_keys = sorted([k for k in file_level_attrs.keys() if k.endswith("_model")])
                for model_key in model_keys:
                    model_name = file_level_attrs[model_key]
                    model_info_lines.append(f"# {model_key} = {model_name}")
                
                    # Add corresponding license if present
                    licence_key = f"{model_key}_licence"
                    if licence_key in file_level_attrs:
                        model_info_lines.append(f"# {licence_key} = {file_level_attrs[licence_key]}")
            
                if model_info_lines:
                    # Add acknowledgements if present
                    if "_api_acknowledgements" in output_doc.meta:
                        acknowledgements = output_doc.meta["_api_acknowledgements"]
                        if isinstance(acknowledgements, list):
                            model_info_lines.append("")
                            model_info_lines.append("# acknowledgements:")
                            for ack in acknowledgements:
                                model_info_lines.append(f"#   {ack}")
                        elif isinstance(acknowledgements, str):
                            model_info_lines.append("")
                            model_info_lines.append(f"# acknowledgements: {acknowledgements}")
                
                    api_notes.append(("Model Information", "\n".join(model_info_lines)))
            
                tei_output = _augment_tei_output(
                    tei_output,
                    note_value=note_value,
                    change_text=change_text,
                    change_when=change_when,
                    api_notes=api_notes if api_notes else None,
                    pretty_print=pretty_print,
                    spaceafter_handling=spaceafter_handling,
                    skip_spaceafter_for_breaking_elements=skip_spaceafter_for_breaking,
                )
                if output_path:
                    from .xml_safe_write import write_xml_file

                    write_xml_file(output_path, tei_output)  # parsed first; written atomically
                elif emit_teitok_output:
                    print(tei_output)
        elif output_format == "json":
            import json as json_module  # Use explicit name to avoid shadowing issues
            performed_tasks = sorted(_detect_performed_tasks(result.document)) or sorted(requested_tasks)
            payload = {
                "document": document_to_json_payload(result.document),
                "model": model_str,
                "backend": backend_type,
                "tasks": performed_tasks,
                "stats": result.stats,
            }
            json_text = json_module.dumps(payload, ensure_ascii=False, indent=2)
            if output_path:
                Path(output_path).write_text(
                    json_text if json_text.endswith("\n") else f"{json_text}\n",
                    encoding="utf-8",
                )
            else:
                print(json_text)
        else:
            # For other formats (conllu, conllu-ne, svg), use _write_document
            # Get Unicode normalization form for output
            from .model_storage import get_unicode_normalization
            output_unicode_normalize = getattr(args, "output_unicode_normalize", None)
            if output_unicode_normalize is None:
                output_unicode_normalize = get_unicode_normalization()
        
            svg_style = getattr(args, "svg_style", "dep")
            _write_document(
                result.document,
                output_path,
                output_format,
                unicode_normalization=output_unicode_normalize,
                svg_style=svg_style,
            )

        if args.debug:
            print(f"[flexipipe] completed. stats={result.stats}")
            sent_count = len(result.document.sentences)
            tok_count = sum(len(sent.tokens) for sent in result.document.sentences)
            print(f"[flexipipe] wrote document: sentences={sent_count} tokens={tok_count}")
        elif args.verbose:
            print(f"[flexipipe] saved to {output_path or 'stdout'}")

        if getattr(args, "validate", False):
            if output_format not in ("conllu", "conllu-ne"):
                print(
                    "[flexipipe] --validate currently supports only conllu/conllu-ne output. "
                    "Use --output-format conllu (or conllu-ne) when enabling validation.",
                    file=sys.stderr,
                )
                return 1
            # output_path should be set now (either from user or from temp file)
            if not output_path:
                print(
                    "[flexipipe] --validate requires --output <file> so the UD validator can read the saved CoNLL-U.",
                    file=sys.stderr,
                )
                return 1
        
            validator_lang = getattr(args, "validator_lang", None)
            if not validator_lang:
                validator_lang = infer_language_from_document(
                    validator_source_doc,
                    detection_result,
                    getattr(args, "language", None),
                )
            # Smart validation is enabled by default, unless user explicitly sets rules or disables it
            smart_validation = not getattr(args, "no_smart_validation", False) and not getattr(args, "validator_rules", None)
        
            # If we used a temp file, print the output to stdout first, then validate
            if validation_temp_file:
                try:
                    with open(output_path, "r", encoding="utf-8") as f:
                        print(f.read(), end="")
                except OSError:
                    pass
        
            validation_rc = run_validator_cli(
                Path(output_path),
                version=getattr(args, "ud_tools_version", "latest"),
                url=getattr(args, "ud_tools_url", None),
                rules=getattr(args, "validator_rules", None),
                extra_args=getattr(args, "validator_args", None),
                lang=validator_lang,
                verbose=args.verbose or args.debug,
                smart_validation=smart_validation,
            )
        
            # Clean up temp file after validation
            if validation_temp_file:
                try:
                    Path(output_path).unlink()
                except OSError:
                    pass
        
            if validation_rc != 0:
                if session:
                    try:
                        update_session(session.session_id, status="failed", error=f"Validation failed with exit code {validation_rc}")
                    except Exception:
                        pass
                return validation_rc

        # Clean up session on successful completion
        if session:
            try:
                update_session(session.session_id, status="completed")
                delete_session(session.session_id)
            except Exception:
                pass

    return 0


def run_validate(args: argparse.Namespace) -> int:
    paths = [Path(p).expanduser() for p in args.treebank]
    verbose = args.verbose or args.debug
    overall_rc = 0
    explicit_lang = getattr(args, "validator_lang", None)
    for path in paths:
        if not path.exists():
            print(f"[flexipipe] Cannot validate '{path}': file or directory does not exist.", file=sys.stderr)
            overall_rc = overall_rc or 1
            continue
        if verbose:
            print(f"[flexipipe] Validating {path}")
        lang_for_this = explicit_lang or infer_language_from_path(path)
        # Smart validation is enabled by default, unless user explicitly sets rules or disables it
        smart_validation = not getattr(args, "no_smart_validation", False) and not getattr(args, "validator_rules", None)
        rc = run_validator_cli(
            path,
            version=getattr(args, "ud_tools_version", "latest"),
            url=getattr(args, "ud_tools_url", None),
            rules=getattr(args, "validator_rules", None),
            extra_args=getattr(args, "validator_args", None),
            lang=lang_for_this,
            verbose=verbose,
            smart_validation=smart_validation,
        )
        if rc != 0:
            overall_rc = rc
    return overall_rc
def _required_annotations_for_backend(
    backend_type: str,
    xpos_attr: Optional[str] = None,
) -> List[str]:
    backend_key = backend_type.lower()
    if backend_key == "flexitag":
        required = ["lemma"]
        if xpos_attr:
            required.insert(0, "xpos")
        return required
    if backend_key == "fasttext":
        # fastText needs UPOS, XPOS, and FEATS for training
        required = ["upos", "xpos"]
        return required
    # a part-of-speech layer: UD's or the corpus's own tags will do ("upos|xpos": either)
    if backend_key in ("spacy", "transformers"):
        required = ["upos|xpos", "lemma", "head", "deprel"]
    else:
        required = ["upos|xpos", "lemma"]
    if xpos_attr:  # the corpus's tags were named: sentences without them teach nothing about them
        required[0] = "xpos"
    return required


def _required_annotations_for_treebank_export(
    *,
    xpos_attr: Optional[str] = None,
    lemma_attr: Optional[str] = None,
    backend_type: Optional[str] = None,
) -> List[str]:
    """
    Annotations required when converting TEITOK to CoNLL-U splits.

    Default (no --backend): only attrs configured in the corpus profile (xpos, lemma).
    With --backend: use that backend's training requirements (stricter).
    """
    if backend_type and backend_type.lower() != "flexitag":
        return _required_annotations_for_backend(backend_type, xpos_attr)
    required: List[str] = []
    if xpos_attr:
        required.append("xpos")
    if lemma_attr:
        required.append("lemma")
    return required or ["xpos"]


def _add_corpus_config_args(parser: argparse.ArgumentParser) -> None:
    """Register corpus profile and segmentation CLI arguments."""
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Corpus profile YAML/JSON (attrs, segmentation, train ratios). CLI flags override the file.",
    )
    parser.add_argument(
        "--segment-mode",
        choices=["native", "document", "block", "heuristic", "model"],
        default=None,
        help="Segmentation mode for both flexitag and CoNLL-U export (overrides config)",
    )
    parser.add_argument(
        "--segment-flexitag",
        choices=["native", "document", "block", "heuristic", "model"],
        default=None,
        help="Segmentation mode when training flexitag (default: document)",
    )
    parser.add_argument(
        "--segment-conllu",
        choices=["native", "document", "block", "heuristic", "model"],
        default=None,
        help="Segmentation mode for CoNLL-U export / neural backends (default: heuristic)",
    )
    parser.add_argument(
        "--max-sentence-tokens",
        type=int,
        default=None,
        help="Force sentence split after this many tokens (heuristic mode)",
    )
    parser.add_argument(
        "--export-document-splits",
        action="store_true",
        help="Also write train/dev/test.document.conllu with one sentence per XML file",
    )
    parser.add_argument(
        "--refresh-splits",
        action="store_true",
        help="Re-convert TEITOK XML into ud_folder instead of using existing CoNLL-U splits",
    )


def _corpus_profile_from_args(args: argparse.Namespace):
    """Load corpus profile from --config and merge CLI overrides."""
    from .corpus_config import resolve_corpus_profile

    config_path = getattr(args, "config", None)
    train_data = getattr(args, "train_data", None) or getattr(args, "input", None)
    corpus_dir = Path(train_data).expanduser() if train_data else None
    if corpus_dir and not corpus_dir.is_dir():
        corpus_dir = corpus_dir.parent if corpus_dir.parent.is_dir() else None

    attrs_map = _parse_attrs_map(getattr(args, "attrs_map", None))
    ratios = None
    if hasattr(args, "train_ratio"):
        ratios = {
            "train": getattr(args, "train_ratio", 0.8),
            "dev": getattr(args, "dev_ratio", 0.1),
            "test": getattr(args, "test_ratio", 0.1),
        }

    return resolve_corpus_profile(
        config_path=Path(config_path).expanduser() if config_path else None,
        corpus_dir=corpus_dir,
        cli_overrides={
            "language": getattr(args, "language", None),
            "train_data": Path(train_data).expanduser() if train_data else None,
            "xpos_attr": attrs_map.get("xpos") or getattr(args, "xpos", None),
            "reg_attr": attrs_map.get("reg") or getattr(args, "reg", None),
            "expan_attr": attrs_map.get("expan") or getattr(args, "expan", None),
            "lemma_attr": attrs_map.get("lemma") or getattr(args, "lemma", None),
            "trslit_attr": attrs_map.get("trslit") or getattr(args, "trslit", None),
            "segment_mode": getattr(args, "segment_mode", None),
            "segment_flexitag": getattr(args, "segment_flexitag", None),
            "segment_conllu": getattr(args, "segment_conllu", None),
            "max_sentence_tokens": getattr(args, "max_sentence_tokens", None),
            "tagpos": getattr(args, "tagpos", None),
            "nlpform": getattr(args, "nlpform", None),
            "ud_folder": Path(args.ud_folder).expanduser() if getattr(args, "ud_folder", None) else None,
            "output_dir": Path(args.output_dir).expanduser() if getattr(args, "output_dir", None) else None,
            "model_name": getattr(args, "name", None),
            "seed": getattr(args, "seed", None),
            "train_ratio": ratios["train"] if ratios else None,
            "dev_ratio": ratios["dev"] if ratios else None,
            "test_ratio": ratios["test"] if ratios else None,
        },
    )


def _attrs_from_profile(profile) -> Dict[str, Optional[str]]:
    attrs = profile.attrs or {}
    return {
        "xpos": attrs.get("xpos"),
        "reg": attrs.get("reg"),
        "expan": attrs.get("expan"),
        "lemma": attrs.get("lemma"),
        "trslit": attrs.get("trslit"),
    }


def _apply_process_profile_defaults(args: argparse.Namespace, profile) -> None:
    """Apply process defaults from corpus profile when CLI did not set them."""
    if not profile:
        return

    raw = getattr(profile, "raw", {}) or {}
    process_cfg = raw.get("process") or {}
    if not isinstance(process_cfg, dict):
        process_cfg = {}

    def _merge_cfg(base: dict, extra: dict) -> dict:
        merged = dict(base)
        for k, v in extra.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                nested = dict(merged[k])
                nested.update(v)
                merged[k] = nested
            else:
                merged[k] = v
        return merged

    if profile.language and not getattr(args, "language", None):
        args.language = profile.language

    backends_cfg = process_cfg.get("backends")
    if not isinstance(backends_cfg, dict):
        backends_cfg = {}

    selected_backend = (
        getattr(args, "backend", None)
        or process_cfg.get("backend")
        or process_cfg.get("default_backend")
    )
    if not getattr(args, "backend", None) and selected_backend:
        args.backend = str(selected_backend)

    effective_cfg = process_cfg
    if selected_backend:
        backend_cfg = backends_cfg.get(str(selected_backend)) or {}
        if isinstance(backend_cfg, dict):
            effective_cfg = _merge_cfg(process_cfg, backend_cfg)

    profile_backend_options: dict[str, Any] = {}
    raw_options = effective_cfg.get("options")
    if isinstance(raw_options, dict):
        profile_backend_options.update(raw_options)
    if "beam_size" in effective_cfg and "beam_size" not in profile_backend_options:
        profile_backend_options["beam_size"] = effective_cfg.get("beam_size")
    if profile_backend_options:
        setattr(args, "_profile_backend_options", profile_backend_options)

    if not getattr(args, "model", None) and effective_cfg.get("model"):
        args.model = str(effective_cfg.get("model"))
    if getattr(args, "output_format", None) is None and effective_cfg.get("output_format"):
        args.output_format = str(effective_cfg.get("output_format"))

    if effective_cfg.get("tokenize") is True and not getattr(args, "tokenize", False):
        args.tokenize = True
    if effective_cfg.get("writeback") is not None and getattr(args, "writeback", None) is None:
        args.writeback = bool(effective_cfg.get("writeback"))
    if (
        effective_cfg.get("writeback_engine")
        and getattr(args, "writeback_engine", "auto") == "auto"
    ):
        args.writeback_engine = str(effective_cfg.get("writeback_engine"))
    if effective_cfg.get("textnotes") is True and not getattr(args, "textnotes", False):
        args.textnotes = True
    if effective_cfg.get("rejoin_linebreaks") is not None:
        args.rejoin_linebreaks = bool(effective_cfg.get("rejoin_linebreaks"))

    if getattr(args, "tasks", None) is None and effective_cfg.get("tasks"):
        tasks = effective_cfg.get("tasks")
        if isinstance(tasks, list):
            args.tasks = ",".join(str(t) for t in tasks)
        else:
            args.tasks = str(tasks)

    attrs_map = _parse_attrs_map(getattr(args, "attrs_map", None))
    profile_attrs = _attrs_from_profile(profile)
    attrs_cfg = effective_cfg.get("attrs")
    if not isinstance(attrs_cfg, dict):
        attrs_cfg = {}
    for key in ("xpos", "reg", "expan", "lemma", "trslit"):
        cfg_value = attrs_cfg.get(key)
        value = attrs_map.get(key) or cfg_value or profile_attrs.get(key)
        if value and key not in attrs_map:
            attrs_map[key] = value
    if attrs_map:
        args.attrs_map = [f"{k}:{v}" for k, v in attrs_map.items()]


def run_train(args: argparse.Namespace) -> int:
    """Run training command with backend-specific logic."""
    from .session_tracker import create_session, update_session, delete_session
    
    # Create session for tracking
    session = None
    try:
        session = create_session(
            command="train",
            backend=getattr(args, "backend", None),
            model=getattr(args, "model", None),
            language=getattr(args, "language", None),
            output_dir=getattr(args, "output_dir", None),
        )
    except Exception:
        # If session creation fails, continue anyway (non-critical)
        pass
    
    cleanup_paths: List[Path] = []
    nlpform_mode = getattr(args, "nlpform", "form") or "form"

    def _maybe_prepare_nlpform_path(path: Optional[Path]) -> Optional[Path]:
        if nlpform_mode == "form" or path is None:
            return path
        if not isinstance(path, Path) or path.is_dir():
            return path
        normalized = prepare_conllu_with_nlpform(path, nlpform_mode)
        if normalized != path:
            cleanup_paths.append(normalized)
            return normalized
        return path

    def _cleanup_nlpform_paths() -> None:
        for path in cleanup_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
    backend_type = getattr(args, "backend", "flexitag")
    profile = _corpus_profile_from_args(args)
    profile_attrs = _attrs_from_profile(profile)
    # Parse attrs-map into individual attributes (CLI attrs-map overrides profile)
    attrs_map = _parse_attrs_map(getattr(args, "attrs_map", None))
    xpos_attr = attrs_map.get("xpos") or profile_attrs.get("xpos")
    reg_attr = attrs_map.get("reg") or profile_attrs.get("reg")
    expan_attr = attrs_map.get("expan") or profile_attrs.get("expan")
    lemma_attr = attrs_map.get("lemma") or profile_attrs.get("lemma")
    trslit_attr = attrs_map.get("trslit") or profile_attrs.get("trslit")
    if profile.teitok_input and not getattr(args, "train_data", None) and not getattr(args, "input", None):
        args.train_data = profile.teitok_input
    if profile.language and not getattr(args, "language", None):
        args.language = profile.language
    if profile.ud_folder and not getattr(args, "ud_folder", None):
        args.ud_folder = str(profile.ud_folder)
    if profile.output_dir and not getattr(args, "output_dir", None):
        args.output_dir = str(profile.output_dir)
    resolved_name = profile.resolved_model_name()
    if resolved_name and not getattr(args, "name", None):
        args.name = resolved_name
    if profile.tagpos and not getattr(args, "tagpos", None):
        args.tagpos = profile.tagpos
    if profile.nlpform and getattr(args, "nlpform", "form") == "form":
        nlpform_mode = profile.nlpform
    segmentation_policy = profile.segmentation_for_backend(backend_type)
    document_segmentation_policy = profile.segmentation_flexitag
    export_document_splits = bool(
        getattr(args, "export_document_splits", False)
        or (
            profile.segmentation_flexitag.mode == "document"
            and profile.segmentation_conllu.mode != "document"
        )
    )
    train_ratio = profile.train_ratios.get("train", 0.8)
    dev_ratio = profile.train_ratios.get("dev", 0.1)
    test_ratio = profile.train_ratios.get("test", 0.1)
    split_seed = profile.seed
    
    if backend_type == "flexitag":
        from .model_storage import get_backend_models_dir
        # Flexitag training (original implementation)
        if not args.train_data:
            raise SystemExit("--train-data is required for flexitag backend")
        
        train_data_path = Path(args.train_data)
        if train_data_path.is_file():
            raise SystemExit("--train-data must be a directory for flexitag backend (containing *-ud-train.conllu, etc.)")
        if not train_data_path.is_dir():
            raise SystemExit(f"--train-data path does not exist: {train_data_path}")
        
        language_code = getattr(args, "language", None)
        ud_folder = getattr(args, "ud_folder", None)
        if args.output_dir:
            output_dir = Path(args.output_dir).expanduser().resolve()
        else:
            safe_label = args.name or train_data_path.name or f"flexitag-model-{datetime.now():%Y%m%d%H%M%S}"
            output_dir = (get_backend_models_dir("flexitag") / safe_label).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = train_ud_treebank(
            ud_root=train_data_path,
            output_dir=output_dir,
            model_name=args.name,
            include_dev=args.include_dev,
            verbose=args.verbose or args.debug,
            finetune=args.finetune,
            tag_attribute=args.tagpos,
            language_code=language_code,
            ud_folder=ud_folder,
            nlpform=nlpform_mode,
            xpos_attr=xpos_attr,
            reg_attr=reg_attr,
            expan_attr=expan_attr,
            lemma_attr=lemma_attr,
            trslit_attr=trslit_attr,
            pron_attr=getattr(args, "pron", None),
            pron_feats=[f.strip() for f in (getattr(args, "pron_feats", None) or "").split(",") if f.strip()] or None,
            pron_g2p=getattr(args, "pron_g2p", None) or "light",
            pron_context=getattr(args, "pron_context", None),
            segmentation_policy=segmentation_policy,
            export_document_splits=export_document_splits,
            document_segmentation_policy=document_segmentation_policy,
            train_ratio=train_ratio,
            dev_ratio=dev_ratio,
            test_ratio=test_ratio,
            seed=split_seed,
            refresh_splits=bool(getattr(args, "refresh_splits", False)),
        )
        if not (args.verbose or args.debug):
            print(f"[flexipipe] created model at {model_path}")
            try:
                with model_path.open("r", encoding="utf-8") as handle:
                    metadata = json.load(handle).get("metadata", {})
                tag_selection = metadata.get("tag_selection", {})
                chosen_attr = tag_selection.get("chosen")
                if chosen_attr:
                    note = "auto-selected" if tag_selection.get("auto") else "user-selected"
                    print(f"[flexipipe] tag attribute: {chosen_attr} ({note})")
            except Exception:
                pass
        # Invalidate unified catalog cache so the new model appears immediately
        from .model_catalog import invalidate_unified_catalog_cache
        invalidate_unified_catalog_cache()
        # Also invalidate flexitag's local cache
        from .model_storage import get_cache_dir
        cache_dir = get_cache_dir()
        flexitag_cache = cache_dir / "flexitag:local.json"
        try:
            if flexitag_cache.exists():
                flexitag_cache.unlink()
        except (OSError, PermissionError):
            pass
        _cleanup_nlpform_paths()
        return 0
    
    if backend_type in ("spacy", "transformers", "udpipe1", "classla"):
        # Neural backend training
        from .backend_registry import create_backend
        from .train import (
            _announce_existing_splits,
            _prepare_teitok_corpus,
            _resolve_training_splits,
        )
        
        if not args.train_data:
            raise SystemExit("--train-data is required for neural backends")
        train_path = Path(args.train_data)
        train_source = train_path
        dev_path = Path(args.dev_data) if args.dev_data else None
        from .progress import Steps

        pron_attr = getattr(args, "pron", None)
        steps = Steps(3 + bool(pron_attr))  # data, training, [pronunciation], measuring (a job page reads these)
        steps.next("preparing the training data")
        
        ud_folder = getattr(args, "ud_folder", None)
        ud_folder_path = Path(ud_folder).expanduser().resolve() if ud_folder else None
        refresh_splits = bool(getattr(args, "refresh_splits", False))

        try:
            splits, needs_prepare = _resolve_training_splits(
                ud_folder=ud_folder_path,
                source_dir=train_path,
                backend_type=backend_type,
                segmentation_policy=segmentation_policy,
                export_document_splits=export_document_splits,
                refresh_splits=refresh_splits,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc

        teitok_temp_dir = None
        if needs_prepare:
            if ud_folder_path:
                teitok_temp_path = ud_folder_path
                teitok_temp_path.mkdir(parents=True, exist_ok=True)
                teitok_temp_dir = str(teitok_temp_path)
            else:
                import tempfile
                teitok_temp_dir = tempfile.mkdtemp(prefix="flexipipe-teitok-")
                teitok_temp_path = Path(teitok_temp_dir)
            
            required_annotations = _required_annotations_for_backend(backend_type, xpos_attr)
            
            try:
                prepared_splits = _prepare_teitok_corpus(
                    teitok_dir=train_path,
                    output_dir=teitok_temp_path,
                    required_annotations=required_annotations,
                    backend_type=backend_type,
                    train_ratio=train_ratio,
                    dev_ratio=dev_ratio,
                    test_ratio=test_ratio,
                    seed=split_seed,
                    verbose=args.verbose or args.debug,
                    xpos_attr=xpos_attr,
                    reg_attr=reg_attr,
                    expan_attr=expan_attr,
                    lemma_attr=lemma_attr,
                    trslit_attr=trslit_attr,
                    segmentation_policy=segmentation_policy,
                    language=getattr(args, "language", None),
                    export_document_splits=export_document_splits,
                    document_segmentation_policy=document_segmentation_policy,
                    pron_attr=pron_attr,
                )
                splits = dict(prepared_splits)
                train_path = prepared_splits["train"]
                if "dev" in prepared_splits:
                    dev_path = prepared_splits["dev"]
                
                if ud_folder:
                    print(f"[flexipipe] CoNLL-U files saved to: {teitok_temp_dir}")
                    if "test" in prepared_splits:
                        print(f"[flexipipe] Test file available at: {prepared_splits['test']}")
                    
                    split_counts = prepared_splits.get("_token_counts", {})
                    if split_counts:
                        total_tokens = sum(split_counts.values())
                        if total_tokens > 0:
                            parts = []
                            for split_name in ["train", "dev", "test"]:
                                if split_name in split_counts:
                                    count = split_counts[split_name]
                                    pct = (count / total_tokens) * 100
                                    parts.append(f"{split_name} = {count:,} tokens ({pct:.1f}%)")
                            print(f"[flexipipe] Created gold standard distribution: {', '.join(parts)}")
                    prepared_splits.pop("_token_counts", None)
            except Exception as e:
                import shutil
                if teitok_temp_dir and not ud_folder:
                    shutil.rmtree(teitok_temp_dir, ignore_errors=True)
                raise SystemExit(f"Failed to prepare TEITOK corpus: {e}") from e
        else:
            _announce_existing_splits(splits)
            train_path = splits["train"]
            if not dev_path and "dev" in splits:
                dev_path = splits["dev"]
        
        output_dir_arg = Path(args.output_dir).expanduser() if args.output_dir else None
        from .model_storage import get_backend_models_dir
        if backend_type == "spacy":
            storage_root = get_backend_models_dir("spacy")
            label = args.name or args.model or args.language or "spacy-model"
            safe_label = label.replace("/", "_") or f"spacy-model-{datetime.now():%Y%m%d%H%M%S}"
            if output_dir_arg is None:
                output_dir = (storage_root / safe_label).resolve()
            else:
                resolved = output_dir_arg.resolve()
                try:
                    same_as_root = resolved.exists() and resolved.samefile(storage_root)
                except FileNotFoundError:
                    same_as_root = False
                if not output_dir_arg.is_absolute():
                    output_dir = (storage_root / output_dir_arg).resolve()
                elif same_as_root:
                    output_dir = (storage_root / safe_label).resolve()
                else:
                    output_dir = resolved
        elif backend_type == "transformers":
            storage_root = get_backend_models_dir("transformers")
            label = args.name or args.model or train_path.stem or "transformers-model"
            safe_label = label.replace("/", "_") or f"transformers-model-{datetime.now():%Y%m%d%H%M%S}"
            if output_dir_arg is None:
                output_dir = (storage_root / safe_label).resolve()
            else:
                output_dir = output_dir_arg.resolve()
        elif backend_type == "udpipe1":
            storage_root = get_backend_models_dir("udpipe1").resolve()
            if output_dir_arg is None:
                # If no output dir specified, use model name to create subdirectory
                label = args.name or train_path.stem or "udpipe-model"
                safe_label = label.replace("/", "_") or f"udpipe-model-{datetime.now():%Y%m%d%H%M%S}"
                output_dir = storage_root  # Models are saved directly in storage_root with .udpipe extension
            else:
                output_dir = output_dir_arg.resolve()
        elif backend_type == "classla":
            storage_root = get_backend_models_dir("classla")
            label = args.name or args.language or "classla-model"
            safe_label = label.replace("/", "_") or f"classla-model-{datetime.now():%Y%m%d%H%M%S}"
            if output_dir_arg is None:
                output_dir = (storage_root / safe_label).resolve()
            else:
                resolved = output_dir_arg.resolve()
                try:
                    same_as_root = resolved.exists() and resolved.samefile(storage_root)
                except FileNotFoundError:
                    same_as_root = False
                if not output_dir_arg.is_absolute():
                    output_dir = (storage_root / output_dir_arg).resolve()
                elif same_as_root:
                    output_dir = (storage_root / safe_label).resolve()
                else:
                    output_dir = resolved
        else:
            output_dir = output_dir_arg.resolve() if output_dir_arg else Path(args.output_dir or ".").expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract force flag - it's passed to train(), not to backend constructor
        force = getattr(args, "force", False)
        
        backend_kwargs = {}
        if backend_type == "spacy":
            if args.model:
                backend_kwargs["model_name"] = args.model
            elif args.language:
                backend_kwargs["language"] = args.language
            else:
                raise SystemExit("--model or --language is required for SpaCy backend")
        elif backend_type == "transformers":
            if not args.model:
                raise SystemExit("--model is required for Transformers backend")
            backend_kwargs["model_name"] = args.model
        elif backend_type == "classla":
            if args.language:
                backend_kwargs["language"] = args.language
            else:
                raise SystemExit("--language is required for ClassLA backend")
            if args.model:
                backend_kwargs["model_name"] = args.model
        elif backend_type == "udpipe1":
            model_target = args.model
            if not model_target:
                label = args.name or train_path.stem or "udpipe-model"
                model_target = str((output_dir / f"{label}.udpipe").resolve())
            backend_kwargs["model"] = model_target
            backend_kwargs["verbose"] = args.verbose or args.debug
            if args.udpipe1_tokenizer:
                backend_kwargs["tokenizer_options"] = args.udpipe1_tokenizer
            if args.udpipe1_tagger:
                backend_kwargs["tagger_options"] = args.udpipe1_tagger
            if args.udpipe1_parser:
                backend_kwargs["parser_options"] = args.udpipe1_parser
        
        train_path = _maybe_prepare_nlpform_path(train_path)
        dev_path = _maybe_prepare_nlpform_path(dev_path) if dev_path else None
        
        try:
            backend = create_backend(backend_type, training=True, **backend_kwargs)
        except Exception as e:
            _cleanup_nlpform_paths()
            raise SystemExit(f"Failed to create {backend_type} backend: {e}")
        
        if not backend.supports_training:
            _cleanup_nlpform_paths()
            raise SystemExit(f"{backend_type} backend does not support training")
        
        try:
            # Get Unicode normalization for training (from args or config)
            unicode_normalize = getattr(args, "unicode_normalize", None)
            if unicode_normalize is None:
                from .model_storage import get_unicode_normalization
                unicode_normalize = get_unicode_normalization()
            
            # Prepare train_kwargs for backends that need them
            train_kwargs = {
                "language": args.language,
                "verbose": args.verbose or args.debug,
                "debug": args.debug,
                "force": force,
            }
            
            # Add backend-specific kwargs
            if backend_type == "spacy":
                train_kwargs["model_name"] = args.name  # Use --name for training (naming the model being created)
                train_kwargs["unicode_normalization"] = unicode_normalize
            elif backend_type == "classla":
                # Use --name for training (naming the model being created) as package name to support multiple models per language
                train_kwargs["model_name"] = args.name
                train_kwargs["unimorph_vocab"] = getattr(args, "unimorph_vocab", None)
                train_kwargs["tagset_file"] = getattr(args, "tagset_file", None)
                train_kwargs["wordvec_pretrain_file"] = getattr(args, "wordvec_pretrain_file", None)
            
            steps.next(f"training the {backend_type} model")
            model_path = backend.train(
                train_data=train_path,
                output_dir=output_dir,
                dev_data=dev_path,
                **train_kwargs,
            )
            from .train import _report_trained_model, _train_pronunciation

            if pron_attr:  # a pronunciation model next to it (task pron: light G2P + vocabulary)
                steps.next("the pronunciation model")
                _train_pronunciation(splits, output_dir, pron_attr, context=getattr(args, "pron_context", None),
                                     feats=[f.strip() for f in (getattr(args, "pron_feats", None) or "").split(",") if f.strip()] or None,
                                     language=args.language)
            steps.next("measuring the model on the held-out documents")
            _report_trained_model(backend_type, model_path, output_dir, splits, train_source, args.language,
                                  {"pron": pron_attr, "pron_context": getattr(args, "pron_context", None),
                                   "nlpform": None if (getattr(args, "nlpform", "form") or "form") == "form" else args.nlpform})
            # For classla, the backend already prints detailed status messages
            # Only print a generic message if not verbose (verbose output already shown)
            if backend_type == "classla" and not (args.verbose or args.debug):
                # Backend will have shown detailed messages if training failed
                # This is just a confirmation that data was prepared
                print(f"[flexipipe] ClassLA training data prepared at {model_path}")
            else:
                print(f"[flexipipe] trained {backend_type} model at {model_path}")
            # Invalidate unified catalog cache so the new model appears immediately
            from .model_catalog import invalidate_unified_catalog_cache
            invalidate_unified_catalog_cache()
            # Also invalidate backend-specific cache
            from .model_storage import get_cache_dir
            cache_dir = get_cache_dir()
            backend_cache = cache_dir / f"{backend_type}:local.json"
            try:
                if backend_cache.exists():
                    backend_cache.unlink()
            except (OSError, PermissionError):
                pass  # Best effort
            _cleanup_nlpform_paths()
            return 0
        except NotImplementedError as e:
            import shutil
            ud_folder = getattr(args, "ud_folder", None)
            if teitok_temp_dir and not ud_folder:
                shutil.rmtree(teitok_temp_dir, ignore_errors=True)
            _cleanup_nlpform_paths()
            raise SystemExit(f"{backend_type} backend training is not yet implemented: {e}")
        except Exception as e:
            import shutil
            ud_folder = getattr(args, "ud_folder", None)
            if teitok_temp_dir and not ud_folder:
                shutil.rmtree(teitok_temp_dir, ignore_errors=True)
            _cleanup_nlpform_paths()
            raise SystemExit(f"[flexipipe] Training failed: {e}")
        finally:
            # Clean up temporary TEITOK preparation directory (unless ud_folder was specified)
            ud_folder = getattr(args, "ud_folder", None)
            if teitok_temp_dir and not ud_folder:
                import shutil
                try:
                    shutil.rmtree(teitok_temp_dir, ignore_errors=True)
                except Exception:
                    pass
    
    elif backend_type == "fasttext":
        # fastText training (follows same pattern as spacy/transformers)
        from .backend_registry import create_backend
        from .train import (
            _announce_existing_splits,
            _prepare_teitok_corpus,
            _resolve_training_splits,
        )
        
        if not args.train_data:
            raise SystemExit("--train-data is required for fasttext backend")
        
        train_path = Path(args.train_data)
        dev_path = Path(args.dev_data) if args.dev_data else None
        
        ud_folder = getattr(args, "ud_folder", None)
        ud_folder_path = Path(ud_folder).expanduser().resolve() if ud_folder else None
        refresh_splits = bool(getattr(args, "refresh_splits", False))

        try:
            splits, needs_prepare = _resolve_training_splits(
                ud_folder=ud_folder_path,
                source_dir=train_path,
                backend_type=backend_type,
                segmentation_policy=segmentation_policy,
                export_document_splits=export_document_splits,
                refresh_splits=refresh_splits,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc

        teitok_temp_dir = None
        if needs_prepare:
            if ud_folder_path:
                teitok_temp_path = ud_folder_path
                teitok_temp_path.mkdir(parents=True, exist_ok=True)
                teitok_temp_dir = str(teitok_temp_path)
            else:
                import tempfile
                teitok_temp_dir = tempfile.mkdtemp(prefix="flexipipe-teitok-")
                teitok_temp_path = Path(teitok_temp_dir)
            
            required_annotations = _required_annotations_for_backend(backend_type, xpos_attr)
            
            try:
                prepared_splits = _prepare_teitok_corpus(
                    teitok_dir=train_path,
                    output_dir=teitok_temp_path,
                    required_annotations=required_annotations,
                    backend_type=backend_type,
                    train_ratio=train_ratio,
                    dev_ratio=dev_ratio,
                    test_ratio=test_ratio,
                    seed=split_seed,
                    verbose=args.verbose or args.debug,
                    xpos_attr=xpos_attr,
                    reg_attr=reg_attr,
                    expan_attr=expan_attr,
                    lemma_attr=lemma_attr,
                    trslit_attr=trslit_attr,
                    segmentation_policy=segmentation_policy,
                    language=getattr(args, "language", None),
                    export_document_splits=export_document_splits,
                    document_segmentation_policy=document_segmentation_policy,
                )
                splits = prepared_splits
                train_path = prepared_splits["train"]
                if "dev" in prepared_splits:
                    dev_path = prepared_splits["dev"]
                
                if ud_folder:
                    print(f"[flexipipe] CoNLL-U files saved to: {teitok_temp_dir}")
                    if "test" in prepared_splits:
                        print(f"[flexipipe] Test file available at: {prepared_splits['test']}")
                    
                    split_counts = prepared_splits.get("_token_counts", {})
                    if split_counts:
                        total_tokens = sum(split_counts.values())
                        if total_tokens > 0:
                            parts = []
                            for split_name in ["train", "dev", "test"]:
                                if split_name in split_counts:
                                    count = split_counts[split_name]
                                    pct = (count / total_tokens) * 100
                                    parts.append(f"{split_name} = {count:,} tokens ({pct:.1f}%)")
                            print(f"[flexipipe] Created gold standard distribution: {', '.join(parts)}")
                    prepared_splits.pop("_token_counts", None)
            except Exception as e:
                import shutil
                if teitok_temp_dir and not ud_folder:
                    shutil.rmtree(teitok_temp_dir, ignore_errors=True)
                raise SystemExit(f"Failed to prepare TEITOK corpus: {e}") from e
        else:
            _announce_existing_splits(splits)
            train_path = splits["train"]
            if not dev_path and "dev" in splits:
                dev_path = splits["dev"]
        
        output_dir_arg = Path(args.output_dir).expanduser() if args.output_dir else None
        from .model_storage import get_backend_models_dir
        storage_root = get_backend_models_dir("fasttext")
        label = args.name or args.language or "fasttext-model"
        safe_label = label.replace("/", "_") or f"fasttext-model-{datetime.now():%Y%m%d%H%M%S}"
        if output_dir_arg is None:
            output_dir = (storage_root / safe_label).resolve()
        else:
            resolved = output_dir_arg.resolve()
            try:
                same_as_root = resolved.exists() and resolved.samefile(storage_root)
            except FileNotFoundError:
                same_as_root = False
            if not output_dir_arg.is_absolute():
                output_dir = (storage_root / output_dir_arg).resolve()
            elif same_as_root:
                output_dir = (storage_root / safe_label).resolve()
            else:
                output_dir = resolved
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Backend creation kwargs (only what the backend constructor accepts)
        backend_kwargs = {
            "context_window": getattr(args, "context_window", 2),
            "debug": args.verbose or args.debug,
        }
        
        # Training kwargs (passed to train() method)
        # Map generic arguments to backend-specific ones
        max_steps = getattr(args, "max_steps", None)
        epoch_arg = getattr(args, "epoch", None)
        epoch = epoch_arg if epoch_arg is not None else 30
        
        # If --max-steps is provided, use it for backends that support it
        # For fastText, --max-steps maps to --epoch (but --epoch takes precedence if both provided)
        if max_steps is not None and backend_type == "fasttext" and epoch_arg is None:
            # For fastText, max_steps means epochs (only if --epoch wasn't explicitly provided)
            epoch = max_steps
        
        train_kwargs = {
            "language": args.language,
            "language_name": getattr(args, "language_name", None),
            "context_window": getattr(args, "context_window", 2),
            "epoch": epoch,
            "lr": getattr(args, "lr", 0.5),
            "wordNgrams": getattr(args, "word_ngrams", 3),
            "minn": getattr(args, "minn", 3),
            "maxn": getattr(args, "maxn", 6),
            "dim": getattr(args, "dim", 200),
            "thread": getattr(args, "thread", 8),
            "minCount": getattr(args, "min_count", 1),
            "minCountLabel": getattr(args, "min_count_label", 1),
            "neg": getattr(args, "neg", 5),
            "bucket": getattr(args, "bucket", 2000000),
            "t": getattr(args, "t", 0.0001),
            "finetune": getattr(args, "finetune", "none"),
            "finetune_max_evals": getattr(args, "finetune_max_evals", 50),
            "lrWarmup": getattr(args, "lr_warmup", 0),
            "lrWarmupRatio": getattr(args, "lr_warmup_ratio", 0.1),
            "unimorph_vocab": getattr(args, "unimorph_vocab", None),
            "tagset_file": getattr(args, "tagset_file", None),
            "force": getattr(args, "force", False),
            # Generic training arguments (mapped per backend)
            "max_steps": max_steps if backend_type in ("classla", "stanza") else None,
            "patience": getattr(args, "patience", None) if backend_type in ("classla", "stanza") else None,
            "eval_interval": getattr(args, "eval_interval", None) if backend_type in ("classla", "stanza") else None,
            # For SpaCy, pass max_steps and patience to modify config
            "training_iterations": max_steps if backend_type == "spacy" else None,
            "training_patience": getattr(args, "patience", None) if backend_type == "spacy" else None,
        }
        
        train_path = _maybe_prepare_nlpform_path(train_path)
        dev_path = _maybe_prepare_nlpform_path(dev_path) if dev_path else None
        
        try:
            backend = create_backend(backend_type, training=True, **backend_kwargs)
        except Exception as e:
            import shutil
            if teitok_temp_dir and not getattr(args, "ud_folder", None):
                shutil.rmtree(teitok_temp_dir, ignore_errors=True)
            _cleanup_nlpform_paths()
            if session:
                try:
                    update_session(session.session_id, status="failed", error=f"Failed to create backend: {e}")
                    delete_session(session.session_id)
                except Exception:
                    pass
            raise SystemExit(f"Failed to create {backend_type} backend: {e}")
        
        if not backend.supports_training:
            import shutil
            if teitok_temp_dir and not getattr(args, "ud_folder", None):
                shutil.rmtree(teitok_temp_dir, ignore_errors=True)
            _cleanup_nlpform_paths()
            if session:
                try:
                    update_session(session.session_id, status="failed", error=f"{backend_type} backend does not support training")
                    delete_session(session.session_id)
                except Exception:
                    pass
            raise SystemExit(f"{backend_type} backend does not support training")
        
        try:
            model_path = backend.train(
                train_data=train_path,
                output_dir=output_dir,
                dev_data=dev_path,
                verbose=args.verbose or args.debug,
                debug=args.debug,
                **train_kwargs,
            )
            print(f"[flexipipe] trained {backend_type} model at {model_path}")
            
            # Refresh model cache so the newly trained model is immediately discoverable
            try:
                from .backends.fasttext import get_fasttext_model_entries
                get_fasttext_model_entries(refresh_cache=True, verbose=args.verbose or args.debug)
            except Exception:
                pass  # Cache refresh is best-effort
            
            import shutil
            ud_folder = getattr(args, "ud_folder", None)
            if teitok_temp_dir and not ud_folder:
                shutil.rmtree(teitok_temp_dir, ignore_errors=True)
            _cleanup_nlpform_paths()
            return 0
        except NotImplementedError as e:
            import shutil
            ud_folder = getattr(args, "ud_folder", None)
            if teitok_temp_dir and not ud_folder:
                shutil.rmtree(teitok_temp_dir, ignore_errors=True)
            _cleanup_nlpform_paths()
            raise SystemExit(f"{backend_type} backend training is not yet implemented: {e}")
        except Exception as e:
            import shutil
            ud_folder = getattr(args, "ud_folder", None)
            if teitok_temp_dir and not ud_folder:
                shutil.rmtree(teitok_temp_dir, ignore_errors=True)
            _cleanup_nlpform_paths()
            raise SystemExit(f"[flexipipe] Training failed: {e}")
    
    else:
        _cleanup_nlpform_paths()
        if session:
            try:
                update_session(session.session_id, status="failed", error=f"Unknown backend: {backend_type}")
                delete_session(session.session_id)
            except Exception:
                pass
        raise SystemExit(f"Unknown backend: {backend_type}. Supported backends for training: flexitag, spacy, transformers, fasttext, classla")


def run_convert(args: argparse.Namespace) -> int:
    """Convert between formats: tagged files, treebanks, or lexicons."""
    conversion_type = getattr(args, "type", "tagged")
    
    if conversion_type == "tagged":
        return _run_convert_tagged(args)
    elif conversion_type == "treebank":
        return _run_convert_treebank(args)
    elif conversion_type == "lexicon":
        return _run_convert_lexicon(args)
    else:
        print(f"Error: Unknown conversion type '{conversion_type}'", file=sys.stderr)
        return 1


def _run_convert_tagged(args: argparse.Namespace) -> int:
    """Convert between input/output formats without running any NLP tasks."""
    from .teitok import load_teitok, save_teitok, dump_teitok
    from .conllu import conllu_to_document, document_to_conllu
    from .model_storage import get_unicode_normalization
    
    # Get Unicode normalization form for output
    output_unicode_normalize = getattr(args, "output_unicode_normalize", None)
    if output_unicode_normalize is None:
        output_unicode_normalize = get_unicode_normalization()
    
    if not args.output_format:
        print("Error: --output-format is required for tagged conversion", file=sys.stderr)
        return 1
    
    # Handle input
    if args.input and args.input != "-":
        input_path = args.input
        read_from_stdin = False
    else:
        input_path = None
        read_from_stdin = True
    
    # Detect input format
    input_format = args.input_format
    stdin_content = None
    if input_format == "auto":
        if read_from_stdin:
            # For stdin, read content first to detect
            stdin_content = sys.stdin.read()
            sample = stdin_content[:4096] if len(stdin_content) > 4096 else stdin_content
            stripped = sample.lstrip()
            if "<tok" in sample or "<TEI" in sample or stripped.startswith("<TEI"):
                input_format = "teitok"
            else:
                for line in sample.splitlines():
                    stripped_line = line.strip()
                    if not stripped_line:
                        continue
                    if stripped_line.startswith("#"):
                        if stripped_line.startswith("# text") or stripped_line.startswith("# sent_id") or stripped_line.startswith("# newdoc"):
                            input_format = "conllu"
                            break
                        continue
                    if "\t" in stripped_line and len(stripped_line.split("\t")) >= 10:
                        input_format = "conllu"
                        break
                if input_format == "auto":
                    input_format = "raw"
        else:
            input_format = detect_input_format(input_path)
    
    if args.debug or args.verbose:
        print(f"[flexipipe] detected input format: {input_format}")
    
    # Load document
    if input_format == "conllu" or input_format == "conllu-ne":
        if read_from_stdin:
            conllu_text = stdin_content if stdin_content else sys.stdin.read()
        else:
            from .file_utils import read_text_file
            conllu_text = read_text_file(Path(input_path))
        doc = conllu_to_document(conllu_text)
        if not read_from_stdin:
            doc.meta.setdefault("source_path", input_path)
    elif input_format == "teitok":
        # For convert command, always use Python version to ensure we get all tokens
        # (including those inside <name> elements) without needing to rebuild C++ extension
        if read_from_stdin:
            # Write stdin to temp file for load_teitok
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', delete=False, encoding='utf-8') as tmp:
                tmp.write(stdin_content if stdin_content else sys.stdin.read())
                tmp_path = tmp.name
            try:
                # Force Python version by providing an attribute mapping
                doc = load_teitok(tmp_path, xpos_attr="xpos")
            finally:
                os.unlink(tmp_path)
        else:
            # Force Python version by providing an attribute mapping
            doc = load_teitok(input_path, xpos_attr="xpos")
    else:
        print(f"Error: Input format '{input_format}' not supported for conversion. Use 'teitok' or 'conllu'.", file=sys.stderr)
        return 1
    
    # Parse tasks if specified
    try:
        requested_tasks = _parse_tasks_argument(getattr(args, "tasks", None))
    except ValueError as exc:
        print(f"[flexipipe] {exc}", file=sys.stderr)
        return 1
    
    # Filter document by tasks if specified
    if requested_tasks:
        _filter_document_by_tasks(doc, requested_tasks)
    
    # Write output
    output_format = args.output_format
    # Which <s> attributes are which CoNLL-U sentence comments: the TEITOK project's settings.xml (conllu="…" on its
    # sentence attributes), found from the TEITOK side, the input or the output file
    if "_sentence_comments" not in doc.meta:
        from .teitok_settings import find_settings_xml, load_teitok_settings
        teitok_side = args.input if output_format != "teitok" else args.output
        try:
            side = Path(teitok_side) if teitok_side and teitok_side != "-" else None
            found = find_settings_xml(side if side.exists() else side.parent) if side else None  # (output: not yet written)
            if found:
                comments = load_teitok_settings(settings_path=found).sentence_comments
                if comments:
                    doc.meta["_sentence_comments"] = comments
        except Exception:
            pass
    if output_format == "teitok":
        pretty_print = getattr(args, "pretty_print", False)
        if args.output:
            save_teitok(doc, args.output, pretty_print=pretty_print, unicode_normalization=output_unicode_normalize)
            if args.verbose or args.debug:
                print(f"[flexipipe] converted to TEI: {args.output}")
        else:
            print(dump_teitok(doc, pretty_print=pretty_print, unicode_normalization=output_unicode_normalize), end="")
    elif output_format in ("conllu", "conllu-ne"):
        entity_format = "ne" if output_format == "conllu-ne" else "iob"
        conllu_text = document_to_conllu(doc, entity_format=entity_format)
        # Filter out Java error messages that might leak into stdout
        # These are printed by ctextcore's Java subprocess and can't be easily suppressed
        # Java errors can appear on the same line as conllu comments, so we need to handle both cases
        import re
        # Remove Java error text that appears before conllu comments (on the same line)
        conllu_text = re.sub(r'java\.lang\.[^#]*?(?=#)', '', conllu_text)
        # Remove standalone Java error lines
        conllu_text = re.sub(r'^java\.lang\.[^\n]*$', '', conllu_text, flags=re.MULTILINE)
        # Clean up any double spaces or empty lines left by the removal
        conllu_text = re.sub(r'\n\n+', '\n\n', conllu_text)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(conllu_text)
            if args.verbose or args.debug:
                print(f"[flexipipe] converted to {output_format.upper()}: {args.output}")
        else:
            print(conllu_text, end="")
    
    return 0


def _run_convert_treebank(args: argparse.Namespace) -> int:
    """Convert TEITOK corpus into UD-style CoNLL-U train/dev/test splits."""
    from .train import _prepare_teitok_corpus

    profile = _corpus_profile_from_args(args)
    profile_attrs = _attrs_from_profile(profile)

    if not args.input and profile.teitok_input:
        args.input = profile.teitok_input
    if not args.output and profile.ud_folder:
        args.output = profile.ud_folder

    if not args.input:
        print("Error: --input is required for treebank conversion", file=sys.stderr)
        return 1
    if not args.output:
        print("Error: --output is required for treebank conversion", file=sys.stderr)
        return 1

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        print(f"[flexipipe] Input path not found: {input_path}", file=sys.stderr)
        return 1

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Export uses flexitag-style annotation filtering by default (xpos/lemma from profile).
    # Segmentation always follows segmentation.conllu from the profile/config.
    export_backend = getattr(args, "backend", None) or "flexitag"
    attrs_map = _parse_attrs_map(getattr(args, "attrs_map", None))
    xpos_attr = attrs_map.get("xpos") or profile_attrs.get("xpos") or getattr(args, "xpos", None)
    reg_attr = attrs_map.get("reg") or profile_attrs.get("reg") or getattr(args, "reg", None)
    expan_attr = attrs_map.get("expan") or profile_attrs.get("expan") or getattr(args, "expan", None)
    lemma_attr = attrs_map.get("lemma") or profile_attrs.get("lemma") or getattr(args, "lemma", None)
    trslit_attr = attrs_map.get("trslit") or profile_attrs.get("trslit") or getattr(args, "trslit", None)
    required_annotations = _required_annotations_for_treebank_export(
        xpos_attr=xpos_attr,
        lemma_attr=lemma_attr,
        backend_type=getattr(args, "backend", None),
    )

    ratios = [args.train_ratio, args.dev_ratio, args.test_ratio]
    total = sum(ratios)
    if total <= 0:
        print("[flexipipe] Invalid split ratios; the sum must be greater than zero.", file=sys.stderr)
        return 1
    norm = [r / total for r in ratios]

    segmentation_policy = profile.segmentation_conllu
    export_document_splits = bool(
        getattr(args, "export_document_splits", False)
        or (
            profile.segmentation_flexitag.mode == "document"
            and profile.segmentation_conllu.mode != "document"
        )
    )

    try:
        prepared = _prepare_teitok_corpus(
            teitok_dir=input_path,
            output_dir=output_dir,
            required_annotations=required_annotations,
            backend_type=export_backend,
            train_ratio=norm[0],
            dev_ratio=norm[1],
            test_ratio=norm[2],
            seed=args.seed,
            verbose=args.verbose,
            xpos_attr=xpos_attr,
            reg_attr=reg_attr,
            expan_attr=expan_attr,
            lemma_attr=lemma_attr,
            trslit_attr=trslit_attr,
            segmentation_policy=segmentation_policy,
            language=profile.language or getattr(args, "language", None),
            export_document_splits=export_document_splits,
            document_segmentation_policy=profile.segmentation_flexitag,
        )
    except Exception as exc:
        print(f"[flexipipe] Failed to convert TEITOK corpus: {exc}", file=sys.stderr)
        return 1

    token_counts = prepared.pop("_token_counts", {})
    print("[flexipipe] Created UD splits:")
    for split in ("train", "dev", "test"):
        path = prepared.get(split)
        if path:
            print(f"  {split}: {path}")
    if token_counts:
        total_tokens = sum(token_counts.values()) or 1
        print(f"[flexipipe] Token counts:")
        for split in ("train", "dev", "test"):
            count = token_counts.get(split, 0)
            pct = (count / total_tokens * 100) if total_tokens > 0 else 0
            print(f"  {split}: {count:,} ({pct:.1f}%)")
    
    return 0


def _run_convert_lexicon(args: argparse.Namespace) -> int:
    """Convert external lexicon (UniMorph, etc.) to FlexiPipe vocabulary format."""
    from .lexicon import convert_lexicon_to_vocab
    
    if not args.input:
        print("Error: --input is required for lexicon conversion", file=sys.stderr)
        return 1
    if not args.output:
        print("Error: --output is required for lexicon conversion", file=sys.stderr)
        return 1
    
    convert_lexicon_to_vocab(
        lexicon_file=Path(args.input),
        output_file=Path(args.output),
        tagset_file=Path(args.tagset) if args.tagset else None,
        corpus_file=Path(args.corpus) if args.corpus else None,
        default_count=args.default_count,
    )
    if args.verbose or args.debug:
        print(f"[flexipipe] converted lexicon: {args.input} -> {args.output}")
    else:
        print(f"[flexipipe] converted lexicon to {args.output}")
    return 0


def run_map_tags(args: argparse.Namespace) -> int:
    model_paths = [Path(p) for p in (args.models or [])]
    if not model_paths:
        raise SystemExit("map-tags requires at least one --model file")

    input_format = args.input_format
    if input_format == "auto":
        input_format = detect_input_format(args.input)
        if args.verbose or args.debug:
            print(f"[flexipipe] detected input format: {input_format}")

    direction = args.map_direction
    if direction is None:
        if sys.stdin.isatty():
            try:
                response = input("Map direction? (xpos / upos-feats / both): ").strip().lower()
            except EOFError:
                response = ""
            if response in {"xpos", "upos-feats", "both"}:
                direction = response
        if direction is None:
            raise SystemExit("map-tags requires --map-direction when not running interactively")

    # Apply direction defaults unless user explicitly overrode via --fill-* options
    if direction == "xpos":
        if args.fill_xpos is None:
            args.fill_xpos = True
        if args.fill_upos is None:
            args.fill_upos = False
        if args.fill_feats is None:
            args.fill_feats = False
    elif direction == "upos-feats":
        if args.fill_xpos is None:
            args.fill_xpos = False
        if args.fill_upos is None:
            args.fill_upos = True
        if args.fill_feats is None:
            args.fill_feats = True
    elif direction == "both":
        if args.fill_xpos is None:
            args.fill_xpos = True
        if args.fill_upos is None:
            args.fill_upos = True
        if args.fill_feats is None:
            args.fill_feats = True

    fill_xpos = bool(args.fill_xpos)
    fill_upos = bool(args.fill_upos)
    fill_feats = bool(args.fill_feats)
    if not any([fill_xpos, fill_upos, fill_feats]):
        raise SystemExit("map-tags: nothing to do (all fill options disabled)")

    mapping = build_tag_mapping_from_paths(model_paths)

    document = _load_document(Path(args.input), input_format, args=args)

    changes = mapping.enrich_document(
        document,
        fill_xpos=fill_xpos,
        fill_upos=fill_upos,
        fill_feats=fill_feats,
        allow_partial=args.allow_partial,
    )

    if args.verbose or args.debug:
        direction_desc = []
        if fill_xpos:
            direction_desc.append("XPOS")
        if fill_upos or fill_feats:
            parts = ["UPOS" if fill_upos else None, "FEATS" if fill_feats else None]
            direction_desc.append("+".join(p for p in parts if p))
        direction_text = ", ".join(direction_desc) or "nothing"
        print(f"[flexipipe] tag mapping ({direction_text}) updated {changes} tokens")

    output_format = args.output_format
    if output_format == "auto":
        output_format = input_format

    # Get Unicode normalization form for output
    from .model_storage import get_unicode_normalization
    output_unicode_normalize = getattr(args, "output_unicode_normalize", None)
    if output_unicode_normalize is None:
        output_unicode_normalize = get_unicode_normalization()

    _write_document(document, args.output, output_format, unicode_normalization=output_unicode_normalize)

    if args.verbose or args.debug:
        target = args.output or "stdout"
        print(f"[flexipipe] saved mapped document to {target}")

    return 0


def _load_teitok_for_process(
    args: argparse.Namespace,
    path: str,
    merged_attrs_map: dict[str, str],
):
    """Load TEITOK XML for process, honoring application-profile segmentation policy."""
    from .teitok import load_teitok

    policy = getattr(args, "_runtime_segmentation_policy", None)
    doc = load_teitok(
        path,
        xpos_attr=merged_attrs_map.get("xpos"),
        reg_attr=merged_attrs_map.get("reg"),
        expan_attr=merged_attrs_map.get("expan"),
        lemma_attr=merged_attrs_map.get("lemma"),
        segmentation_policy=policy,
    )
    replace = [r for r in (getattr(args, "replace", None) or "").split(",") if r.strip()]
    if replace:
        _clear_annotation(doc, replace)
    return doc


def _clear_layers(document, layers) -> None:
    """Empty the given layers (xpos, lemma, reg, expan, trslit, pron) on every token and subtoken."""
    fields = {"xpos": "xpos", "lemma": "lemma", "reg": "reg", "expan": "expan", "trslit": "trslit"}
    for sentence in document.sentences:
        for token in sentence.tokens:
            for t in (token, *(token.subtokens or ())):
                for layer in layers:
                    if layer in fields and hasattr(t, fields[layer]):
                        setattr(t, fields[layer], "")
                    if isinstance(getattr(t, "attrs", None), dict):
                        t.attrs.pop(layer, None)
                        if layer == "pron":
                            t.attrs.pop("pron_source", None)
                            t.attrs.pop("pron_conf", None)


def _corpus_model_in_use(settings) -> Optional[str]:
    """The model trained on this TEITOK corpus that is in use (corpus_models.py), as a folder path."""
    if settings is None or not getattr(settings, "settings_path", None):
        return None
    from .corpus_models import corpus_root, in_use

    root = corpus_root(settings.settings_path)
    found = in_use(root, (getattr(settings, "training", None) or {}).get("use"))
    return str(found) if found else None


def _sentence_layout_from_args(args: argparse.Namespace):
    """--sentence-layout PRESET, else an application profile's segmentation layout; None: settings.xml's."""
    preset = getattr(args, "sentence_layout", None)
    if preset:
        from .sentence_layout import SentenceLayout

        return SentenceLayout(preset=preset)
    return getattr(args, "_sentence_layout", None)


def _clear_annotation(document: Document, names: Collection[str]) -> None:
    """--replace: these attributes are left out of the input, so the backend assigns them anew
    (flexitag only fills empty values and treats existing tags as given; here they start empty)."""
    names = {n.strip().lower() for n in names}
    for sentence in document.sentences:
        for token in sentence.tokens:
            for t in (token, *token.subtokens):
                if "lemma" in names:
                    t.lemma = ""
                if "upos" in names:
                    t.upos = ""
                if "xpos" in names:
                    t.xpos = ""
                if "feats" in names:
                    t.feats = ""
                if "reg" in names and hasattr(t, "reg"):
                    t.reg = ""
                if "head" in names:
                    t.head = 0
                if "deprel" in names:
                    t.deprel = ""
                for n in names:
                    t.attrs.pop(n, None)


def _load_document(path: Path, fmt: str, *, args: Optional[argparse.Namespace] = None) -> Document:
    if fmt == "teitok":
        attrs_map = _parse_attrs_map(getattr(args, "attrs_map", None) if args else None)
        if args is not None:
            return _load_teitok_for_process(args, str(path), attrs_map)
        return load_teitok(
            str(path),
            xpos_attr=attrs_map.get("xpos"),
            reg_attr=attrs_map.get("reg"),
            expan_attr=attrs_map.get("expan"),
            lemma_attr=attrs_map.get("lemma"),
        )
    if fmt == "conllu":
        text = path.read_text(encoding="utf-8", errors="replace")
        return conllu_to_document(text, doc_id=path.stem)
    raise SystemExit(f"Unsupported input format '{fmt}' for {path}")


def _render_tree_style(sent, token_id_to_idx: dict[int, int]) -> str:
    """
    Render a sentence as a hierarchical tree-style SVG visualization.
    
    Args:
        sent: Sentence object with tokens
        token_id_to_idx: Mapping from token.id to list index
        
    Returns:
        SVG string with tree visualization
    """
    if not sent.tokens:
        return ""
    
    # Build tree structure: node_idx -> list of child indices
    children: dict[int, list[int]] = {}
    root_idx = None
    
    for idx, token in enumerate(sent.tokens):
        if token.head == 0 or token.head is None:
            root_idx = idx
        else:
            head_idx = token_id_to_idx.get(token.head)
            if head_idx is not None:
                if head_idx not in children:
                    children[head_idx] = []
                children[head_idx].append(idx)
    
    if root_idx is None:
        # No root found, use first token
        root_idx = 0
    
    # Calculate tree layout (simple top-down layout)
    # Each level gets a y-coordinate, nodes are spaced horizontally
    node_positions: dict[int, tuple[float, float]] = {}  # idx -> (x, y)
    node_width = 80  # Width per node
    text_height = 20  # Height for text (no boxes)
    level_height = 120  # Vertical spacing between levels (increased for more vertical layout)
    padding = 20
    
    def calculate_layout(node_idx: int, level: int, x_start: float) -> float:
        """Calculate positions recursively, returns next x position"""
        token = sent.tokens[node_idx]
        node_children = children.get(node_idx, [])
        
        if not node_children:
            # Leaf node
            x = x_start
            node_positions[node_idx] = (x, level * level_height)
            return x_start + node_width + padding
        
        # Calculate positions for children first
        child_x = x_start
        for child_idx in node_children:
            child_x = calculate_layout(child_idx, level + 1, child_x)
        
        # Position parent above center of children
        if node_children:
            first_child_x, _ = node_positions[node_children[0]]
            last_child_x, _ = node_positions[node_children[-1]]
            parent_x = (first_child_x + last_child_x) / 2
        else:
            parent_x = x_start
        
        node_positions[node_idx] = (parent_x, level * level_height)
        return max(child_x, parent_x + node_width + padding)
    
    # Calculate layout starting from root
    max_x = calculate_layout(root_idx, 0, padding)
    # Calculate actual max Y from node positions (not from level count)
    # Text is at y + text_height (20), tag is at y + text_height + 15 (35)
    # Tag font size is 10px, so tag extends to about y + 35 + 10 = y + 45
    # Add minimal padding at bottom (just 5px to avoid clipping)
    if node_positions:
        max_y_pos = max(y for _, y in node_positions.values())
        # Bottommost node: y position + text_height (20) + tag_offset (15) + tag_height (~10) + tiny padding (5)
        max_y = max_y_pos + 50  # Tight fit: 20 + 15 + 10 + 5 = 50
    else:
        max_y = 50  # Minimal height for empty tree
    
    # Build SVG
    svg_lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"',
        f'width="{max_x + padding}" height="{max_y}"',
        f'viewBox="0 0 {max_x + padding} {max_y}">',
        '<style>',
        '  .tree-node { fill: none; stroke: none; }',
        '  .tree-text { font-family: Arial, sans-serif; font-size: 12px; text-anchor: middle; fill: #000; }',
        '  .tree-tag { font-family: Arial, sans-serif; font-size: 10px; fill: #666; text-anchor: middle; }',
        '  .tree-edge { stroke: #333; stroke-width: 1.5px; fill: none; }',
        '  .tree-label { font-family: Arial, sans-serif; font-size: 9px; fill: #0066cc; text-anchor: middle; }',
        '</style>',
    ]
    
    # Draw edges first (so they appear behind nodes)
    # Calculate reserved space height for nodes
    node_reserved_height = text_height * 2 + 10  # Space reserved for text + tag + padding
    
    for idx, token in enumerate(sent.tokens):
        if token.head and token.head > 0 and token.deprel:
            head_idx = token_id_to_idx.get(token.head)
            if head_idx is not None and head_idx != idx and idx in node_positions and head_idx in node_positions:
                x1, y1 = node_positions[head_idx]
                x2, y2 = node_positions[idx]
                # Adjust for node center (text is centered in reserved space)
                x1 += node_width / 2
                x2 += node_width / 2
                
                # Connect from just below POS tag to just above word text
                # Parent node: y1 is top of reserved space
                #   - Text is at y1 + text_height (20)
                #   - POS tag is at y1 + text_height + 15 (35)
                #   - Edge should start just below POS tag, e.g., y1 + text_height + 15 + 5 = y1 + 40
                # Child node: y2 is top of reserved space
                #   - Text is at y2 + text_height (20)
                #   - Edge should end with more space above text, e.g., y2 + text_height - 10 = y2 + 10
                y1_start = y1 + text_height + 15 + 5  # Just below POS tag (y1 + 40)
                y2_end = y2 + text_height - 10  # More space above word text (y2 + 10)
                
                svg_lines.append(f'<line class="tree-edge" x1="{x1}" y1="{y1_start}" x2="{x2}" y2="{y2_end}"/>')
                # Add label near midpoint
                label_x = (x1 + x2) / 2
                label_y = (y1_start + y2_end) / 2 - 5
                svg_lines.append(f'<text class="tree-label" x="{label_x}" y="{label_y}">{token.deprel}</text>')
    
    # Draw nodes (reserve space but no visible boxes)
    for idx, token in enumerate(sent.tokens):
        if idx not in node_positions:
            continue
        x, y = node_positions[idx]
        
        # Reserve space with invisible rectangle (for spacing, but no visible box)
        # This ensures text doesn't overlap with edges
        svg_lines.append(f'<rect class="tree-node" x="{x}" y="{y}" width="{node_width}" height="{text_height * 2 + 10}" fill="none" stroke="none"/>')
        
        # Token text (centered in reserved space)
        text_y = y + text_height
        svg_lines.append(f'<text class="tree-text" x="{x + node_width/2}" y="{text_y}">{token.form}</text>')
        
        # POS tag
        tag = token.upos or token.xpos or ""
        if tag:
            tag_y = y + text_height + 15
            svg_lines.append(f'<text class="tree-tag" x="{x + node_width/2}" y="{tag_y}">{tag}</text>')
    
    svg_lines.append('</svg>')
    return '\n'.join(svg_lines)


def _write_document(
    document: Document,
    output: Optional[str],
    fmt: str,
    pretty_print: bool = False,
    *,
    spaceafter_handling: str = "preserve",
    skip_spaceafter_for_breaking_elements: bool = True,
    teitok_settings: Optional[TeitokSettings] = None,
    unicode_normalization: Optional[str] = None,
    svg_style: str = "dep",
) -> None:
    if fmt == "teitok":
        if output:
            save_teitok(
                document,
                output,
                pretty_print=pretty_print,
                spaceafter_handling=spaceafter_handling,
                skip_spaceafter_for_breaking_elements=skip_spaceafter_for_breaking_elements,
                settings=teitok_settings,
                unicode_normalization=unicode_normalization,
            )
        else:
            sys.stdout.write(
                dump_teitok(
                    document,
                    pretty_print=pretty_print,
                    spaceafter_handling=spaceafter_handling,
                    skip_spaceafter_for_breaking_elements=skip_spaceafter_for_breaking_elements,
                    settings=teitok_settings,
                    unicode_normalization=unicode_normalization,
                )
            )
        return

    if fmt in ("conllu", "conllu-ne"):
        entity_format = "ne" if fmt == "conllu-ne" else "iob"
        # Respect backend's request to disable create_implicit_mwt (e.g., UD-Kanbun)
        # Note: args is not available in _write_document, so we check document meta directly
        create_implicit_mwt = False  # Default to False since args is not available
        if document.meta.get("_disable_create_implicit_mwt", False):
            create_implicit_mwt = False
        conllu_text = document_to_conllu(
            document,
            model_info=None,
            create_implicit_mwt=create_implicit_mwt,
            entity_format=entity_format,
        )
        # Filter out Java error messages that might leak into stdout
        # These are printed by ctextcore's Java subprocess and can't be easily suppressed
        # Java errors can appear on the same line as conllu comments, so we need to handle both cases
        import re
        # Remove Java error text that appears before conllu comments (on the same line)
        conllu_text = re.sub(r'java\.lang\.[^#]*?(?=#)', '', conllu_text)
        # Remove standalone Java error lines
        conllu_text = re.sub(r'^java\.lang\.[^\n]*$', '', conllu_text, flags=re.MULTILINE)
        # Clean up any double spaces or empty lines left by the removal
        conllu_text = re.sub(r'\n\n+', '\n\n', conllu_text)
        if output:
            Path(output).write_text(conllu_text, encoding="utf-8")
        else:
            sys.stdout.write(conllu_text)
        return

    if fmt == "json":
        payload = document_to_json_payload(document)
        json_text = json.dumps(payload, ensure_ascii=False, indent=2)
        if output:
            Path(output).write_text(json_text, encoding="utf-8")
        else:
            sys.stdout.write(json_text)
            if not json_text.endswith("\n"):
                sys.stdout.write("\n")
        return

    if fmt == "svg":
        # Use the new SVG renderer system
        from .svg_renderers import render_document_svg, parse_svg_style, register_optional_renderers
        
        # Register optional renderers (deplacy, graphviz) if available
        register_optional_renderers()
        
        # Parse style to check if displacy is explicitly requested
        renderer_name, options = parse_svg_style(svg_style)
        force_displacy = options.get("displacy", False) or renderer_name == "displacy"
        
        # Check if backend provides a custom renderer function
        # Only use backend renderer if displacy is NOT explicitly requested
        backend_renderer_func = None
        if not force_displacy:
            spacy_docs = document.meta.get("_udkanbun_spacy_docs")
            if spacy_docs:
                # UD-Kanbun: try to use its native SVG rendering if available
                def udkanbun_renderer():
                    svg_parts = []
                    for spacy_doc in spacy_docs:
                        svg_content = None
                        
                        # Try UD-Kanbun's native methods first
                        # UD-Kanbun may provide visualization through various methods
                        if hasattr(spacy_doc, "to_svg"):
                            try:
                                svg_content = spacy_doc.to_svg()
                                if svg_content and "<svg" in svg_content:
                                    svg_parts.append(svg_content)
                                    continue
                            except Exception:
                                pass
                        
                        # Try UD-Kanbun's _repr_html_ or other visualization methods
                        if hasattr(spacy_doc, "_repr_html_"):
                            try:
                                html_content = spacy_doc._repr_html_()
                                # Check if it contains SVG
                                if html_content and "<svg" in html_content:
                                    # Extract SVG from HTML
                                    import re
                                    svg_match = re.search(r'<svg[^>]*>.*?</svg>', html_content, re.DOTALL)
                                    if svg_match:
                                        svg_content = svg_match.group(0)
                                        if svg_content:
                                            svg_parts.append(svg_content)
                                            continue
                            except Exception:
                                pass
                        
                        # Try accessing UD-Kanbun's visualization module directly
                        # UD-Kanbun might have a separate visualization module
                        try:
                            import udkanbun
                            # Check for visualization methods in udkanbun module
                            if hasattr(udkanbun, "visualize"):
                                try:
                                    viz_result = udkanbun.visualize(spacy_doc)
                                    if viz_result and "<svg" in str(viz_result):
                                        svg_content = str(viz_result)
                                        if svg_content:
                                            svg_parts.append(svg_content)
                                            continue
                                except Exception:
                                    pass
                        except Exception:
                            pass
                        
                        # Fallback: use spaCy's displacy
                        if not svg_content:
                            try:
                                from spacy import displacy
                                svg_content = displacy.render(spacy_doc, style="dep", jupyter=False)
                            except Exception:
                                pass
                        
                        if svg_content:
                            svg_parts.append(svg_content)
                    
                    if svg_parts:
                        return "\n".join(svg_parts)
                    return None
                
                # Use UD-Kanbun's renderer for "dep" style, or if explicitly requested via "kanbun" style
                if renderer_name == "dep" or renderer_name == "kanbun":
                    backend_renderer_func = udkanbun_renderer
        
        # Check for other backend-specific renderers in metadata
        if not backend_renderer_func:
            custom_renderer_func = document.meta.get("_svg_renderer")
            if custom_renderer_func and callable(custom_renderer_func):
                backend_renderer_func = custom_renderer_func
        
        # If displacy is explicitly requested, normalize style to "dep" (displacy's style)
        if force_displacy and renderer_name == "displacy":
            svg_style = "dep"
        
        # Render SVG
        try:
            svg_text = render_document_svg(document, style=svg_style, backend_renderer=backend_renderer_func)
        except SystemExit:
            raise
        except Exception as e:
            raise SystemExit(f"SVG rendering failed: {e}")
        
        if output:
            Path(output).write_text(svg_text, encoding="utf-8")
        else:
            sys.stdout.write(svg_text)
        return

    if fmt == "html":
        # Use udapi's HTML output for interactive visualization
        try:
            from udapi.core.document import Document as UdapiDocument
            from udapi.block.write import html as udapi_html
            from .conllu import document_to_conllu
            import io
        except ImportError:
            raise SystemExit(
                "HTML output format requires the 'udapi' package. "
                "Install it with: pip install udapi"
            )
        
        # Convert flexipipe Document to CoNLL-U
        conllu_text = document_to_conllu(document, model_info=None, create_implicit_mwt=False)
        
        # Load into udapi
        udapi_doc = UdapiDocument()
        udapi_doc.from_conllu_string(conllu_text)
        
        # Generate HTML using udapi's HTML writer
        html_writer = udapi_html.Html()
        
        # Capture HTML output
        import sys
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            html_writer.process_document(udapi_doc)
            html_output = sys.stdout.getvalue()
        finally:
            sys.stdout = old_stdout
        
        if output:
            Path(output).write_text(html_output, encoding="utf-8")
        else:
            sys.stdout.write(html_output)
        return

    if fmt == "latex":
        # Use udapi's TikZ output for LaTeX dependency trees
        try:
            from udapi.core.document import Document as UdapiDocument
            from udapi.block.write import tikz as udapi_tikz
            from .conllu import document_to_conllu
            import io
        except ImportError:
            raise SystemExit(
                "LaTeX output format requires the 'udapi' package. "
                "Install it with: pip install udapi"
            )
        
        # Convert flexipipe Document to CoNLL-U
        conllu_text = document_to_conllu(document, model_info=None, create_implicit_mwt=False)
        
        # Load into udapi
        udapi_doc = UdapiDocument()
        udapi_doc.from_conllu_string(conllu_text)
        
        # Generate LaTeX/TikZ using udapi's TikZ writer
        # Set print_preambule=False since we're outputting fragments, not complete documents
        # Users will include \usepackage{tikz-dependency} in their own LaTeX documents
        # Disable sent_id and text comments to avoid breaking deptext rendering
        tikz_writer = udapi_tikz.Tikz(
            print_preambule=False,
            print_sent_id=False,
            print_text=False
        )
        
        # Capture TikZ output
        import sys
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            tikz_writer.process_document(udapi_doc)
            latex_output = sys.stdout.getvalue()
        finally:
            sys.stdout = old_stdout
        
        # Remove any remaining comments from inside deptext blocks
        # Comments inside deptext can break LaTeX rendering
        import re
        lines = latex_output.split('\n')
        cleaned_lines = []
        in_deptext = False
        
        for line in lines:
            if '\\begin{deptext}' in line:
                in_deptext = True
                cleaned_lines.append(line)
            elif '\\end{deptext}' in line:
                in_deptext = False
                cleaned_lines.append(line)
            elif in_deptext and line.strip().startswith('%'):
                # Skip comment lines inside deptext
                continue
            else:
                cleaned_lines.append(line)
        
        latex_output = '\n'.join(cleaned_lines)
        
        # Add helpful comment at the top reminding users to include the package
        # This comment is safe to add since we've already removed comments from deptext blocks
        latex_output = '% Make sure to include \\usepackage{tikz-dependency} in your LaTeX document\n' + latex_output
        
        if output:
            Path(output).write_text(latex_output, encoding="utf-8")
        else:
            sys.stdout.write(latex_output)
        return

    raise SystemExit(f"Unsupported output format '{fmt}'")


_TASK_SET = frozenset(TASK_CHOICES)
# Root-level flags that may appear before the subcommand (argparse needs subcommand first).
_ROOT_FLAGS_BEFORE_TASK = frozenset({"--debug", "--verbose", "--refresh-cache", "-V", "--version"})
_ROOT_VALUE_OPTS_BEFORE_TASK = frozenset({"--backend"})


def _normalize_cli_argv(argv: List[str]) -> List[str]:
    """
    Normalize argv for argparse subparsers and optional inline --data shorthand.

    - ``flexipipe --verbose process --input f`` → ``process --verbose --input f``
    - ``flexipipe --debug Some text`` → ``process --debug --data Some text``
    - ``flexipipe process process`` → unchanged (second ``process`` is input text)
    - ``flexipipe hello`` → ``process --data hello``
    """
    if not argv:
        return ["process"]
    if argv[0] in ("-h", "--help"):
        return argv
    if argv[0] == "show":
        return ["info", *argv[1:]]
    if argv[0] not in _TASK_SET and not argv[0].startswith("-"):
        if "--data" not in argv and "-d" not in argv:
            return ["process", "--data", *argv]
        return ["process", *argv]
    if not argv[0].startswith("-"):
        return argv

    sub_idx = next((i for i, tok in enumerate(argv) if tok in _TASK_SET), None)
    if sub_idx is not None:
        return [argv[sub_idx], *argv[:sub_idx], *argv[sub_idx + 1 :]]

    original = list(argv)
    if "--data" in original or "-d" in original:
        return ["process", *original]

    i = 0
    while i < len(original):
        tok = original[i]
        if not tok.startswith("-"):
            break
        if tok in _ROOT_FLAGS_BEFORE_TASK:
            i += 1
            continue
        if tok in _ROOT_VALUE_OPTS_BEFORE_TASK:
            i += 2
            continue
        if tok.startswith("--backend="):
            i += 1
            continue
        return ["process", *original]
    if i < len(original):
        return ["process", *original[:i], "--data", *original[i:]]
    return ["process", *original]


def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    else:
        argv = list(argv)
    backend_explicit = any(arg == "--backend" or arg.startswith("--backend=") for arg in argv)

    # Handle --version and -V early (before building parser to avoid unnecessary work)
    if "--version" in argv or "-V" in argv:
        parser = build_parser()
        try:
            parser.parse_args(argv)  # This will print version and exit
        except SystemExit:
            # Suppress BrokenPipeError when exiting
            try:
                sys.stdout.flush()
            except BrokenPipeError:
                pass
            raise
        return 0

    if argv and argv[0] == "--detect-language":
        return _run_detect_language_standalone(argv)

    argv = _normalize_cli_argv(argv)

    if argv and argv[0] in ("-h", "--help"):
        parser = build_parser()
        try:
            parser.parse_args(argv)
        except SystemExit:
            # Suppress BrokenPipeError when exiting
            try:
                sys.stdout.flush()
            except BrokenPipeError:
                pass
            raise
        return 0

    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        # Suppress BrokenPipeError when exiting due to argument errors
        try:
            sys.stdout.flush()
        except BrokenPipeError:
            pass
        try:
            sys.stderr.flush()
        except BrokenPipeError:
            pass
        raise

    # When using "process", optional positional input_file sets args.input if --input was not given
    if getattr(args, "task", None) == "process" and getattr(args, "input_file", None) is not None:
        if getattr(args, "input", None) is None:
            args.input = args.input_file

    if getattr(args, "task", None) == "process" and getattr(args, "option", None):
        from .cli_options import parse_flexipipe_options, tei_layout_from_parsed_options

        try:
            parsed = parse_flexipipe_options(list(args.option))
            if "tei-layout" in parsed:
                tei_layout_from_parsed_options(parsed)
            setattr(args, "_parsed_options", parsed)
        except ValueError as exc:
            parser.error(str(exc))

    # Global debug banner
    if getattr(args, "debug", False):
        print("[flexipipe] Running in debugging mode.", file=sys.stderr)
    setattr(args, "_backend_explicit", backend_explicit)

    # Auto-set --output-format json when running from TEITOK (if not explicitly set)
    # This makes it easier for TEITOK to parse flexipipe output programmatically
    from .model_storage import is_running_from_teitok
    if is_running_from_teitok():
        # Check if --output-format was explicitly provided in command line
        output_format_explicit = any(
            arg == "--output-format" or arg.startswith("--output-format=") 
            for arg in argv
        )
        # Only auto-set if not explicitly provided and command supports it
        if not output_format_explicit and hasattr(args, "output_format"):
            # Commands that support --output-format: info, config --show, benchmark --show
            if args.task in ("info", "config", "benchmark"):
                args.output_format = "json"
                if args.verbose or args.debug:
                    print("[flexipipe] Auto-set --output-format json (TEITOK detected)", file=sys.stderr)

    if not args.task:
        parser.error("No task specified. Use one of: " + ", ".join(TASK_CHOICES))

    if args.task == "process":
        rc = run_tag(args)
        # In API mode, always emit a simple JSON status summary on stdout.
        # Detailed human-readable messages (including errors) continue to go
        # to stderr as usual.
        if getattr(args, "api", False):
            import json as _json
            status = "ok" if rc == 0 else "error"
            summary = {
                "status": status,
                "task": "process",
                "backend": getattr(args, "backend", None),
                "model": getattr(args, "model", None),
                "language": getattr(args, "language", None),
                "input": getattr(args, "input", None),
                "output": getattr(args, "output", None),
                "writeback": bool(getattr(args, "writeback", False)),
                "exit_code": rc,
            }
            try:
                print(_json.dumps(summary, ensure_ascii=False))
            except Exception:
                # Best effort; never break the CLI if JSON serialization fails
                pass
        return rc
    if args.task == "train":
        return run_train(args)
    if args.task == "convert":
        return run_convert(args)
    if args.task == "config":
        return run_config(args)
    if args.task == "info":
        from .info import run_info_cli
        return run_info_cli(args)
    if args.task == "validate":
        return run_validate(args)
    if args.task == "benchmark":
        from .benchmark import run_cli as run_benchmark_cli
        run_benchmark_cli(args)
        return 0
    if args.task == "install":
        from .install import run_install
        return run_install(args)

    parser.error(f"Unknown task '{args.task}'. Supported tasks: {', '.join(TASK_CHOICES)}")
    return 1


def run_config(args: argparse.Namespace) -> int:
    """Run config command to manage flexipipe configuration."""
    from .model_storage import (
        get_flexipipe_models_dir,
        get_config_file,
        read_config,
        set_models_dir,
        set_default_backend,
        set_default_output_format,
        get_default_backend,
        get_default_output_format,
        set_default_create_implicit_mwt,
        get_default_create_implicit_mwt,
        set_default_writeback,
        get_default_writeback,
        set_auto_install_extras,
        get_auto_install_extras,
        set_prompt_install_extras,
        get_prompt_install_extras,
        set_default_download_model,
        get_default_download_model,
        set_language_detector,
        get_language_detector,
        set_default_tokenizer,
        get_default_tokenizer,
        set_default_segmenter,
        get_default_segmenter,
        set_default_normalizer,
        get_default_normalizer,
        set_use_reg_for_nlp,
        get_use_reg_for_nlp,
    )
    import os
    
    if args.wizard:
        return _run_config_wizard()

    if args.download_language_model:
        from .language_utils import ensure_fasttext_language_model

        try:
            verbose = getattr(args, "verbose", False) or getattr(args, "debug", False)
            path = ensure_fasttext_language_model(force_download=True, verbose=verbose)
        except RuntimeError as exc:
            print(f"[flexipipe] Failed to download fastText model: {exc}", file=sys.stderr)
            return 1
        else:
            print(f"[flexipipe] fastText language model available at {path}")
            return 0

    if args.refresh_all_caches:
        # Refresh all caches at once
        from .cache_manager import refresh_all_caches
        verbose = getattr(args, "verbose", False) or getattr(args, "debug", False)
        results = refresh_all_caches(verbose=verbose, force=True)
        success_count = sum(1 for v in results.values() if v)
        if success_count == len(results):
            print(f"[flexipipe] Successfully refreshed {success_count} cache(s)")
            return 0
        else:
            print(f"[flexipipe] Refreshed {success_count}/{len(results)} cache(s) (some failed)")
            return 1
    
    if args.set_model_registry_local_dir:
        # Set local model registry directory
        from .model_storage import write_config
        local_dir = Path(args.set_model_registry_local_dir).expanduser().resolve()
        write_config({"model_registry_local_dir": str(local_dir)})
        print(f"[flexipipe] Model registry local directory set to: {local_dir}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        print(f"[flexipipe] Backend registries will be read from: {local_dir}/registries/{{backend}}.json")
        print(f"[flexipipe] Note: This takes precedence over remote URLs. Use for local development.")
        return 0
    
    if args.set_model_registry_base_url:
        # Set model registry base URL
        from .model_storage import write_config
        write_config({"model_registry_base_url": args.set_model_registry_base_url})
        print(f"[flexipipe] Model registry base URL set to: {args.set_model_registry_base_url}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        print(f"[flexipipe] Backend registries will be fetched from: {args.set_model_registry_base_url}/{{backend}}.json")
        return 0
    
    if getattr(args, "set_model_hub_url", None):
        from .model_storage import write_config
        write_config({"model_hub_url": args.set_model_hub_url.rstrip("/")})
        print(f"[flexipipe] flexipipe-hub address set to: {args.set_model_hub_url.rstrip('/')}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0

    if args.set_model_registry_url:
        # Set backend-specific registry URL (format: backend:url)
        from .model_storage import write_config, read_config
        import sys
        parts = args.set_model_registry_url.split(":", 1)
        if len(parts) != 2:
            print(f"[flexipipe] Error: Invalid format. Use 'backend:url' (e.g., flexitag:https://example.com/registry.json)", file=sys.stderr)
            return 1
        backend, url = parts
        config = read_config()
        config[f"model_registry_url_{backend}"] = url
        write_config(config)
        print(f"[flexipipe] Model registry URL for '{backend}' set to: {url}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0
    
    if args.set_models_dir:
        # Set models directory
        models_dir = Path(args.set_models_dir).expanduser().resolve()
        set_models_dir(models_dir)
        print(f"[flexipipe] Models directory set to: {models_dir}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        print(f"[flexipipe] All future model downloads will use this directory")
        return 0
    
    if args.set_default_backend:
        # Set default backend
        set_default_backend(args.set_default_backend)
        print(f"[flexipipe] Default backend set to: {args.set_default_backend}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0
    
    if args.set_default_output_format:
        # Set default output format
        set_default_output_format(args.set_default_output_format)
        print(f"[flexipipe] Default output format set to: {args.set_default_output_format}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0

    if args.set_language_detector:
        set_language_detector(args.set_language_detector)
        print(f"[flexipipe] Language detector set to: {args.set_language_detector}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0
    
    if args.set_default_tokenizer is not None:
        set_default_tokenizer(args.set_default_tokenizer if args.set_default_tokenizer else None)
        if args.set_default_tokenizer:
            print(f"[flexipipe] Default tokenizer set to: {args.set_default_tokenizer}")
        else:
            print(f"[flexipipe] Default tokenizer disabled (will use auto-detection)")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0
    
    if args.set_default_segmenter is not None:
        set_default_segmenter(args.set_default_segmenter if args.set_default_segmenter else None)
        if args.set_default_segmenter:
            print(f"[flexipipe] Default segmenter set to: {args.set_default_segmenter}")
        else:
            print(f"[flexipipe] Default segmenter disabled (will use auto-detection)")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0
    
    if args.set_default_normalizer is not None:
        set_default_normalizer(args.set_default_normalizer if args.set_default_normalizer else None)
        if args.set_default_normalizer:
            print(f"[flexipipe] Default normalizer set to: {args.set_default_normalizer}")
        else:
            print(f"[flexipipe] Default normalizer disabled (will use auto-detection)")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0
    
    if args.set_use_reg_for_nlp is not None:
        set_use_reg_for_nlp(args.set_use_reg_for_nlp)
        status = "enabled" if args.set_use_reg_for_nlp else "disabled"
        print(f"[flexipipe] Use reg for NLP processing set to: {status}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0
    
    if args.set_default_create_implicit_mwt is not None:
        # Set default create_implicit_mwt
        set_default_create_implicit_mwt(args.set_default_create_implicit_mwt)
        status = "enabled" if args.set_default_create_implicit_mwt else "disabled"
        print(f"[flexipipe] Default create-implicit-mwt set to: {status}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0
    
    if args.set_default_writeback is not None:
        # Set default writeback
        set_default_writeback(args.set_default_writeback)
        status = "enabled" if args.set_default_writeback else "disabled"
        print(f"[flexipipe] Default writeback set to: {status}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0

    if args.set_auto_install_extras is not None:
        set_auto_install_extras(args.set_auto_install_extras)
        status = "enabled" if args.set_auto_install_extras else "disabled"
        print(f"[flexipipe] Automatic installation of optional extras set to: {status}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0

    if args.set_prompt_install_extras is not None:
        set_prompt_install_extras(args.set_prompt_install_extras)
        status = "enabled" if args.set_prompt_install_extras else "disabled"
        print(f"[flexipipe] Prompting before installing extras set to: {status}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0

    if args.set_default_download_model is not None:
        set_default_download_model(args.set_default_download_model)
        status = "enabled" if args.set_default_download_model else "disabled"
        print(f"[flexipipe] Automatic model downloading set to: {status}")
        print(f"[flexipipe] Configuration saved to: {get_config_file()}")
        return 0
    
    if args.show:
        # Show current configuration
        config = read_config()
        current_models_dir = get_flexipipe_models_dir(create=False)

        # Gather defaults
        default_backend = get_default_backend()
        default_output_format = get_default_output_format()
        default_create_implicit_mwt = get_default_create_implicit_mwt()
        default_writeback = get_default_writeback()
        auto_install_extras = get_auto_install_extras()
        prompt_install_extras = get_prompt_install_extras()
        default_download_model = get_default_download_model()
        language_detector = get_language_detector() or LANGUAGE_DETECTOR_DEFAULT
        default_tokenizer = get_default_tokenizer()
        default_segmenter = get_default_segmenter()
        default_normalizer = get_default_normalizer()
        use_reg_for_nlp = get_use_reg_for_nlp()

        # Model registry configuration
        from .model_registry import DEFAULT_REGISTRY_BASE_URL

        local_dir = config.get("model_registry_local_dir") or os.environ.get("FLEXIPIPE_MODEL_REGISTRY_LOCAL_DIR")
        if local_dir:
            local_path = Path(local_dir).expanduser().resolve()
            registry_mode = "local"
            registry_info = {
                "mode": "local",
                "local_dir": str(local_path),
                "source": "config" if "model_registry_local_dir" in config else "env",
                "pattern": f"{local_path}/registries/{{backend}}.json",
            }
        else:
            base_url = (
                config.get("model_registry_base_url")
                or os.environ.get("FLEXIPIPE_MODEL_REGISTRY_BASE_URL")
                or DEFAULT_REGISTRY_BASE_URL
            )
            if "model_registry_base_url" in config:
                source = "config"
            elif "FLEXIPIPE_MODEL_REGISTRY_BASE_URL" in os.environ:
                source = "env"
            else:
                source = "default"
            registry_mode = "remote"
            registry_info = {
                "mode": "remote",
                "base_url": base_url,
                "source": source,
                "pattern": f"{base_url}/{{backend}}.json",
            }

        backend_specific = {
            key.replace("model_registry_url_", ""): url
            for key, url in config.items()
            if key.startswith("model_registry_url_")
        }

        # Check models dir source
        if "FLEXIPIPE_MODELS_DIR" in os.environ:
            models_dir_source = "env"
        elif "models_dir" in config:
            models_dir_source = "config"
        else:
            models_dir_source = "default"

        output_format = getattr(args, "output_format", "text") or "text"

        if output_format == "json":
            import json

            data = {
                "config_file": str(get_config_file()),
                "models_dir": str(current_models_dir),
                "models_dir_source": models_dir_source,
                "defaults": {
                    "backend": default_backend or "flexitag",
                    "output_format": default_output_format or "teitok",
                    "create_implicit_mwt": bool(default_create_implicit_mwt),
                    "writeback": bool(default_writeback),
                    "auto_install_extras": bool(auto_install_extras),
                    "prompt_install_extras": bool(prompt_install_extras),
                    "download_model": bool(default_download_model),
                    "language_detector": language_detector,
                    "default_tokenizer": default_tokenizer,
                    "default_segmenter": default_segmenter,
                    "default_normalizer": default_normalizer,
                    "use_reg_for_nlp": bool(use_reg_for_nlp),
                },
                "model_registry": {
                    "mode": registry_mode,
                    **registry_info,
                    "backend_specific": backend_specific,
                },
                "raw_config": config,
            }
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return 0

        # Text output (existing behaviour)
        print("Current flexipipe configuration:")
        print(f"  Config file: {get_config_file()}")
        print(f"  Models directory: {current_models_dir}")

        if models_dir_source == "env":
            print(f"  (set via FLEXIPIPE_MODELS_DIR environment variable)")
        elif models_dir_source == "config":
            print(f"  (configured in config file)")
        else:
            print(f"  (using default location)")

        if default_backend:
            print(f"  Default backend: {default_backend}")
        else:
            print(f"  Default backend: flexitag (not configured)")

        if default_output_format:
            print(f"  Default output format: {default_output_format}")
        else:
            print(f"  Default output format: teitok (not configured)")

        print(f"  Default create-implicit-mwt: {'enabled' if default_create_implicit_mwt else 'disabled'}")
        print(f"  Default writeback: {'enabled' if default_writeback else 'disabled'}")
        print(f"  Auto-install extras: {'enabled' if auto_install_extras else 'disabled'}")
        print(f"  Prompt before installing extras: {'enabled' if prompt_install_extras else 'disabled'}")
        print(f"  Auto-download models: {'enabled' if default_download_model else 'disabled'}")
        print(f"  Language detector: {language_detector}")
        if default_tokenizer:
            print(f"  Default tokenizer: {default_tokenizer}")
        else:
            print(f"  Default tokenizer: (not configured, will use auto-detection)")
        if default_segmenter:
            print(f"  Default segmenter: {default_segmenter}")
        else:
            print(f"  Default segmenter: (not configured, will use auto-detection)")
        if default_normalizer:
            print(f"  Default normalizer: {default_normalizer}")
        else:
            print(f"  Default normalizer: (not configured, will use auto-detection)")
        print(f"  Use reg for NLP: {'enabled' if use_reg_for_nlp else 'disabled'}")

        # Show model registry configuration
        if registry_mode == "local":
            print(f"  Model registry local directory: {registry_info['local_dir']} "
                  f"({'configured in config file' if registry_info['source'] == 'config' else 'set via FLEXIPIPE_MODEL_REGISTRY_LOCAL_DIR environment variable'})")
            print(f"    Registry files: {registry_info['pattern']}")
        else:
            source_desc = {
                "config": "configured in config file",
                "env": "set via FLEXIPIPE_MODEL_REGISTRY_BASE_URL environment variable",
                "default": "using default",
            }[registry_info["source"]]
            print(f"  Model registry base URL: {registry_info['base_url']} ({source_desc})")

        # Show backend-specific URLs
        if backend_specific:
            print(f"  Backend-specific registry URLs:")
            for backend, url in backend_specific.items():
                print(f"    {backend}: {url}")

        if config:
            print("\nAll configuration values:")
            for key, value in config.items():
                print(f"  {key}: {value}")
        return 0
    
    # If no action specified, show help
    print("Configuration options:")
    print("  --set-models-dir <path>                      Set the models directory")
    print("  --set-model-registry-local-dir <path>        Set local directory for registries (for private repos)")
    print("  --set-model-registry-base-url <url>          Set the base URL for backend registries")
    print("  --set-model-registry-url <backend:url>       Set a backend-specific registry URL")
    print("  --refresh-all-caches                         Refresh all model caches at once")
    print("  --set-default-backend <backend>              Set the default backend")
    print("  --set-default-output-format <format>  Set the default output format (teitok, conllu, conllu-ne, json)")
    print("  --set-language-detector <detector>           Set the language detector backend")
    print("  --set-default-tokenizer <tokenizer>          Set the default tokenizer (e.g., 'flexitag', 'sentencepiece', or '' to disable)")
    print("  --set-default-segmenter <segmenter>          Set the default segmenter (e.g., 'flexitag', 'sentencepiece', or '' to disable)")
    print("  --show                           Display current configuration")
    print(f"\nExample: python -m flexipipe config --set-models-dir /Volumes/External/models")
    print(f"Example: python -m flexipipe config --refresh-all-caches")
    print(f"Example: python -m flexipipe config --set-default-backend spacy")
    print(f"Example: python -m flexipipe config --set-default-output-format conllu")
    return 0


def _prompt_with_default(prompt: str, default: Optional[str] = None) -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value or (default or "")


def _prompt_bool(prompt: str, default: bool) -> bool:
    default_text = "Y/n" if default else "y/N"
    while True:
        response = input(f"{prompt} ({default_text}): ").strip().lower()
        if not response:
            return default
        if response in {"y", "yes"}:
            return True
        if response in {"n", "no"}:
            return False
        print("Please answer 'y' or 'n'.")


def _prompt_choice(prompt: str, choices: List[str], default: Optional[str] = None) -> str:
    options = "/".join(choices)
    default_suffix = f" [{default}]" if default else ""
    while True:
        response = input(f"{prompt} ({options}){default_suffix}: ").strip().lower()
        if not response and default:
            return default
        if response in choices:
            return response
        print(f"Please choose one of: {options}")


def _prefetch_backend_registries(backends: Collection[str], *, verbose: bool = False) -> None:
    """
    Prefetch registry entries for given backends so auto-selection works immediately.
    """
    if not backends:
        return
    from .backend_registry import get_model_entries

    for backend in backends:
        try:
            if verbose:
                print(f"[flexipipe] Prefetching registry for backend '{backend}'...")
            get_model_entries(
                backend,
                use_cache=False,
                refresh_cache=True,
                verbose=verbose,
            )
        except Exception as exc:
            if verbose:
                print(f"[flexipipe] Warning: failed to prefetch registry for backend '{backend}': {exc}")


def _run_config_wizard() -> int:
    from .model_storage import (
        get_flexipipe_models_dir,
        set_models_dir,
        get_default_backend,
        set_default_backend,
        get_default_output_format,
        set_default_output_format,
        get_default_create_implicit_mwt,
        set_default_create_implicit_mwt,
        get_default_writeback,
        set_default_writeback,
        get_auto_install_extras,
        set_auto_install_extras,
        get_prompt_install_extras,
        set_prompt_install_extras,
        get_language_detector,
        set_language_detector,
    )
    from .language_utils import ensure_fasttext_language_model

    print("\n=== Flexipipe Configuration Wizard ===\n")
    current_models_dir = str(get_flexipipe_models_dir(create=False))
    new_dir = _prompt_with_default("Models directory", current_models_dir)
    if new_dir and new_dir != current_models_dir:
        set_models_dir(new_dir)
        print(f"[flexipipe] Models directory set to {new_dir}")

    backend_choices = get_backend_choices()
    current_backend = get_default_backend() or "flexitag"
    backend = _prompt_choice("Default backend", backend_choices, default=current_backend)
    set_default_backend(backend)

    output_choices = ["teitok", "conllu", "conllu-ne", "json"]
    current_output = get_default_output_format() or "teitok"
    output_format = _prompt_choice("Default output format", output_choices, default=current_output)
    set_default_output_format(output_format)

    detector_choices = sorted(list_language_detectors().keys())
    current_detector = get_language_detector() or LANGUAGE_DETECTOR_DEFAULT
    language_detector = _prompt_choice(
        "Default language detector",
        detector_choices,
        default=current_detector,
    )
    set_language_detector(language_detector)

    create_mwt = _prompt_bool(
        "Create implicit multi-word tokens by default?",
        get_default_create_implicit_mwt(),
    )
    set_default_create_implicit_mwt(create_mwt)

    needs_writeback_prompt = backend == "flexitag" or output_format == "teitok"
    if needs_writeback_prompt:
        writeback = _prompt_bool(
            "Enable writeback mode by default?",
            get_default_writeback(),
        )
    else:
        writeback = False
    set_default_writeback(writeback)

    auto_install = _prompt_bool(
        "Automatically install missing optional extras?",
        get_auto_install_extras(),
    )
    set_auto_install_extras(auto_install)

    if auto_install:
        set_prompt_install_extras(get_prompt_install_extras())
    else:
        prompt_install = _prompt_bool(
            "Prompt before installing extras (when auto-install is disabled)?",
            get_prompt_install_extras(),
        )
        set_prompt_install_extras(prompt_install)

    if language_detector == "fasttext":
        if _prompt_bool("Download fastText language detection model now?", True):
            try:
                # In wizard mode, show download progress
                path = ensure_fasttext_language_model(verbose=True)
                print(f"[flexipipe] fastText language model ready at {path}")
            except RuntimeError as exc:
                print(f"[flexipipe] Failed to prepare language model: {exc}")
    else:
        print(f"[flexipipe] Skipping fastText download (language detector '{language_detector}' does not require it).")

    print("\n[flexipipe] Prefetching model registries for installed backends (this may take a moment)...")
    _prefetch_backend_registries(_get_language_backend_priority(), verbose=True)

    print("\n[flexipipe] Wizard complete. Run 'python -m flexipipe config --show' to review settings.\n")
    return 0


