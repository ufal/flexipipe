# Guidance for AI assistants working on flexipipe

flexipipe runs NLP tools (tokenisers, taggers, lemmatisers, parsers, normalisers, named-entity
recognisers) on TEITOK XML, CoNLL-U and raw text, behind one command line and one document model, and
writes the results back into TEITOK files. This file is for changes made in a copy, a fork or an installation
of flexipipe for local needs. The maintainers' own development follows the project's conventions instead.

## The one rule

Do not change flexipipe's own files for a local need. They are replaced on every update, and your change is
lost or conflicts. Put the change in an extension point (below); it keeps working across updates.

## Where your change goes

| You want to… | Do this | Lives in | Start from |
|---|---|---|---|
| Use another tagger, parser, normaliser or NLP service | A **backend plugin**: your own small Python package that registers a `BackendSpec` under the entry-point group `flexipipe.backends` | Your own package (`pip install` it beside flexipipe) | The recipe below; `flexipipe/backends/udkanbun.py` (local model), `flexipipe/backends/udpipe.py` (REST service) |
| Offer your own models for an existing or new backend | A model registry JSON at a URL of yours, named in your backend's `model_registry_url` | Your own site or repository | `BackendSpec` in `flexipipe/backend_spec.py`; `flexipipe info models` |
| Choose backends, models and options per language or per corpus | Configuration, no code: `flexipipe config`, and in TEITOK the flexipipe set-up page (corpus defaults, models per language, profiles) | Settings | `flexipipe config --help`; `teitok_modules/README.md` |
| Use flexipipe from your own Python code | Import it: `from flexipipe import FlexiPipeline, load_teitok, update_teitok, conllu_to_document, document_to_conllu` | Your own code | `wiki/Quick-Start.md` |
| Read or write another file format | Convert to or from CoNLL-U or TEITOK XML outside flexipipe (flexiconv converts many formats into TEITOK) | Your own script, or flexiconv | `flexipipe convert --help` |

## Recipe: a backend plugin

```toml
# pyproject.toml of your package
[project.entry-points."flexipipe.backends"]
mytagger = "flexipipe_mytagger:BACKEND_SPEC"
```

```python
# flexipipe_mytagger/__init__.py
from flexipipe.backend_spec import BackendSpec
from flexipipe.backend_utils import validate_backend_kwargs
from flexipipe.neural_backend import BackendManager, NeuralResult


class MyTagger(BackendManager):
    def __init__(self, model_name=None, language=None):
        ...  # load the model once, here

    def tag(self, document, *, overrides=None, preserve_pos_tags=False, components=None, use_raw_text=False):
        # document: flexipipe.doc.Document. Fill in the token fields (lemma, upos, xpos, feats, head,
        # deprel, …) and keep tokens, their ids and space_after as they come in.
        return NeuralResult(document=document, stats={})

    def supports_training(self):
        return False

    def train(self, train_data, output_dir, *, dev_data=None, **kwargs):
        raise NotImplementedError


def _create(*, model_name=None, language=None, **kwargs):
    validate_backend_kwargs(kwargs, "MyTagger", allowed_extra=["download_model", "training", "model_path"])
    return MyTagger(model_name=model_name, language=language)


BACKEND_SPEC = BackendSpec(
    name="mytagger",
    description="MyTagger - what it does, for which languages",
    factory=_create,
    url="https://example.org/mytagger",
    install_instructions="pip install flexipipe-mytagger",
)
```

After `pip install -e .` of your package, `flexipipe info backends` lists it and
`flexipipe process --backend mytagger …` runs it. A tool that speaks CoNLL-U can hand its output to
`flexipipe.conllu.parse_conllu_from_backend(conllu_text, document)`, which maps it back onto the input
document. Look at the built-in backends in `flexipipe/backends/` for model listing (`get_model_entries`,
`list_models`) and for REST services (`is_rest=True`).

## Belongs in another repository

| You want to… | Repository |
|---|---|
| Convert other formats (TEI, PAGE, ELAN, PDF, …) into TEITOK | flexiconv |
| Search the tagged corpus, or change how search results look | flexicorp (interface), pando (engine) |
| Align texts or tokens across languages | flexalign |
| Speech transcription, OCR | flexasr, flexocr |

## Use these, do not re-implement them

- `flexipipe/doc.py`: `Document`, `Sentence`, `Token`, `SubToken`, the one document model. Do not invent your
  own token structure.
- `flexipipe/teitok.py`: `load_teitok`, `update_teitok`: reading and writing back TEITOK XML.
- `flexipipe/conllu.py`: `conllu_to_document`, `document_to_conllu`, `parse_conllu_from_backend`.
- `flexipipe/dependency_utils.py`: `ensure_extra_installed`, for optional Python dependencies of a backend.
- `flexipipe/backend_utils.py`: `validate_backend_kwargs`, so unknown options give a clear error.
- `flexipipe/language_utils.py`: `build_model_entry`, for model listings that `flexipipe info models` can show.

## Do not edit

- `flexipipe/teitok.py` and the other TEITOK write-back code: it changes existing XML files that may hold
  hand corrections, and depends on byte-exact round trips covered by tests.
- `flexipipe/backend_registry.py`, `flexipipe/_cli.py`: register a plugin instead of adding a backend here.
- `flexipipe/backends/*`: the built-in backends; copy one into your own package if you need a variant, under a
  new name.
- `teitok_modules/*`: the TEITOK pages, replaced on every install.

## House rules

- **Never write TEITOK XML yourself.** No regular expressions on XML, no re-serialising a file: go through
  `update_teitok`, which changes only what the run produced and keeps everything else as it was.
- **Never overwrite an output file that already exists** unless the user explicitly asked for it: it may hold
  hand corrections.
- **Keep token ids and tokenisation as they come in** unless your backend's job is tokenisation.
- **No silent downloads.** Models are installed by an explicit command; say how large they are.
- **One job per module, small functions.** A plugin is a small package, not one large file.

## Checking your change

- `flexipipe info backends`: your backend is listed, with its status.
- `flexipipe process --backend mytagger --input sample.conllu --output-format conllu`: runs end to end.
- `flexipipe benchmark --help`: compare your backend with others on a gold file.
- Run flexipipe's tests (`pytest tests/`) if you changed anything in flexipipe itself; a plugin should need no
  change to them.

## If nothing fits

Build it as a plugin anyway, as small as possible, and do not patch flexipipe's files to make it fit. Then
open an issue at https://github.com/ufal/flexipipe/issues that names the hook you were missing ("I needed X to
be able to Y"). We add hooks for what people actually need.
