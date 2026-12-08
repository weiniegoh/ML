"""Rolingo Streamlit interface.

Run with: streamlit run app.py
Place the model exports and the Colab validation, test, and recommender files next to this file.
Place the evaluated Colab rolingo_assets.json beside this file for learner vocabulary and next-word suggestions.
The Results panel calculates macro and weighted Precision, Recall and F1 from `stage7_independent_test_predictions.csv` (or reads the optional extended metrics CSV).
"""

import json
import random
import re
from collections import Counter
from html import escape
from pathlib import Path
from pickle import UnpicklingError

import altair as alt
import joblib
import pandas as pd
import streamlit as st


LSTM_LABEL = "Character LSTM"
MODEL_EXPORTS = {
    "Logistic Regression": (
        "stage6_model1_logistic_dictionary.joblib",
        "Model 1 — Character N-gram + Logistic Regression",
    ),
    LSTM_LABEL: (
        "stage6_model2_char_lstm.pt",
        "Model 2 — Character-Level LSTM Encoder-Decoder",
    ),
    "Linear SVM": (
        "stage6_model3_char_ngram_linear_svm.joblib",
        "Model 3 — Character N-gram + Linear SVM",
    ),
}
MODEL_EXPORT_ALIASES = {
    "Logistic Regression": (
        "stage6_model1_logistic_dictionary.joblib",
        "stage6_model1_char_ngram_logistic.joblib",
        "stage6_model1_logistic_raw.joblib",
    ),
    LSTM_LABEL: ("stage6_model2_char_lstm.pt",),
    "Linear SVM": ("stage6_model3_char_ngram_linear_svm.joblib",),
}
COMPARISON_FILE = "stage6_6_three_model_dictionary_ablation_long.csv"
TEST_COMPARISON_FILE = "stage7_independent_test_model_comparison.csv"
TEST_PREDICTIONS_FILE = "stage7_independent_test_predictions.csv"
RECOMMENDER_METRICS_FILE = "stage8_streamlit_recommender_metrics.csv"
UNSEEN_GROUP_FILE = "stage7_independent_test_unseen_group_summary.csv"
EXTENDED_METRICS_FILE = "stage7_independent_test_extended_metrics.csv"
CONDITIONS = {
    "Without Dictionary Preprocessing": "Without dictionary",
    "With Dictionary Preprocessing": "With dictionary",
}
# Same token pattern as tokenize_raw in the notebook.
TOKEN_PATTERN = re.compile(r"\d+(?:[.,]\d+)+|[^\W_]+(?:[-'’][^\W_]+)*", re.UNICODE)
EXAMPLE = "Jange lupe bawok payung kalau hujo."
MAX_INPUT_CHARS = 2000
RECOMMENDER_EXAMPLE = "aku nak"
QUIZ_QUESTIONS_PER_ROUND = 5
PAGE_STYLE = """
<style>
.stApp { background: #f7faf8; color: #182d25; }
[data-testid="stHeader"] { background: #f7faf8; }
[data-testid="stAppViewContainer"] .block-container { max-width: 1180px; padding: 2.2rem 1.5rem 4rem; }
.rolingo-brand {
    display: flex; align-items: center; gap: .65rem;
    font-size: 1.65rem; line-height: 1.1; font-weight: 850;
    letter-spacing: -.04em; color: #172d2d; min-height: 2.8rem;
}
.rolingo-mark {
    display: inline-grid; place-items: center; width: 2.25rem; height: 2.25rem;
    border-radius: .65rem; background: #225b56; color: #fff;
    font-size: 1.2rem; transform: rotate(-7deg);
}
.rolingo-hero {
    position: relative; overflow: hidden; isolation: isolate;
    background: #dbf2e6; color: #182d25; border-radius: 1.4rem;
    padding: clamp(1.4rem, 5vw, 2.6rem); margin: .2rem 0 .65rem;
    animation: rolingo-appear .25s ease-out both;
}
.rolingo-hero.learner { background: #ffede6; }
.rolingo-hero.results { background: #e9efff; }
.rolingo-hero::after {
    content: ""; position: absolute; z-index: -1; width: 9rem; height: 9rem;
    right: -1rem; top: -2rem; border: 1.3rem solid #aedbc6; border-radius: 50%;
}
.rolingo-hero.learner::after { border-color: #facbbc; }
.rolingo-hero.results::after { border-color: #c7d5fa; }
.rolingo-hero h1 {
    padding: 0; margin: 0 0 .45rem; line-height: 1.06; color: #182d25;
    font-size: clamp(2rem, 6vw, 3rem); letter-spacing: -.05em;
}
.rolingo-hero p { max-width: 33rem; margin: 0; color: #31473c; }
[data-testid="stRadio"] [role="radiogroup"] { gap: .55rem; flex-wrap: wrap; }
[data-testid="stRadio"] label {
    background: #fff; border: 1px solid #d7e4db; border-radius: 2rem;
    padding: .3rem .85rem .3rem .55rem; margin: 0; color: #182d25;
}
[data-testid="stRadio"] label:has(input:checked) { background: #dbf2e6; border-color: #4d866e; }
[data-testid="stRadio"] label p, [data-testid="stTextArea"] label p { color: #182d25; }
.st-key-main_navigation {
    padding: .6rem 0 .85rem;
    border-bottom: 1px solid #dce5e0;
}
.st-key-main_navigation button, .st-key-results_navigation button {
    width: 100%; min-height: 2.8rem; border-radius: .65rem; white-space: normal;
}
.st-key-main_navigation button p, .st-key-results_navigation button p { font-weight: 750; }
.st-key-main_navigation button[kind="secondary"] {
    border-color: transparent; background: transparent;
}
.st-key-main_navigation button[kind="primary"] {
    color: #174b47; border-color: #c9e3d8; background: #e4f2ec;
}
.st-key-main_navigation button:hover { border-color: #aacabc; background: #edf6f1; color: #174b47; }

.rolingo-tool-intro {
    text-align: center; padding: clamp(2.9rem, 8vw, 5.5rem) 0 clamp(1.65rem, 4vw, 2.75rem);
}
.rolingo-tool-intro h1 {
    margin: 0 auto .8rem; padding: 0; max-width: 20ch;
    font-size: clamp(2.45rem, 6vw, 4.45rem); line-height: 1.02;
    letter-spacing: -.06em; color: #172d2d;
    text-wrap: balance;
}
.rolingo-tool-intro p {
    color: #48605c; font-size: clamp(1rem, 2.1vw, 1.18rem);
    max-width: 44ch; margin: 0 auto; text-wrap: pretty;
}
.st-key-home_cards {
    padding: clamp(.75rem, 2vw, 1.3rem);
    border: 1px solid #e1e9e3; border-radius: 1.35rem; background: #edf3ee;
}
.st-key-home_cards button {
    width: 100%; min-height: 13rem; padding: 1.2rem;
    display: flex; flex-direction: column; align-items: flex-start; justify-content: flex-start;
    gap: .9rem; text-align: left; white-space: normal; position: relative;
    background: #fff; color: #223a38; border: 1px solid #d9e5df;
    border-radius: 1rem; box-shadow: 0 3px 8px rgba(27, 54, 46, .05);
}
.st-key-home_cards button::after {
    content: "↗" / ""; position: absolute; top: 1.2rem; right: 1.2rem;
    color: var(--tool-color, #225b56); font-size: 1.05rem;
}
.st-key-home_cards button [data-testid="stIconMaterial"] {
    display: inline-grid; place-items: center; width: 2.65rem; height: 2.65rem;
    border-radius: .75rem; color: var(--tool-color, #225b56);
    background: var(--tool-background, #e3f4eb); font-size: 1.45rem;
}
.st-key-home_cards button p { font-size: .95rem; line-height: 1.4; margin: 0; }
.st-key-home_cards button strong {
    display: inline-block; margin-bottom: .4rem; color: #172d2d; font-size: 1.15rem;
}
.st-key-home_cards button:hover {
    background: #fff; border-color: var(--tool-color, #225b56);
    color: #223a38; transform: translateY(-3px);
}
.st-key-home_card_lemma { --tool-color: #235c56; --tool-background: #e4f3ed; }
.st-key-home_card_vocabulary { --tool-color: #584b8a; --tool-background: #f0ecfa; }
.st-key-home_card_quiz { --tool-color: #8a491d; --tool-background: #faf0df; }
.st-key-home_card_results { --tool-color: #325882; --tool-background: #e8eff8; }
.st-key-home_cards button:focus-visible, .st-key-main_navigation button:focus-visible,
.st-key-results_navigation button:focus-visible {
    outline: 3px solid #225b56; outline-offset: 3px;
}
[data-testid="stTabs"] button { font-size: 1rem; font-weight: 700; padding: .7rem 1rem; }
[data-testid="stTabs"] [aria-selected="true"] { color: #205f48; }
[data-testid="stTextArea"] textarea {
    background: #fff; color: #182d25; border-radius: .65rem;
}
[data-testid="stTextArea"] textarea::placeholder { color: #53645b; opacity: 1; }
[data-testid="stTextArea"] [data-baseweb="textarea"] {
    background: #fff; border-color: #adc0b4; border-radius: .75rem;
}
.stButton button {
    border-radius: .7rem; color: #205f48; background: #fff;
    border-color: #91ac9e; transition: background .15s, transform .15s;
}
.stButton button[kind="primary"] { color: #fff; background: #205f48; border-color: #205f48; }
.stButton button:hover { background: #e7f5ed; color: #182d25; transform: translateY(-1px); }
.stButton button[kind="primary"]:hover { background: #174735; color: #fff; }
[data-testid="stExpander"] summary { border-radius: .7rem; }
.rolingo-celebrate {
    font-size: 3rem; color: #205f48; width: max-content;
    animation: rolingo-pop .45s ease-out both;
}
@keyframes rolingo-pop { from { opacity: 0; transform: scale(.6) rotate(-12deg); } to { opacity: 1; transform: scale(1) rotate(0); } }
@keyframes rolingo-appear { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: translateY(0); } }
@media (prefers-reduced-motion: reduce) {
    .rolingo-hero, .rolingo-celebrate { animation: none; }
    .stButton button { transition: none; }
}
.rolingo-sentence-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: .8rem; margin-bottom: .25rem;
}
.rolingo-sentence {
    background: #fff; border: 1px solid #d6e4da; border-radius: 1rem;
    padding: 1rem 1.15rem; color: #182d25; overflow-wrap: anywhere;
}
.rolingo-sentence.safe { background: #e8f8ed; border-color: #b6dcc4; }
.rolingo-sentence.model { background: #fff; border-left: .25rem solid #7a9b8a; margin-top: .35rem; }
.rolingo-kicker { font-size: .76rem; font-weight: 800; letter-spacing: .055em; color: #3b6250; text-transform: uppercase; }
.rolingo-sentence p { white-space: pre-wrap; margin: .45rem 0 0; line-height: 1.7; font-size: clamp(1.05rem, 3.2vw, 1.3rem); color: #182d25; }
.rolingo-reviewed { border-radius: .32rem; background: #d7f0de; color: #174735; padding: .12em .24em; font-weight: 650; }
.rolingo-unverified { border-radius: .32rem; background: #fff0ce; color: #684407; padding: .12em .24em; border-bottom: 1px dotted #9a610c; }
.rolingo-highlight-key { display: flex; flex-wrap: wrap; gap: .55rem 1.1rem; margin: .55rem 0 1rem; color: #31473c; font-size: .92rem; }
.rolingo-table { overflow: auto; max-height: 28rem; border: 1px solid #d6e4da; border-radius: .9rem; }
.rolingo-table:focus-visible { outline: 2px solid #205f48; outline-offset: 3px; }
.rolingo-table table { width: 100%; margin: 0; border-collapse: separate; border-spacing: 0; }
.rolingo-table td, .rolingo-table th { padding: .6rem .8rem; text-align: left; color: #182d25; white-space: nowrap; }
.rolingo-table tbody tr:nth-child(odd) { background: #fff; }
.rolingo-table thead th { position: sticky; top: 0; z-index: 1; background: #e8f3eb; }
.rolingo-lex {
    background: #fff; border: 1px solid #e1ddd5; border-radius: 1.15rem; padding: 1.2rem;
    margin-bottom: .8rem; animation: rolingo-appear .25s ease-out both; color: #182d25;
}
.rolingo-lex h3 { margin: .2rem 0 .65rem; padding: 0; font-size: 1.75rem; color: #182d25; }
.rolingo-lex-tags { display: flex; flex-wrap: wrap; gap: .5rem; margin-bottom: 1rem; }
.rolingo-lex-tags span { background: #e6f4eb; color: #20523e; border-radius: 2rem; padding: .25rem .65rem; font-size: .86rem; }
.rolingo-lex p { margin: .3rem 0 .8rem; color: #182d25; white-space: pre-wrap; overflow-wrap: anywhere; }
.rolingo-lex-example { margin-top: .6rem; background: #fff1e9; border-left: .22rem solid #c87355; border-radius: .55rem; padding: .75rem .85rem; }
.rolingo-lex-example p { margin-bottom: 0; }
.rolingo-flashcard {
    background: linear-gradient(135deg, #fffaf2 0%, #fff0e8 100%);
    border: 1px solid #f0d4c4; border-radius: 1.3rem; padding: 1.4rem 1.5rem;
    margin: .8rem 0 1rem; box-shadow: 0 8px 22px rgba(111, 70, 48, .08);
    animation: rolingo-appear .25s ease-out both;
}
.rolingo-flashcard-top { display: flex; justify-content: space-between; align-items: center; gap: .8rem; }
.rolingo-flashcard-label { color: #82523d; font-size: .76rem; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; }
.rolingo-flashcard-count { color: #7a6558; font-size: .88rem; }
.rolingo-flashcard-word { color: #34251f; font-size: clamp(2rem, 6vw, 3.1rem); font-weight: 850; letter-spacing: -.04em; line-height: 1.1; margin: 1rem 0 .55rem; }
.rolingo-flashcard-hint { color: #66584f; margin: 0; }
.rolingo-flashcard-answer { background: #e8f8ed; border: 1px solid #b6dcc4; border-radius: .85rem; padding: 1rem 1.1rem; margin: .8rem 0; color: #174735; }
.rolingo-flashcard-answer strong { font-size: 1.45rem; }
.rolingo-nav-caption { color: #53645b; font-size: .9rem; margin: -.2rem 0 1rem; }
@media (max-width: 620px) { .rolingo-sentence-grid { grid-template-columns: 1fr; } }
@media (max-width: 890px) {
    .st-key-home_cards [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    .st-key-home_cards [data-testid="stColumn"] { min-width: 0; flex: 1 1 42%; }
}
@media (max-width: 700px) {
    .st-key-main_navigation [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    .st-key-main_navigation [data-testid="stColumn"] { min-width: 0; flex: 1 1 42%; }
    .st-key-main_navigation [data-testid="stColumn"]:first-child { flex-basis: 100%; }
}
@media (max-width: 500px) {
    .st-key-home_cards [data-testid="stColumn"] { flex: 1 1 100%; width: 100%; }
    .st-key-home_cards button { min-height: 10rem; }
}
@media (prefers-reduced-motion: reduce) { .rolingo-lex { animation: none; } }
</style>
"""


def locate_export(filename: str):
    paths = (Path(__file__).resolve().parent / filename, Path("/content") / filename)
    return next((path for path in paths if path.is_file()), None)


def locate_model_export(label: str):
    """Find the model file using current and earlier project export names."""
    candidates = MODEL_EXPORT_ALIASES.get(label, (MODEL_EXPORTS[label][0],))
    return next((path for name in candidates if (path := locate_export(name)) is not None), None)


@st.cache_resource(show_spinner=False)
def load_edit_model(path: str, modified_at: int):
    """Reload the project's Colab export when the file changes."""
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def load_lstm(path: str, modified_at: int):
    import torch
    from torch import nn

    class CharacterLevelLSTMEncoderDecoder(nn.Module):
        """Inference layers with the same parameter names as Colab Model 2."""

        def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, padding_idx):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
            self.encoder = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
            self.decoder = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
            self.output_layer = nn.Linear(hidden_dim, vocab_size)

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocabulary = checkpoint["char_vocabulary"]
    char_to_index = {char: index for index, char in enumerate(vocabulary)}
    model = CharacterLevelLSTMEncoderDecoder(
        len(vocabulary),
        checkpoint["embedding_dim"],
        checkpoint["hidden_dim"],
        checkpoint["num_layers"],
        char_to_index["<PAD>"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocabulary, char_to_index, checkpoint["max_word_chars"]


def predict_lstm(words, path):
    import torch

    model, vocabulary, char_to_index, max_chars = load_lstm(str(path), path.stat().st_mtime_ns)
    start = char_to_index["<SOS>"]
    end = char_to_index["<EOS>"]
    unknown = char_to_index["<UNK>"]
    ignored = {char_to_index["<PAD>"], unknown, start}

    predictions = []
    with torch.inference_mode():
        for word in words:
            ids = [char_to_index.get(char, unknown) for char in word[:max_chars]] + [end]
            # There is one unpadded word in this batch. Its last state includes EOS.
            source = torch.tensor([ids], dtype=torch.long)
            _, state = model.encoder(model.embedding(source))
            next_token = torch.tensor([[start]], dtype=torch.long)
            characters = []
            for _ in range(max_chars):
                decoded, state = model.decoder(model.embedding(next_token), state)
                next_token = model.output_layer(decoded).argmax(dim=-1)
                index = next_token.item()
                if index == end:
                    break
                if index not in ignored:
                    characters.append(vocabulary[index])
            predictions.append("".join(characters).strip() or word)

    return predictions


def predict_model(label, words, path):
    if label == LSTM_LABEL:
        return predict_lstm(words, path)

    model = load_edit_model(str(path), path.stat().st_mtime_ns)
    model_words = [str(word).strip().casefold() for word in words]
    return model.predict(model_words).astype(str).tolist()


def apply_edit_action(word: str, action: str) -> str:
    """Apply the edit classes produced by the notebook's Model 1."""
    if action == "KEEP":
        return word

    try:
        if action.startswith(("DROP_PREFIX:", "DROP_SUFFIX:")):
            operation, remove = action.split(":", maxsplit=1)
            count = int(remove)
            if not 0 < count < len(word):
                return word
            return word[count:] if operation == "DROP_PREFIX" else word[:-count]

        edit = json.loads(action)
        prefix = min(max(0, int(edit["prefix_length"])), len(word))
        suffix = min(max(0, int(edit["suffix_length"])), len(word) - prefix)
        return word[:prefix] + str(edit["replacement"]) + (word[-suffix:] if suffix else "")
    except (ValueError, TypeError, KeyError):
        return word


def set_example(page: str, example: str = EXAMPLE):
    st.session_state[f"{page}_input"] = example
    st.session_state[f"{page}_draft"] = example


def remember_input(page: str):
    st.session_state[f"{page}_draft"] = st.session_state[f"{page}_input"]


def text_input(page: str, label: str, placeholder: str):
    # Widget state is removed when its page is hidden. Keep a separate draft.
    widget_key = f"{page}_input"
    if widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state.get(f"{page}_draft", "")

    st.button("Try an example", icon=":material/lightbulb:", key=f"{page}_example", on_click=set_example, args=(page,))
    return st.text_area(
        label,
        key=widget_key,
        placeholder=placeholder,
        height=132,
        max_chars=MAX_INPUT_CHARS,
        on_change=remember_input,
        args=(page,),
    )


ASSET_FILE = "rolingo_assets.json"
GLOSSARY_FILE = "rolingo_glossary.csv"
PREPROCESSING_FILE = "rolingo_preprocessing.json.gz"
CONTEXT_BOUNDARY = re.compile(r"[.!?;\n]+")


@st.cache_data(show_spinner=False)
def read_assets(path: str, modified_at: int):
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Unexpected Rolingo asset format")
    if not (
        isinstance(data.get("learner"), list)
        and isinstance(data.get("dictionary"), dict)
        and isinstance(data.get("recommendations"), dict)
    ):
        raise ValueError("Incomplete Rolingo asset file")
    return data


def project_assets():
    path = locate_export(ASSET_FILE)
    if path is None:
        return {}
    try:
        return read_assets(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError, TypeError):
        st.warning(f"{ASSET_FILE} could not be read. You can regenerate it in Colab.")
        return {}


def learner_entries(assets):
    entries = {}
    for row in assets.get("learner", []):
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip()
            for key in ("word", "standard", "lemma", "meaning")
        ):
            continue
        word = row["word"].casefold().strip()
        entries[word] = {**row, "word": word, "example": str(row.get("example") or "")}
    return entries


@st.cache_data(show_spinner=False)
def read_glossary(path: str, modified_at: int):
    rows = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not {"word", "meaning"}.issubset(rows.columns):
        raise ValueError("Missing word or meaning column")
    definitions = {}
    for row in rows.to_dict("records"):
        word = " ".join(row["word"].casefold().split())
        meaning = row["meaning"].strip()
        if word and meaning:
            definitions[word] = (meaning, row.get("example", "").strip())
    return definitions


def learner_glossary():
    definitions = {}
    path = locate_export(GLOSSARY_FILE)
    if path is not None:
        try:
            definitions.update(read_glossary(str(path), path.stat().st_mtime_ns))
        except (OSError, ValueError, TypeError):
            st.warning(f"{GLOSSARY_FILE} could not be read. It needs word and meaning columns.")
    return definitions


def reviewed_spellings(assets):
    return assets.get("dictionary", {})


def matching_entries(text, entries, spellings, glossary):
    tokens = list(TOKEN_PATTERN.finditer(text))
    words = [token.group().casefold() for token in tokens]
    max_phrase = max((len(key.split()) for source in (entries, glossary, spellings) for key in source), default=1)
    matches = {}
    unmatched = {}
    position = 0
    while position < len(words):
        for size in range(min(max_phrase, len(words) - position), 0, -1):
            end = position + size
            if any(
                not text[tokens[i].end():tokens[i + 1].start()].isspace()
                or "\n" in text[tokens[i].end():tokens[i + 1].start()]
                for i in range(position, end - 1)
            ):
                continue
            key = " ".join(words[position:end])
            if key in entries:
                matches[key] = entries[key]
                position = end
                break

            standard = spellings.get(key, key)
            if standard in glossary:
                meaning, example = glossary[standard]
                matches[key] = dict(word=key, standard=standard, lemma=standard, meaning=meaning, example=example)
            elif standard != key and standard in entries:
                matches[key] = {**entries[standard], "word": key}
            else:
                continue
            position = end
            break
        else:
            word = words[position]
            if any(char.isalpha() for char in word):
                unmatched.setdefault(word, tokens[position].group())
            position += 1
    return list(matches.values()), list(unmatched.values())


def text_with_suggestion(text: str, word: str) -> str:
    separator = " " if text and not text[-1].isspace() else ""
    return text + separator + word + " "


def append_suggestion(word: str):
    current = st.session_state.get("lemma_input", "")
    updated = text_with_suggestion(current, word)
    if len(updated) <= MAX_INPUT_CHARS:
        set_example("lemma", updated)


def recommend_words(text, recommendations):
    """Use the same two-word backoff and ranking evaluated in Colab Stage 8.2."""
    segment = CONTEXT_BOUNDARY.split(text.casefold())[-1]
    words = TOKEN_PATTERN.findall(segment)
    for size in range(min(2, len(words)), -1, -1):
        context = " ".join(words[-size:]) if size else ""
        candidates = recommendations.get(context)
        if isinstance(candidates, list) and candidates:
            return [word for word in candidates if isinstance(word, str)][:3]
    return []


def render_recommendations(text, assets):
    recommendations = assets.get("recommendations", {})
    if not recommendations:
        st.caption(f"Add `{ASSET_FILE}` beside the app to enable next-word suggestions.")
        return

    st.markdown("**Next-word suggestions**")
    st.button(
        "Try “aku nak”", key="recommendation_example",
        on_click=set_example, args=("lemma", RECOMMENDER_EXAMPLE),
    )
    suggestions = recommend_words(text, recommendations)
    if suggestions:
        columns = st.columns(len(suggestions))
        for index, (column, word) in enumerate(zip(columns, suggestions, strict=True)):
            column.button(
                word, key=f"suggestion_{index}", on_click=append_suggestion, args=(word,),
                width="stretch", disabled=len(text_with_suggestion(text, word)) > MAX_INPUT_CHARS,
            )
    else:
        st.caption("No suggestions for this text.")
    st.caption("Press Ctrl+Enter or click outside the text box to refresh. Click a word to add it.")


def show_vocabulary(entries, assets):
    entered = text_input("learner", "What would you like to understand?", "Type a word or paste a message…")
    if st.button("Look up words", icon=":material/search:", key="look_up", type="primary"):
        st.session_state["lookup_input"] = entered

    if st.session_state.get("lookup_input") != entered:
        return
    if not entered.strip():
        st.warning("Enter a word, phrase or message to look up.")
        return

    glossary = learner_glossary()
    matches, unmatched = matching_entries(entered, entries, reviewed_spellings(assets), glossary)
    if not matches:
        st.info("No matching explanation was found.")
    else:
        st.subheader("Words in your message")
    has_context = len(TOKEN_PATTERN.findall(entered)) > 1
    for row in matches:
        usage = row.get("example") or (entered if has_context else "")
        usage_label = "Example sentence" if row.get("example") else "Example sentence"
        example = (
            f'<div class="rolingo-lex-example"><div class="rolingo-kicker">{usage_label}</div>'
            f'<p dir="auto">{escape(usage)}</p></div>' if usage else ""
        )
        st.markdown(
            f'<article class="rolingo-lex"><div class="rolingo-kicker">Rojak word</div>'
            f'<h3>{escape(row["word"])}</h3>'
            f'<div class="rolingo-lex-tags"><span>Standard Malay · {escape(row["standard"])}</span>'
            f'<span>Lemma · {escape(row["lemma"])}</span></div>'
            f'<div class="rolingo-kicker">Meaning and explanation</div>'
            f'<p>{escape(row["meaning"])}</p>{example}</article>',
            unsafe_allow_html=True,
        )

    if unmatched:
        st.markdown("**No explanation found**")
        st.text(", ".join(unmatched))

        if glossary or entries:
            render_learner_suggestions(unmatched, entries, glossary)


def render_learner_suggestions(unmatched, entries, glossary):
    if not st.checkbox("Check possible model matches", key="learner_model_matches"):
        return

    words = [word.casefold() for word in unmatched[:20]]
    votes = [Counter() for word in words]
    available = 0
    with st.spinner("Checking possible lemmas…"):
        for label in MODEL_EXPORTS:
            path = locate_model_export(label)
            if path is None:
                continue
            try:
                predictions = predict_model(label, words, path)
            except (ImportError, OSError, ValueError, TypeError, EOFError, RuntimeError, KeyError, UnpicklingError):
                continue

            available += 1
            for counts, word, prediction in zip(votes, words, predictions, strict=True):
                lemma = prediction.strip().casefold()
                if lemma != word:
                    counts[lemma] += 1

    if available < 2:
        st.info("Possible matches need at least two working model exports.")
        return

    candidates = []
    for label, counts in zip(unmatched, votes):
        for lemma, agreeing in counts.items():
            if agreeing < 2:
                continue
            definition = glossary.get(lemma)
            if definition is None and lemma in entries:
                definition = (entries[lemma]["meaning"], entries[lemma].get("example", ""))
            if definition is not None:
                candidates.append({
                    "Input": label, "Possible lemma": lemma, "Meaning of possible lemma": definition[0],
                    "Models agreeing": f"{agreeing}/{available}",
                })

    if candidates:
        st.caption("Possible matches are model guesses backed by an existing definition. Check the sentence before using them.")
        st.dataframe(pd.DataFrame(candidates), hide_index=True, width="stretch")
    else:
        st.info("No supported match was suggested by at least two models.")
    if len(unmatched) > len(words):
        st.caption("Checked the first 20 unmatched words.")


def quiz_entries_by_standard(entries):
    """Keep one reviewed entry per distinct standard form, ignoring case."""
    by_standard = {}

    for entry in entries.values():
        word = str(entry.get("word", "")).strip()
        standard = str(entry.get("standard", "")).strip()

        if not word or not standard or word.casefold() == standard.casefold():
            continue

        by_standard.setdefault(
            standard.casefold(),
            {**entry, "word": word, "standard": standard},
        )

    return by_standard


def start_quiz(entries):
    by_standard = quiz_entries_by_standard(entries)
    standards = list(by_standard)

    if len(standards) < 2:
        st.session_state["rolingo_quiz"] = None
        return

    old_quiz = st.session_state.get("rolingo_quiz")
    previous_round = old_quiz.get("round", 0) if isinstance(old_quiz, dict) else 0

    questions = []
    for answer_key in random.sample(standards, min(QUIZ_QUESTIONS_PER_ROUND, len(standards))):
        entry = by_standard[answer_key]
        distractor_keys = [key for key in standards if key != answer_key]
        distractor_keys = random.sample(
            distractor_keys,
            min(3, len(distractor_keys)),
        )

        options = [by_standard[key]["standard"] for key in distractor_keys]
        options.append(entry["standard"])
        random.shuffle(options)

        questions.append((entry, options))

    st.session_state["rolingo_quiz"] = {
        "questions": questions,
        "index": 0,
        "score": 0,
        "answer": None,
        "round": previous_round + 1,
    }


def render_quiz(entries):
    st.subheader("Flashcard challenge")
    st.caption(
        f"Each round has up to {QUIZ_QUESTIONS_PER_ROUND} questions. "
        "New rounds draw from the reviewed vocabulary and shuffle the answer choices."
    )

    by_standard = quiz_entries_by_standard(entries)
    if len(by_standard) < 2:
        st.info("Add at least two reviewed vocabulary entries with different standard forms to start a quiz.")
        return

    st.button(
        "New quiz" if st.session_state.get("rolingo_quiz") else "Start quiz",
        key="start_quiz",
        icon=":material/quiz:",
        on_click=start_quiz,
        args=(entries,),
    )

    quiz = st.session_state.get("rolingo_quiz")
    if not quiz:
        return

    total = len(quiz["questions"])
    index = quiz["index"]
    answered = index + int(quiz["answer"] is not None)
    st.progress(answered / total, text=f"Card {min(index + 1, total)} of {total} · Score {quiz['score']}/{total}")

    if index == total:
        st.markdown(
            '<div class="rolingo-celebrate" aria-hidden="true">✦</div>',
            unsafe_allow_html=True,
        )
        st.success(f"Quiz complete! You got {quiz['score']} out of {total} correct.")
        return

    entry, options = quiz["questions"][index]
    st.markdown(
        f'<div class="rolingo-flashcard" aria-label="Flashcard question">'
        f'<div class="rolingo-flashcard-top"><span class="rolingo-flashcard-label">✦ Rojak word</span>'
        f'<span class="rolingo-flashcard-count">{index + 1:02d} / {total:02d}</span></div>'
        f'<div class="rolingo-flashcard-word">{escape(entry["word"])}</div>'
        f'<p class="rolingo-flashcard-hint">What is its standard form?</p></div>',
        unsafe_allow_html=True,
    )

    if quiz["answer"] is None:
        selected = st.radio(
            "Choose the matching standard form",
            options,
            index=None,
            key=f"quiz_answer_{quiz['round']}_{index}",
        )

        if st.button("Check answer", type="primary", icon=":material/check:"):
            if selected is None:
                st.warning("Choose an answer first.")
            else:
                quiz["answer"] = selected
                quiz["score"] += int(
                    selected.casefold() == entry["standard"].casefold()
                )
                st.rerun()
        return

    if quiz["answer"].casefold() == entry["standard"].casefold():
        st.success("Correct — nicely done!")
    else:
        st.info(f"Your answer: {quiz['answer']}")
    example = entry.get("example", "").strip()
    example_markup = f"<br><em>{escape(example)}</em>" if example else ""
    st.markdown(
        f'<div class="rolingo-flashcard-answer"><span class="rolingo-flashcard-label">Answer</span><br>'
        f'<strong>{escape(entry["standard"])}</strong><br>{escape(entry["meaning"])}{example_markup}</div>',
        unsafe_allow_html=True,
    )

    if st.button(
        "See score" if index + 1 == total else "Next question",
        key="next_question",
        type="primary",
        icon=":material/arrow_forward:",
    ):
        quiz["index"] += 1
        quiz["answer"] = None
        st.rerun()


def _read_score_export(filename, accuracy_column):
    path = locate_export(filename)
    if path is None:
        return None, f"Add `{filename}` beside the app to display these results."

    try:
        frame = pd.read_csv(path)
        required = ["Model", "Input Condition", "Correct", "Total", "Incorrect", accuracy_column]
        if frame.empty or not set(required).issubset(frame.columns):
            raise ValueError("Missing score columns")

        frame = frame[required].copy()
        frame["Model"] = frame["Model"].map(
            {colab_name: label for label, (_, colab_name) in MODEL_EXPORTS.items()}
        )
        frame["Input Condition"] = frame["Input Condition"].map(CONDITIONS)
        for column in ("Correct", "Total", "Incorrect", accuracy_column):
            frame[column] = pd.to_numeric(frame[column], errors="raise")

        if (
            frame[["Model", "Input Condition"]].isna().any().any()
            or frame.duplicated(["Model", "Input Condition"]).any()
            or not frame[accuracy_column].between(0, 100).all()
            or (frame["Total"] <= 0).any()
        ):
            raise ValueError("Unexpected score values")
        return frame, None
    except (OSError, ValueError, TypeError):
        return None, f"`{filename}` could not be read. Re-export it from the matching Colab evaluation cell."


def _render_accuracy_chart(scores, accuracy_column, title):
    chart = alt.Chart(scores).mark_bar(
        cornerRadiusTopLeft=4, cornerRadiusTopRight=4
    ).encode(
        x=alt.X(
            "Model:N", title=None, sort=list(MODEL_EXPORTS),
            axis=alt.Axis(labelAngle=0, labelLimit=190),
        ),
        xOffset=alt.XOffset("Input Condition:N", sort=list(CONDITIONS.values())),
        y=alt.Y(
            f"{accuracy_column}:Q", title="Exact-match accuracy (%)",
            scale=alt.Scale(domain=[0, 100]),
        ),
        color=alt.Color(
            "Input Condition:N", title=None,
            scale=alt.Scale(domain=list(CONDITIONS.values()), range=["#326c95", "#31826a"]),
        ),
        tooltip=[
            "Model:N", "Input Condition:N", f"{accuracy_column}:Q",
            "Correct:Q", "Incorrect:Q", "Total:Q",
        ],
    ).properties(title=title, height=270)
    st.altair_chart(chart, width="stretch")


def _render_model_score_section(title, filename, accuracy_column, note=None):
    st.markdown(f"### {title}")
    if note:
        st.caption(note)
    scores, error = _read_score_export(filename, accuracy_column)
    if error:
        st.info(error)
        return

    _render_accuracy_chart(scores, accuracy_column, title)
    summary = scores.pivot(
        index="Model", columns="Input Condition", values=accuracy_column
    ).reindex(columns=list(CONDITIONS.values()))
    if len(CONDITIONS) == 2:
        summary["Change (percentage points)"] = (
            summary[CONDITIONS["With Dictionary Preprocessing"]]
            - summary[CONDITIONS["Without Dictionary Preprocessing"]]
        ).round(2)
    summary.columns.name = None
    st.dataframe(summary.reset_index(), hide_index=True, width="stretch")
    with st.expander("Correct, incorrect and total predictions"):
        st.dataframe(scores, hide_index=True, width="stretch")


DEFAULT_UNSEEN_GROUP_RESULTS = pd.DataFrame([
    {"Model": "Model 1 — Character N-gram + Logistic Regression", "Test group": "Seen in training", "Correct": 179, "Total": 231, "Accuracy (%)": 77.49},
    {"Model": "Model 1 — Character N-gram + Logistic Regression", "Test group": "Unseen in training", "Correct": 10, "Total": 90, "Accuracy (%)": 11.11},
    {"Model": "Model 1 — Character N-gram + Logistic Regression", "Test group": "Unseen and needs a change", "Correct": 3, "Total": 33, "Accuracy (%)": 9.09},
    {"Model": "Model 2 — Character-Level LSTM Encoder-Decoder", "Test group": "Seen in training", "Correct": 140, "Total": 231, "Accuracy (%)": 60.61},
    {"Model": "Model 2 — Character-Level LSTM Encoder-Decoder", "Test group": "Unseen in training", "Correct": 44, "Total": 90, "Accuracy (%)": 48.89},
    {"Model": "Model 2 — Character-Level LSTM Encoder-Decoder", "Test group": "Unseen and needs a change", "Correct": 3, "Total": 33, "Accuracy (%)": 9.09},
    {"Model": "Model 3 — Character N-gram + Linear SVM", "Test group": "Seen in training", "Correct": 211, "Total": 231, "Accuracy (%)": 91.34},
    {"Model": "Model 3 — Character N-gram + Linear SVM", "Test group": "Unseen in training", "Correct": 13, "Total": 90, "Accuracy (%)": 14.44},
    {"Model": "Model 3 — Character N-gram + Linear SVM", "Test group": "Unseen and needs a change", "Correct": 5, "Total": 33, "Accuracy (%)": 15.15},
])


def _read_unseen_group_results():
    path = locate_export(UNSEEN_GROUP_FILE)
    if path is None:
        return DEFAULT_UNSEEN_GROUP_RESULTS.copy(), True
    try:
        frame = pd.read_csv(path)
        required = {"Model", "Test group", "Correct", "Total", "Accuracy (%)"}
        if not required.issubset(frame.columns):
            raise ValueError("Missing group metrics")
        frame = frame[list(required)].copy()
        for column in ("Correct", "Total", "Accuracy (%)"):
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        return frame, False
    except (OSError, ValueError, TypeError):
        return DEFAULT_UNSEEN_GROUP_RESULTS.copy(), True


def _render_unseen_group_results():
    st.markdown("### Results by training-word exposure")
    groups, using_saved_snapshot = _read_unseen_group_results()
    if using_saved_snapshot:
        st.caption("Showing the latest recorded Stage 7.3 results embedded in this app. Replace them with the CSV export after rerunning the analysis.")
    st.caption("Raw-input test results. ‘Unseen and needs a change’ is a subset of ‘Unseen in training’.")

    chart = alt.Chart(groups).mark_bar(
        cornerRadiusTopLeft=3, cornerRadiusTopRight=3
    ).encode(
        x=alt.X("Test group:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=220)),
        xOffset=alt.XOffset(
            "Model:N", sort=[colab_name for _, colab_name in MODEL_EXPORTS.values()]
        ),
        y=alt.Y("Accuracy (%):Q", title="Exact-match accuracy (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Model:N", title="Model"),
        tooltip=["Model:N", "Test group:N", "Accuracy (%):Q", "Correct:Q", "Total:Q"],
    ).properties(height=300)
    st.altair_chart(chart, width="stretch")
    st.dataframe(groups, hide_index=True, width="stretch")


def _render_recommender_results():
    st.markdown("### Next-word recommender")
    path = locate_export(RECOMMENDER_METRICS_FILE)
    if path is None:
        st.info(f"Add `{RECOMMENDER_METRICS_FILE}` beside the app to display the Streamlit recommender results.")
        return

    try:
        metrics = pd.read_csv(path)
        required = {"Evaluated positions", "Top-1 accuracy (%)", "Top-3 accuracy (%)"}
        if metrics.empty or not required.issubset(metrics.columns):
            raise ValueError("Missing recommender metrics")
        row = metrics.iloc[0]
        positions = int(row["Evaluated positions"])
        top1 = float(row["Top-1 accuracy (%)"])
        top3 = float(row["Top-3 accuracy (%)"])
        if positions <= 0 or not (0 <= top1 <= 100 and 0 <= top3 <= 100):
            raise ValueError("Invalid recommender metrics")
    except (OSError, ValueError, TypeError):
        st.error(f"`{RECOMMENDER_METRICS_FILE}` could not be read. Re-export it from Colab Stage 8.2.")
        return

    left, right = st.columns(2)
    left.metric("Top-1 accuracy", f"{top1:.2f}%")
    right.metric("Top-3 accuracy", f"{top3:.2f}%")
    st.caption(f"Evaluated at {positions:,} next-word positions. Top-3 is correct when the actual next word appears among the three suggestions.")
    chart_data = pd.DataFrame({"Metric": ["Top-1", "Top-3"], "Accuracy (%)": [top1, top3]})
    chart = alt.Chart(chart_data).mark_bar(cornerRadiusTopRight=4).encode(
        x=alt.X("Metric:N", title=None),
        y=alt.Y("Accuracy (%):Q", title="Accuracy (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Metric:N", legend=None, scale=alt.Scale(domain=["Top-1", "Top-3"], range=["#326c95", "#31826a"])),
        tooltip=["Metric:N", "Accuracy (%):Q"],
    ).properties(height=230)
    st.altair_chart(chart, width="stretch")


def _render_extended_metrics():
    st.markdown("### Precision, recall and F1")
    path = locate_export(EXTENDED_METRICS_FILE)
    try:
        if path is not None:
            metrics = pd.read_csv(path)
        else:
            predictions_path = locate_export(TEST_PREDICTIONS_FILE)
            if predictions_path is None:
                st.info(
                    f"Add `{TEST_PREDICTIONS_FILE}` beside the app. Stage 7.2 exports it; "
                    f"the app will calculate Precision, Recall and F1 from its predictions."
                )
                return

            from sklearn.metrics import accuracy_score, precision_recall_fscore_support

            predictions = pd.read_csv(predictions_path, dtype=str, keep_default_na=False)
            prediction_columns = {
                "model", "input_condition", "expected_lemma", "predicted_lemma"
            }
            if not prediction_columns.issubset(predictions.columns):
                raise ValueError("Stage 7.2 prediction file is missing required columns")

            rows = []
            for (model_name, condition), group in predictions.groupby(
                ["model", "input_condition"], sort=False
            ):
                actual = group["expected_lemma"].astype(str).str.strip().str.casefold()
                predicted = group["predicted_lemma"].astype(str).str.strip().str.casefold()
                macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
                    actual, predicted, average="macro", zero_division=0
                )
                weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
                    actual, predicted, average="weighted", zero_division=0
                )
                rows.append({
                    "Model": model_name,
                    "Input Condition": condition,
                    "Total": len(group),
                    "Accuracy (%)": 100 * accuracy_score(actual, predicted),
                    "Macro Precision (%)": 100 * macro_p,
                    "Macro Recall (%)": 100 * macro_r,
                    "Macro F1 (%)": 100 * macro_f1,
                    "Weighted Precision (%)": 100 * weighted_p,
                    "Weighted Recall (%)": 100 * weighted_r,
                    "Weighted F1 (%)": 100 * weighted_f1,
                })
            metrics = pd.DataFrame(rows)

        score_columns = [
            "Accuracy (%)",
            "Macro Precision (%)", "Macro Recall (%)", "Macro F1 (%)",
            "Weighted Precision (%)", "Weighted Recall (%)", "Weighted F1 (%)",
        ]
        required = {"Model", "Input Condition", "Total", *score_columns}
        if metrics.empty or not required.issubset(metrics.columns):
            raise ValueError("Missing extended metric columns")

        metrics = metrics[["Model", "Input Condition", "Total", *score_columns]].copy()
        metrics["Model"] = metrics["Model"].map(
            {colab_name: label for label, (_, colab_name) in MODEL_EXPORTS.items()}
        )
        metrics["Input Condition"] = metrics["Input Condition"].map(CONDITIONS)
        for column in ["Total", *score_columns]:
            metrics[column] = pd.to_numeric(metrics[column], errors="raise")
        if (
            metrics[["Model", "Input Condition"]].isna().any().any()
            or metrics.duplicated(["Model", "Input Condition"]).any()
            or (metrics["Total"] <= 0).any()
            or not metrics[score_columns].apply(lambda col: col.between(0, 100)).all().all()
        ):
            raise ValueError("Unexpected extended metric values")
    except (OSError, ValueError, TypeError):
        st.error(
            f"Could not read `{EXTENDED_METRICS_FILE}` or calculate metrics from "
            f"`{TEST_PREDICTIONS_FILE}`. Re-export the Stage 7.2 predictions."
        )
        return

    st.caption(
        "Macro scores give each lemma equal weight. Weighted scores account for how often each lemma occurs."
    )
    average_tabs = st.tabs(["Macro average", "Weighted average"])
    for average, tab in zip(("Macro", "Weighted"), average_tabs, strict=True):
        with tab:
            value_columns = [f"{average} {measure} (%)" for measure in ("Precision", "Recall", "F1")]
            long_scores = metrics.melt(
                id_vars=["Model", "Input Condition"],
                value_vars=value_columns,
                var_name="Metric",
                value_name="Score (%)",
            )
            long_scores["Metric"] = long_scores["Metric"].str.replace(
                f"{average} ", "", regex=False
            ).str.replace(" (%)", "", regex=False)
            chart = alt.Chart(long_scores).mark_bar(
                cornerRadiusTopLeft=3, cornerRadiusTopRight=3
            ).encode(
                x=alt.X("Metric:N", title=None, sort=["Precision", "Recall", "F1"]),
                xOffset=alt.XOffset("Model:N", sort=list(MODEL_EXPORTS)),
                y=alt.Y("Score (%):Q", title=f"{average} score (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "Input Condition:N", title=None,
                    scale=alt.Scale(domain=list(CONDITIONS.values()), range=["#326c95", "#31826a"]),
                ),
                tooltip=["Model:N", "Input Condition:N", "Metric:N", "Score (%):Q"],
            ).properties(height=280)
            st.altair_chart(chart, width="stretch")

    with st.expander("View all extended metrics"):
        st.dataframe(metrics, hide_index=True, width="stretch")


def _render_learner_coverage(assets):
    st.markdown("### Learner vocabulary and quiz coverage")
    entries = learner_entries(assets)
    quiz_count = len(quiz_entries_by_standard(entries))
    left, right = st.columns(2)
    left.metric("Reviewed learner entries", f"{len(entries):,}")
    right.metric("Distinct quiz answer forms", f"{quiz_count:,}")
    st.caption(
        "The learner uses reviewed entries with meanings and example sentences. "
        "Quiz answers use distinct standard forms from those entries."
    )
    if entries:
        sample = pd.DataFrame([
            {
                "Rojak word": row["word"],
                "Standard form": row["standard"],
                "Lemma": row["lemma"],
                "Meaning": row["meaning"],
            }
            for row in list(entries.values())[:10]
        ])
        with st.expander("Preview reviewed vocabulary"):
            st.dataframe(sample, hide_index=True, width="stretch")
    else:
        st.info(f"Add the reviewed learner vocabulary in `{ASSET_FILE}` to display its coverage.")


def render_results(assets):
    st.markdown(
        """
        <div class="rolingo-hero results">
            <h1>Results dashboard</h1>
            <p>Review model scores, generalisation, recommender performance and learner coverage.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    panels = (
        "Model accuracy",
        "Precision, recall & F1",
        "Unseen words",
        "Next-word recommender",
        "Learner & quiz coverage",
    )
    if "rolingo_active_results_panel" not in st.session_state:
        st.session_state["rolingo_active_results_panel"] = panels[0]

    menu, content = st.columns([1, 3], gap="large")
    with menu:
        with st.container(key="results_navigation"):
            st.markdown("**Evaluation sections**")
            for index, panel in enumerate(panels):
                st.button(
                    panel,
                    key=f"results_navigation_{index}",
                    width="stretch",
                    type="primary" if st.session_state["rolingo_active_results_panel"] == panel else "secondary",
                    on_click=select_navigation,
                    args=("rolingo_active_results_panel", panel),
                )

    with content:
        panel = st.session_state["rolingo_active_results_panel"]
        if panel == "Model accuracy":
            with st.container(border=True):
                _render_model_score_section(
                    "Development validation comparison",
                    COMPARISON_FILE,
                    "Lemmatisation Accuracy (%)",
                    "321 manually labelled validation examples; compares original and dictionary-normalised inputs.",
                )
            with st.container(border=True):
                _render_model_score_section(
                    "Held-out test comparison",
                    TEST_COMPARISON_FILE,
                    "Accuracy (%)",
                    "321 manually labelled examples. Predictions and errors were reviewed during development.",
                )
        elif panel == "Precision, recall & F1":
            with st.container(border=True):
                _render_extended_metrics()
        elif panel == "Unseen words":
            with st.container(border=True):
                _render_unseen_group_results()
        elif panel == "Next-word recommender":
            with st.container(border=True):
                _render_recommender_results()
        else:
            with st.container(border=True):
                _render_learner_coverage(assets)


def retain_case(source: str, replacement: str) -> str:
    if source.isupper() and len(source) > 1:
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def reviewed_tokens(matches, assets):
    entries = learner_entries(assets)
    dictionary = reviewed_spellings(assets)
    forms = []
    lemmas = []
    for match in matches:
        token = match.group()
        word = token.casefold()
        entry = entries.get(word, {})
        form = dictionary.get(word) or entry.get("standard") or token
        forms.append(form)
        lemmas.append(entry.get("lemma"))
    return forms, lemmas


def highlight_prediction(token, prediction, reviewed, lemma):
    prediction_key = prediction.casefold()
    if prediction_key == token.casefold():
        return "unchanged"
    if prediction_key == reviewed.casefold() or (lemma and prediction_key == lemma.casefold()):
        return "reviewed"
    return "unverified"


def sentence_markup(text, matches, words, statuses=None):
    chunks = []
    offset = 0
    for index, (match, word) in enumerate(zip(matches, words, strict=True)):
        chunks.append(escape(text[offset:match.start()]))
        rendered = escape(retain_case(match.group(), word))
        status = statuses[index] if statuses is not None else (
            "reviewed" if word.casefold() != match.group().casefold() else "unchanged"
        )
        if status != "unchanged":
            title = "Unverified model change" if status == "unverified" else "Matches preprocessing or a reviewed form"
            rendered = f'<mark class="rolingo-{status}" title="{title}">{rendered}</mark>'
        chunks.append(rendered)
        offset = match.end()
    chunks.append(escape(text[offset:]))
    return "".join(chunks)


@st.cache_resource(show_spinner=False)
def get_full_normaliser(path: str, modified_at: int):
    from rolingo_preprocessing import load_colab_normaliser

    return load_colab_normaliser(path)


def render_predictions(text, results, assets, normalisation=None):
    matches = list(TOKEN_PATTERN.finditer(text))
    tokens = results["Original word"]
    forms, lemmas = reviewed_tokens(matches, assets)
    if normalisation is not None:
        forms = [row["normalised_word"] or token for token, row in zip(tokens, normalisation, strict=True)]
        wording_label = "After Colab full preprocessing"
    else:
        wording_label = "Reviewed wording"

    model_labels = [label for label in MODEL_EXPORTS if label in results]
    model_statuses = {
        label: [
            highlight_prediction(token, prediction, form, lemma)
            for token, prediction, form, lemma in zip(tokens, results[label], forms, lemmas, strict=True)
        ]
        for label in model_labels
    }

    st.subheader("Full sentence")
    st.markdown(
        f'<div class="rolingo-sentence-grid">'
        f'<section class="rolingo-sentence"><div class="rolingo-kicker">Original text</div>'
        f'<p dir="auto">{escape(text)}</p></section>'
        f'<section class="rolingo-sentence safe"><div class="rolingo-kicker">{wording_label}</div>'
        f'<p dir="auto">{sentence_markup(text, matches, forms)}</p></section></div>',
        unsafe_allow_html=True,
    )
    st.caption("This display preserves the original punctuation. The model output below shows predicted lemmas.")
    st.markdown(
        '<div class="rolingo-highlight-key">'
        '<span><mark class="rolingo-reviewed">Green</mark> Matches the normalisation output or a reviewed lemma.</span>'
        '<span><mark class="rolingo-unverified">Yellow</mark> Model changed the word without a matching reference; check it.</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Prediction results")
    st.markdown('<p class="rolingo-nav-caption">Open a model tab to view its output, or use Comparison to review all models together.</p>', unsafe_allow_html=True)
    result_tabs = st.tabs(["Comparison", *model_labels])
    with result_tabs[0]:
        st.markdown("### Word-by-word comparison")
        columns = {"Original word": tokens}
        if "Normalised input" in results:
            columns["Normalised input"] = results["Normalised input"]
        columns.update({label: results[label] for label in model_labels})
        header = "".join(f'<th scope="col">{escape(label)}</th>' for label in columns)
        rows = []
        for index, row in enumerate(zip(*columns.values(), strict=True)):
            cells = [f'<th scope="row">{escape(row[0])}</th>']
            for label, value in zip(list(columns)[1:], row[1:], strict=True):
                status = model_statuses[label][index] if label in model_statuses else "unchanged"
                title = ' title="Unverified model change"' if status == "unverified" else ""
                cells.append(f'<td><span class="rolingo-{status}"{title}>{escape(value) if value else "—"}</span></td>')
            rows.append("<tr>" + "".join(cells) + "</tr>")
        st.markdown(
            '<div class="rolingo-table" tabindex="0" role="region" aria-label="Word-by-word comparison">'
            f'<table><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download comparison", pd.DataFrame(columns).to_csv(index=False), "rolingo_predictions.csv",
            "text/csv", icon=":material/download:",
        )
    for tab, model in zip(result_tabs[1:], model_labels, strict=True):
        with tab:
            st.markdown(f"### {escape(model)}")
            st.markdown(
                f'<section class="rolingo-sentence model"><div class="rolingo-kicker">Predicted sentence</div>'
                f'<p dir="auto">{sentence_markup(text, matches, results[model], model_statuses[model])}</p></section>',
                unsafe_allow_html=True,
            )
            if "unverified" in model_statuses[model]:
                st.caption("Amber marks a model change without a matching reviewed entry.")
            st.dataframe(
                pd.DataFrame({"Original word": tokens, "Predicted lemma": results[model]}),
                hide_index=True, width="stretch",
            )


def render_lemmatize(assets):
    st.markdown(
        """
        <div class="rolingo-hero">
            <h1>Lemmatize</h1>
            <p>Enter a Rojak word or sentence and compare the predicted base forms.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    entered = text_input("lemma", "Rojak text", "Type or paste a word, phrase or sentence…")
    render_recommendations(entered, assets)
    selected = st.multiselect("Models", list(MODEL_EXPORTS), default=list(MODEL_EXPORTS))
    resource = locate_export(PREPROCESSING_FILE)
    if resource is None:
        st.caption("Using the reviewed dictionary. Add the Colab export to enable full preprocessing.")
    else:
        st.caption("Colab full preprocessing runs automatically for every selected model.")

    if st.button("Lemmatize text", type="primary", icon=":material/auto_fix_high:"):
        st.session_state.pop("lemma_results", None)
        matches = list(TOKEN_PATTERN.finditer(entered))
        tokens = [match.group() for match in matches]
        if not tokens:
            st.warning("Enter at least one word to lemmatize.")
        elif not selected:
            st.warning("Choose at least one model.")
        else:
            normalisation = None
            with st.spinner("Finding base forms…"):
                if resource is not None:
                    try:
                        normalise = get_full_normaliser(str(resource), resource.stat().st_mtime_ns)
                        normalisation = [normalise(token) for token in tokens]
                    except (ImportError, OSError, ValueError, TypeError, KeyError):
                        st.error("Full preprocessing could not run. Check that the preprocessing module, Colab export and RapidFuzz are installed.")
                if resource is None or normalisation is not None:
                    if normalisation is not None:
                        forms = [row["normalised_word"] or token for token, row in zip(tokens, normalisation, strict=True)]
                    else:
                        forms = reviewed_tokens(matches, assets)[0]
                    words = [form.casefold() for form in forms]
                    results = {"Original word": tokens, "Normalised input": words}

                    for label in selected:
                        path = locate_model_export(label)
                        if path is None:
                            st.info(f"{label} model file was not found in the app folder.")
                            continue
                        try:
                            results[label] = predict_model(label, words, path)
                        except ImportError:
                            st.error(f"{label} needs its Python dependencies. Check the project's requirements.txt.")
                        except (OSError, ValueError, TypeError, EOFError, RuntimeError, KeyError, UnpicklingError):
                            st.error(f"{label} could not run. Check that its Colab export and package versions match.")

                    st.session_state["lemma_results"] = results
                    st.session_state["lemma_normalisation"] = normalisation
                    st.session_state["lemma_result_input"] = entered, selected, resource

    if st.session_state.get("lemma_result_input") == (entered, selected, resource) and "lemma_results" in st.session_state:
        render_predictions(entered, st.session_state["lemma_results"], assets, st.session_state["lemma_normalisation"])

def render_learner(assets):
    st.markdown(
        """
        <div class="rolingo-hero learner">
            <h1>Learner</h1>
            <p>Start with an unfamiliar word, a phrase or a whole Rojak message.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    entries = learner_entries(assets)
    mode = st.radio(
        "Learning activity", ("Word lookup", "Quiz"), horizontal=True, key="learning_mode",
        format_func=lambda value: {"Word lookup": "📖  Word lookup", "Quiz": "🧩  Quiz"}[value],
    )
    st.caption(
        f"{len(entries)} reviewed learner entries are loaded. Lookup can also use "
        "meaning entries in the optional glossary. The quiz uses reviewed learner "
        "entries with a different standard form; it does not use every dictionary-only spelling."
    )
    if mode == "Word lookup":
        show_vocabulary(entries, assets)
    else:
        render_quiz(entries)


def select_navigation(state_key, selection):
    st.session_state[state_key] = selection


def open_home_tool(page, learning_mode=None):
    select_navigation("rolingo_active_page", page)
    if learning_mode is not None:
        st.session_state["learning_mode"] = learning_mode


def render_home():
    st.markdown(
        """
        <section class="rolingo-tool-intro">
            <h1>Understand and practise Malaysian Rojak</h1>
            <p>Explore everyday words, see how they change, and practise what you learn.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    cards = (
        ("Lemmatize", None, "home_card_lemma", ":material/text_fields:", "Lemmatize Text",
         "Find base forms and get next-word suggestions."),
        ("Learner", "Word lookup", "home_card_vocabulary", ":material/menu_book:", "Look Up Words",
         "Explore meanings, standard forms, and examples."),
        ("Learner", "Quiz", "home_card_quiz", ":material/quiz:", "Take a Quiz",
         "Practise five words in a quick flashcard round."),
        ("Results", None, "home_card_results", ":material/bar_chart:", "Model Results",
         "Compare accuracy, precision, recall, and F1."),
    )
    with st.container(key="home_cards"):
        columns = st.columns(len(cards))
        for column, card in zip(columns, cards, strict=True):
            page, learning_mode, key, icon, title, description = card
            column.button(
                f"**{title}**  \n{description}",
                icon=icon,
                key=key,
                width="stretch",
                on_click=open_home_tool,
                args=(page, learning_mode),
            )


st.set_page_config(page_title="Rolingo", page_icon="🌱", layout="wide")
st.markdown(PAGE_STYLE, unsafe_allow_html=True)

if "rolingo_active_page" not in st.session_state:
    st.session_state["rolingo_active_page"] = "Home"

navigation = (
    ("Home", "Home"),
    ("Lemmatize", "Lemmatize"),
    ("Learner", "Learn"),
    ("Results", "Model Results"),
)
with st.container(key="main_navigation"):
    brand, *columns = st.columns([1.55, 1, 1, 1, 1.25], gap="small")
    brand.markdown(
        '<div class="rolingo-brand"><span class="rolingo-mark" aria-hidden="true">R</span> Rolingo</div>',
        unsafe_allow_html=True,
    )
    for column, (page_name, label) in zip(columns, navigation, strict=True):
        column.button(
            label,
            key=f"nav_{page_name.lower()}",
            type="primary" if st.session_state["rolingo_active_page"] == page_name else "secondary",
            width="stretch",
            on_click=select_navigation,
            args=("rolingo_active_page", page_name),
        )

page = st.session_state["rolingo_active_page"]
if page == "Home":
    render_home()
elif page == "Lemmatize":
    render_lemmatize(project_assets())
elif page == "Learner":
    render_learner(project_assets())
else:
    render_results(project_assets())
