import io
import json
import logging
import random
import re
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import utils
from models import image_caption, image_caption_utils

# Suppress warnings
utils.setup_logging()
logging.getLogger("transformers").setLevel(logging.ERROR)

# Configuration - update these paths as needed
DEVICE = utils.get_device()
# Manifest-first: either ship a small JSON (see load_coco_index) or fall back to annotations
COCO_URL_MANIFEST = Path("data/coco_urls.json")
COCO_ANNOTATION_FILES = [
    Path("data/annotations/captions_val2017.json"),
    Path("data/annotations/captions_train2017.json"),
]


def load_model(model_type="base"):

    checkpoint = torch.load(
        image_caption_utils.BASE_COCO_MODEL_FILE, map_location=DEVICE
    )
    model = image_caption.CombinedTransformer(
        model_dim=checkpoint["model_dim"],
        ffn_dim=checkpoint["ffn_dim"],
        num_heads=checkpoint["num_heads"],
        num_decoders=checkpoint["num_decoders"],
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE)
    model.eval()
    return model


@st.cache_resource
def load_grammar_model():
    """Load the grammar refinement model (Qwen2.5-0.5B-Instruct)"""
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    # Load in bfloat16 for efficiency
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    return tokenizer, model


def refine_caption_grammar(tokenizer, model, draft_caption):
    """Use the instruct model to fix grammar"""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that fixes grammar. "
                "Rewrite the user's text as a single, natural English sentence "
                "describing an image. Do not add new information."
            ),
        },
        {"role": "user", "content": draft_caption},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, max_new_tokens=64, temperature=0.3, top_p=0.9
        )

    # Decode only the new tokens
    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids, strict=False)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.strip()


@st.cache_resource
def load_models():
    """Load the trained model"""
    encoder = image_caption.ImageEncoder(max_vision_tokens=257)
    coco_model = load_model()
    st.success("Loaded model successfully!")
    return encoder, coco_model


@st.cache_resource
def load_clip_scorer():
    return image_caption_utils.CLIPScorer()


@st.cache_data(show_spinner=False)
def load_coco_index():
    """
    Load a list of COCO images and (optionally) their captions.
    Prefers a shipped manifest (data/coco_urls.json) with entries like:
    [{"file_name": "...jpg", "url": "https://...", "id": 123, "captions": [...]}]
    Falls back to COCO annotations files that include coco_url fields.
    """
    if COCO_URL_MANIFEST.exists():
        data = json.load(open(COCO_URL_MANIFEST))
        captions = {
            int(item["id"]): item.get("captions", []) for item in data if "id" in item
        }
        return data, captions

    for ann_path in COCO_ANNOTATION_FILES:
        if not ann_path.exists():
            continue
        data = json.load(open(ann_path))
        entries = []
        for img in data.get("images", []):
            url = img.get("coco_url")
            if not url:
                continue
            entries.append(
                {"file_name": img["file_name"], "url": url, "id": img.get("id")}
            )
        captions = {}
        for ann in data.get("annotations", []):
            captions.setdefault(ann["image_id"], []).append(ann["caption"])
        return entries, captions

    return [], {}


@st.cache_data(show_spinner=False)
def fetch_image_bytes(url: str) -> bytes:
    """Fetch image bytes from a remote URL (cached by Streamlit)."""
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.content


def _top_k_top_p_filtering(logits, top_k, top_p, min_tokens_to_keep=1):
    logits = logits.clone()
    vocab = logits.size(-1)
    if top_k and top_k > 0:
        k = min(max(top_k, min_tokens_to_keep), vocab)
        thresh = torch.topk(logits, k)[0][..., -1, None]
        remove = logits < thresh
        logits[remove] = -float("inf")
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove = cumulative_probs > top_p
        if min_tokens_to_keep > 0:
            sorted_remove[..., :min_tokens_to_keep] = False
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove = torch.zeros_like(logits, dtype=torch.bool)
        remove.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
        logits[remove] = -float("inf")
    return logits


def _get_banned_next_tokens(generated, no_repeat_ngram_size):
    if no_repeat_ngram_size is None or no_repeat_ngram_size <= 0:
        return []
    n = no_repeat_ngram_size
    if len(generated) + 1 < n:
        return []
    ngrams = {}
    for i in range(len(generated) - n + 1):
        prefix = tuple(generated[i : i + n - 1])
        nxt = generated[i + n - 1]
        if prefix not in ngrams:
            ngrams[prefix] = set()
        ngrams[prefix].add(nxt)
    current_prefix = tuple(generated[-(n - 1) :])
    return list(ngrams.get(current_prefix, []))


def _apply_decoding_constraints(
    logits, generated, repetition_penalty, no_repeat_ngram_size
):
    if repetition_penalty is not None and repetition_penalty != 1.0:
        logits = logits.clone()
        ids = torch.tensor(generated, device=logits.device)
        unique_ids = torch.unique(ids)
        selected = logits[0, unique_ids]
        adjusted = torch.where(
            selected < 0,
            selected * repetition_penalty,
            selected / repetition_penalty,
        )
        logits[0, unique_ids] = adjusted

    banned = _get_banned_next_tokens(generated, no_repeat_ngram_size)
    if banned:
        logits[0, torch.tensor(banned, device=logits.device)] = -float("inf")
    return logits


def _normalized_beam_score(score, length, length_penalty):
    if length_penalty is None or length_penalty <= 0:
        return score
    length = max(1, length)
    return score / (length**length_penalty)


def _beam_search_decode(
    image_features,
    model,
    max_length,
    repetition_penalty,
    no_repeat_ngram_size,
    beam_width,
    length_penalty,
    return_all=False,
):
    eos = model.tokenizer.eos_token_id
    start_seq = [model.tokenizer.bos_token_id]
    beams = [(start_seq, 0.0, False)]
    completed = []

    for _ in range(max_length):
        all_candidates = []
        for tokens, score, finished in beams:
            if finished:
                all_candidates.append((tokens, score, True))
                continue

            input_ids = torch.tensor([tokens], device=DEVICE)
            logits = model.decode_step(image_features, input_ids)
            logits = _apply_decoding_constraints(
                logits, tokens, repetition_penalty, no_repeat_ngram_size
            )

            log_probs = torch.log_softmax(logits[0], dim=-1)
            topk_log_probs, topk_indices = torch.topk(log_probs, k=beam_width, dim=-1)
            for log_prob, idx in zip(topk_log_probs.tolist(), topk_indices.tolist(), strict=False):
                new_tokens = tokens + [idx]
                new_score = score + float(log_prob)
                all_candidates.append((new_tokens, new_score, idx == eos))

        if not all_candidates:
            break

        all_candidates.sort(
            key=lambda item: _normalized_beam_score(
                item[1], len(item[0]) - 1, length_penalty
            ),
            reverse=True,
        )
        beams = all_candidates[:beam_width]

        next_beams = []
        for tokens, score, finished in beams:
            if finished:
                completed.append((tokens, score))
            else:
                next_beams.append((tokens, score, False))

        beams = next_beams

        if not beams and completed:
            break

    if completed:
        completed.sort(
            key=lambda item: _normalized_beam_score(
                item[1], len(item[0]) - 1, length_penalty
            ),
            reverse=True,
        )
        return completed if return_all else completed[0][0]
    if beams:
        if return_all:
            return [(tokens, score) for tokens, score, _ in beams]
        return beams[0][0]
    return [] if return_all else [model.tokenizer.bos_token_id]


def _capitalize_sentences(text):
    text = text.strip()
    if not text:
        return text
    parts = re.split(r"([.!?]+)", text)
    sentences = []
    for i in range(0, len(parts), 2):
        sentence = parts[i].strip()
        if not sentence:
            continue
        punct = parts[i + 1] if i + 1 < len(parts) else ""
        sentence = sentence[0].upper() + sentence[1:]
        sentences.append((sentence, punct.strip()))
    result = []
    for sentence, punct in sentences:
        if punct:
            result.append(f"{sentence}{punct}")
        else:
            result.append(sentence)
    return " ".join(result).strip()


def generate_caption(
    image_features,
    model,
    max_length,
    temperature,
    top_p,
    top_k,
    repetition_penalty,
    no_repeat_ngram_size,
    beam_width,
    length_penalty,
    clip_rerank=False,
    clip_scorer=None,
    clip_top_k=3,
    pixel_values=None,
):
    """Generate caption for the image"""
    try:
        # Encode image
        image_features = model.image_projection(image_features)  # [1, model_dim]

        if beam_width and beam_width > 1:
            if clip_rerank and clip_scorer and pixel_values is not None:
                candidates = _beam_search_decode(
                    image_features,
                    model,
                    max_length,
                    repetition_penalty,
                    no_repeat_ngram_size,
                    beam_width,
                    length_penalty,
                    return_all=True,
                )
                if candidates:
                    top_candidates = candidates[: max(1, clip_top_k)]
                    captions = [
                        model.tokenizer.decode(toks[1:], skip_special_tokens=True)
                        for toks, _ in top_candidates
                    ]
                    scores = clip_scorer.score(pixel_values, captions)
                    best_idx = max(range(len(scores)), key=lambda j: scores[j])
                    caption = captions[best_idx]
                    return _capitalize_sentences(caption)

            token_ids = _beam_search_decode(
                image_features,
                model,
                max_length,
                repetition_penalty,
                no_repeat_ngram_size,
                beam_width,
                length_penalty,
            )
            caption = model.tokenizer.decode(token_ids[1:], skip_special_tokens=True)
            caption = _capitalize_sentences(caption)
            return caption

        # Initialize with BOS token + prompt to guide grammar
        # "A photo of" helps ground the decoder into descriptive English mode
        prompt_tokens = model.tokenizer.encode("A photo of", add_special_tokens=False)
        generated = [model.tokenizer.bos_token_id] + prompt_tokens

        # Generate tokens one by one
        for _ in range(max_length):
            # Convert to tensor
            input_ids = torch.tensor([generated], device=DEVICE)

            # Use the new decode_step method to get the next token's logits
            logits = model.decode_step(image_features, input_ids)

            logits = _apply_decoding_constraints(
                logits, generated, repetition_penalty, no_repeat_ngram_size
            )

            # Temperature and sampling
            if temperature is not None and temperature > 0:
                logits = logits / temperature
                filt = _top_k_top_p_filtering(
                    logits[0],
                    top_k=(top_k or 0),
                    top_p=(top_p if top_p is not None else 1.0),
                ).unsqueeze(0)
                probs = torch.softmax(filt, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()
            else:
                # Greedy
                next_token = torch.argmax(logits, dim=-1).item()

            # Stop if EOS token
            if next_token == model.tokenizer.eos_token_id:
                break

            generated.append(next_token)

        # Decode the generated tokens
        caption = model.tokenizer.decode(generated[1:], skip_special_tokens=True)
        caption = _capitalize_sentences(caption)
        return caption
    except Exception as e:
        st.error(f"Error generating caption: {str(e)}")
        return "Error generating caption"


def lookup_captions(image_id, captions_by_id):
    if image_id is None:
        return []
    return captions_by_id.get(int(image_id), [])


def main():
    st.title("🖼️ Image Captioning Server")

    # Load COCO index (URLs + optional captions) instead of downloading images
    try:
        coco_entries, captions_by_id = load_coco_index()
    except Exception as exc:
        st.error(f"Unable to prepare COCO index: {exc}")
        return

    if not coco_entries:
        st.error(
            "No COCO URLs found. Provide data/coco_urls.json or a COCO annotations file "
            "with coco_url fields (e.g., captions_val2017.json)."
        )
        return

    encoder, coco_model = load_models()

    # Initialize session state variables if they don't exist
    if "coco_entry" not in st.session_state:
        st.session_state.coco_entry = None
    if "coco_caption" not in st.session_state:
        st.session_state.coco_caption = ""
    if "ref_caption" not in st.session_state:
        st.session_state.ref_caption = []
    if "ref_captions" not in st.session_state:
        st.session_state.ref_captions = []
    if st.session_state.coco_entry is None and coco_entries:
        # Seed with a deterministic first image so the page is immediately usable
        st.session_state.coco_entry = coco_entries[0]

    # Settings form
    with st.sidebar.form("generation_settings"):
        st.subheader("Decoding Settings")
        c1, c2 = st.columns(2)
        temperature = c1.slider("Temperature", 0.0, 2.0, 0.0, 0.05)
        top_p = c2.slider("Top-p (nucleus)", 0.0, 1.0, 1.0, 0.01)

        c3, c4 = st.columns(2)
        top_k = c3.slider("Top-k (0 = off)", 0, 200, 0, 1)
        repetition_penalty = c4.slider("Repetition penalty", 1.0, 2.0, 1.0, 0.05)

        c5, c6 = st.columns(2)
        no_repeat_ngram_size = c5.slider("No-repeat n-gram", 0, 5, 2, 1)
        max_length = c6.slider("Max length", 8, 64, 12, 1)

        c7, c8 = st.columns(2)
        beam_width = c7.slider("Beam width", 1, 8, 3, 1)
        length_penalty = c8.slider("Length penalty", 0.0, 1.5, 1.0, 0.05)

        if beam_width > 1:
            st.caption("Beam search active (overrides temp/top-k).")
        else:
            st.caption("Sampling mode active.")

        clip_rerank = False
        clip_top_k = 3
        if beam_width > 1:
            clip_rerank = st.checkbox(
                "CLIP rerank beams (L/14)",
                value=True,
                help="Scores top beams with CLIP and keeps the most image-aligned caption.",
            )
            clip_top_k = st.slider("Beams to score", 1, min(beam_width, 5), 3, 1)

        st.divider()
        enable_grammar_refinement = st.checkbox(
            "✨ Refine Grammar (Beta)",
            value=True,
            help="Uses a tiny LLM to rewrite the output into natural English.",
        )

        submitted = st.form_submit_button("Apply Settings & Generate")

    # Image selection (outside form so it updates immediately)
    if st.button("Random test image 🚀"):
        st.session_state.coco_entry = random.choice(coco_entries)
        # Clear previous captions when image changes
        st.session_state.coco_caption = ""
        st.session_state.ref_captions = []
        # We want to trigger generation immediately for a new image
        submitted = True

    entry = st.session_state.coco_entry
    if entry:
        try:
            image_bytes = fetch_image_bytes(entry["url"])
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as exc:
            st.error(f"Failed to load image: {exc}")
            return

        image_id = str(entry.get("id") or Path(entry["file_name"]).stem).lstrip("0")
        image_link = (
            entry.get("url") or f"https://cocodataset.org/#explore?id={image_id}"
        )
        st.html(f"Image: <a href='{image_link}' target='_blank'>{image_id}</a>")
        st.image(image)

        # Only generate if button pressed or new image selected
        if submitted or (st.session_state.coco_caption == "" and entry):
            with st.spinner("Generating caption..."), torch.no_grad():
                # Preprocess image
                inputs = encoder.processor(images=image, return_tensors="pt")
                pixel_values = inputs.pixel_values
                clip_scorer = None
                if beam_width > 1 and clip_rerank:
                    clip_scorer = load_clip_scorer()
                # Run encoder
                image_features = encoder(pixel_values)

                coco_caption = generate_caption(
                    image_features,
                    coco_model,
                    max_length,
                    temperature,
                    top_p,
                    top_k,
                    repetition_penalty,
                    no_repeat_ngram_size,
                    beam_width,
                    length_penalty,
                    clip_rerank=clip_rerank and clip_scorer is not None,
                    clip_scorer=clip_scorer,
                    clip_top_k=clip_top_k,
                    pixel_values=pixel_values,
                )

                if enable_grammar_refinement:
                    with st.spinner("Refining grammar..."):
                        cleaner_tokenizer, cleaner_model = load_grammar_model()
                        coco_caption = refine_caption_grammar(
                            cleaner_tokenizer, cleaner_model, coco_caption
                        )

                ref_captions = lookup_captions(entry.get("id"), captions_by_id)
                st.session_state.coco_caption = coco_caption
                st.session_state.ref_captions = ref_captions

        if st.session_state.coco_caption:
            st.markdown("**Generated caption**")
            st.text(st.session_state.coco_caption)
        if st.session_state.ref_captions:
            st.dataframe(
                pd.DataFrame(
                    st.session_state.ref_captions,
                    columns=["Reference Captions (from humans)"],  # type: ignore
                ),
                hide_index=True,
            )
    else:
        st.info("👆 Click “Random test image” to caption a sample.")


if __name__ == "__main__":
    main()
