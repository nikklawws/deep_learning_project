import argparse
import base64
import hashlib
import json
import random
import re
import shutil
import sqlite3
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import pandas as pd
from ollama import chat
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path(ROOT)
SOURCE_ROOT = Path(
    r"G:\.shortcut-targets-by-id\1mm2Ly4GlVcDdwREyMaWXnw9Mx7Ypr8NF\MultimodalRetrieval\n10000_train_seed42"
)
OUTPUT_ROOT = ROOT / "Benchmark"
JSON_ROOT = OUTPUT_ROOT / "json"
IMAGE_ROOT = OUTPUT_ROOT / "images"
STAGING = OUTPUT_ROOT / ".staging"
SEED = 42
TEXT_MODEL = "qwen3:14b"
VISION_MODEL = "qwen2.5vl:7b"
BATCH_SIZE = 3
MAX_SENTENCES = 8
MAX_SENTENCE_CHARS = 320
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
TITLE_CONNECTORS = {"a", "an", "and", "for", "in", "of", "the", "to"}
STOPWORDS = {
    "a", "about", "above", "after", "all", "also", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "but",
    "by", "can", "could", "did", "do", "does", "during", "each", "for",
    "from", "had", "has", "have", "he", "her", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "may", "might", "more", "most", "no",
    "not", "of", "on", "or", "our", "out", "over", "she", "so", "some",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "up", "was", "we",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "would", "you",
}
TECHNIQUES = [
    "rotation", "mirroring", "flipping", "cropping", "scaling", "greyscale",
    "salt_and_pepper",
]
IMAGE_COUNTS = {
    "image_normal": 300,
    "image_corruption_1": 300,
    "image_corruption_2": 300,
    "image_corruption_3": 300,
    "both_normal": 100,
    "both_typo_only": 100,
    "both_image_corruption_only": 100,
    "both_typo_and_image_corruption": 100,
}
TEXT_COUNTS = {"text_normal": 100, "text_typo": 100}
CONDITIONS = list(TEXT_COUNTS) + list(IMAGE_COUNTS)


def fail(message):
    raise RuntimeError(message)


def clean_english(value):
    value = str(value)
    value = value.translate(str.maketrans({
        "–": "-", "—": " - ", "‑": "-", "‘": "'", "’": "'", "“": '"', "”": '"',
    }))
    value = re.sub(r"\([^)]*[\u3400-\u9fff][^)]*\)", " ", value)
    value = re.sub(r"\[[^]]*[\u3400-\u9fff][^]]*\]", " ", value)
    value = re.sub(r"[\u3400-\u9fff]+", " ", value)
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", errors="ignore").decode("ascii")
    return re.sub(r"\s+", " ", value).strip()


def stable_seed(value):
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return SEED ^ int.from_bytes(digest[:4], "big")


def query_filename(record):
    condition = record["condition"]
    number = int(record["index"])
    if condition == "text_typo":
        return f"text_typo_{record['number_of_typos']:02d}_{number:04d}.json"
    if condition == "both_typo_only":
        return f"both_typo_only_03typos_{number:04d}.json"
    if condition == "both_typo_and_image_corruption":
        return f"both_typo_and_image_corruption_02typos_02techniques_{number:04d}.json"
    if condition == "both_image_corruption_only":
        return f"both_image_corruption_only_2techniques_{number:04d}.json"
    if condition.startswith("image_corruption_"):
        return f"{condition}_{number:04d}.json"
    return f"{condition}_{number:04d}.json"


def image_filename(record, extension):
    record_id = record["record_id"]
    return f"{record_id}{extension}"


def corrupted_image_path(record, techniques):
    filename = record["record_id"] + "__" + "__".join(techniques) + ".jpg"
    return Path("images") / "corrupted" / record["condition"] / filename


def corruption_fields(transformations):
    return {
        f"corruption_{index}": transformation["name"]
        for index, transformation in enumerate(transformations, start=1)
    }


def attach_image_metadata(record, image_record):
    for field in ("image", "number_of_image_techniques", "applied_transformations"):
        record[field] = image_record[field]
    record.update(corruption_fields(image_record["applied_transformations"]))


def article_sentences(article):
    title = str(article["title"]).strip()
    text = str(article["text"])
    title_norm = " ".join(TOKEN_RE.findall(title)).casefold()
    sentences = []
    for raw in SENTENCE_RE.split(text):
        sentence = raw.strip()
        if not sentence or " ".join(TOKEN_RE.findall(sentence)).casefold() == title_norm:
            continue
        sentences.append(sentence)
    cards = []
    for number, sentence in enumerate(sentences[:MAX_SENTENCES], 1):
        # Hide only the complete answer title. Removing every title word broke
        # grammar and damaged the supporting reference text.
        masked = re.sub(
            rf"(?<!\w){re.escape(clean_english(title))}(?!\w)",
            "the subject",
            sentence,
            flags=re.IGNORECASE,
        )
        cards.append(
            {
                "sentence_id": f"S{number:02d}",
                "source_text": sentence,
                "model_text": masked[:MAX_SENTENCE_CHARS],
            }
        )
    return cards


def ensure_ollama_models():
    import urllib.request

    with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=10) as response:
        tags = json.loads(response.read().decode("utf-8"))
    names = {item["name"] for item in tags.get("models", [])}
    missing = {TEXT_MODEL, VISION_MODEL} - names
    if missing:
        fail("Missing local Ollama model(s): " + ", ".join(sorted(missing)))


def ollama_json(model, prompt, schema, images=None, num_predict=512):
    response = chat(
        model=model,
        think=False,
        messages=[{"role": "user", "content": prompt, "images": images or []}],
        format=schema,
        options={
            "temperature": 0.45,
            "num_predict": num_predict,
            "num_ctx": 4096,
            "seed": SEED,
        },
    )
    return json.loads(response.message.content)


def image_to_base64(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
        # Small inputs are sufficient for short visual descriptions and reduce
        # vision-model latency; original and transformed files remain untouched.
        image.thumbnail((320, 320))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=78, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def image_observation_schema(records):
    ids = [record["record_id"] for record in records]
    item = {
        "type": "object",
        "properties": {
            "record_id": {"type": "string", "enum": ids},
            "observation": {"type": "string", "minLength": 8, "maxLength": 260},
        },
        "required": ["record_id", "observation"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "records": {
                "type": "array", "items": item,
                "minItems": len(ids), "maxItems": len(ids),
            }
        },
        "required": ["records"],
        "additionalProperties": False,
    }


def query_response_schema(records):
    ids = [record["record_id"] for record in records]
    item = {
        "type": "object",
        "properties": {
            "record_id": {"type": "string", "enum": ids},
            "query": {
                "type": "string", "minLength": 12, "maxLength": 110,
                "pattern": "\\?$",
            },
            "supporting_sentence_numbers": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1, "maximum": MAX_SENTENCES},
                "minItems": 2,
                "maxItems": 3,
            },
        },
        "required": ["record_id", "query", "supporting_sentence_numbers"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "records": {
                "type": "array", "items": item,
                "minItems": len(ids), "maxItems": len(ids),
            }
        },
        "required": ["records"],
        "additionalProperties": False,
    }


def title_terms_for(article):
    return sorted(
        {
            token
            for token in TOKEN_RE.findall(str(article["title"]))
            if token.casefold() not in TITLE_CONNECTORS and len(token) > 2
        },
        key=str.casefold,
    )


def generation_prompt(records, articles_by_id, observations, previous_queries=()):
    blocks = [
        "Create one concise, natural English question for every record. It must "
        "sound like something a person would actually ask in Wikipedia search, "
        "and end with a question mark. Connect two specific facts from the "
        "numbered sentences so the intended answer is this record's article. "
        "Use 5-14 words. Never copy eight consecutive source words. Do not reveal "
        "the answer title or add unsupported details. IMPORTANT: sentence labels "
        "such as S01 are internal citation IDs and must NEVER appear in the query. "
        "Do not refer to the source article, passage, or numbered sentences in "
        "the question. Put supporting sentence numbers only in the separate "
        "supporting_sentence_numbers JSON field. Preserve uncertainty when the "
        "evidence says may, might, could, or possibly. For text-image records, "
        "write a question grounded in article facts; do not infer identity or "
        "context from a visual caption. Return only the required JSON object."
    ]
    if previous_queries:
        blocks.append(
            "Do not repeat or closely paraphrase these existing queries: "
            + " | ".join(previous_queries[-30:])
        )
    for record in records:
        article = articles_by_id[record["article_id"]]
        facts = "\n".join(
            f"{sentence['sentence_id']}: {sentence['model_text']}"
            for sentence in record["sentence_cards"]
        )
        extra = ""
        if record["condition"].startswith("both_") and observations.get(record["record_id"]):
            extra = "\nVisible image observation: " + observations[record["record_id"]]
        blocks.append(
            f"Record {record['record_id']} (answer hidden)\n"
            "Do not include the answer title in the query.\n"
            f"Numbered source sentences:\n{facts}{extra}"
        )
    return "\n\n".join(blocks)


def make_reference(cited_ids, sentence_cards, article):
    text_by_id = {item["sentence_id"]: item["source_text"] for item in sentence_cards}
    reference = " ".join(text_by_id[item] for item in cited_ids if item in text_by_id)
    return clean_english(reference)


def typo_variant(text, count, rng):
    original = text
    edits = []
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    for _ in range(count):
        words = list(re.finditer(r"[A-Za-z]{2,}", text))
        if not words:
            break
        match = rng.choice(words)
        word = match.group(0)
        start = match.start()
        operations = ["substitute", "insert", "transpose"]
        if len(word) > 3:
            operations.append("delete")
        operation = rng.choice(operations)
        pos = rng.randrange(len(word))
        changed = word
        if operation == "substitute":
            old = word[pos].lower()
            choices = alphabet.replace(old, "")
            new = rng.choice(choices)
            changed = word[:pos] + new + word[pos + 1 :]
        elif operation == "insert":
            changed = word[:pos] + rng.choice(alphabet) + word[pos:]
        elif operation == "delete":
            changed = word[:pos] + word[pos + 1 :]
        elif operation == "transpose":
            pos = min(pos, len(word) - 2)
            changed = word[:pos] + word[pos + 1] + word[pos] + word[pos + 2 :]
        if changed == word:
            operation = "substitute"
            pos = rng.randrange(len(word))
            changed = word[:pos] + rng.choice(alphabet.replace(word[pos].lower(), "")) + word[pos + 1 :]
        text = text[:start] + changed + text[start + len(word) :]
        edits.append({"operation": operation, "before": word, "after": changed})
    if len(edits) != count:
        fail(f"Could not apply exactly {count} typo edits to: {original}")
    return text, edits


def plan_transformations(condition, rng):
    if condition.startswith("image_corruption_"):
        count = int(condition.rsplit("_", 1)[1])
    elif condition in {"both_image_corruption_only", "both_typo_and_image_corruption"}:
        count = 2
    else:
        count = 0
    return rng.sample(TECHNIQUES, count) if count else []


def apply_transformations(image, names, rng):
    details = []
    image = image.convert("RGB")
    original_size = image.size
    for name in names:
        width, height = image.size
        if name == "rotation":
            angle = round(rng.uniform(-25.0, 25.0), 2)
            image = image.rotate(
                angle, resample=Image.Resampling.BICUBIC, expand=False,
                fillcolor=(127, 127, 127),
            )
            details.append({"name": name, "degrees": angle, "expand": False})
        elif name == "mirroring":
            image = ImageOps.mirror(image)
            details.append({"name": name, "axis": "horizontal"})
        elif name == "flipping":
            image = ImageOps.flip(image)
            details.append({"name": name, "axis": "vertical"})
        elif name == "cropping":
            fraction = round(rng.uniform(0.08, 0.18), 3)
            dx = max(1, int(width * fraction))
            dy = max(1, int(height * fraction))
            left = rng.randint(0, dx)
            top = rng.randint(0, dy)
            right = width - rng.randint(0, dx)
            bottom = height - rng.randint(0, dy)
            image = image.crop((left, top, right, bottom)).resize(
                original_size, Image.Resampling.LANCZOS
            )
            details.append(
                {"name": name, "crop_box": [left, top, right, bottom], "resized_to": list(original_size)}
            )
        elif name == "scaling":
            factor = round(rng.uniform(0.65, 1.35), 3)
            scaled_size = (max(1, int(width * factor)), max(1, int(height * factor)))
            scaled = image.resize(scaled_size, Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", original_size, (127, 127, 127))
            if scaled.width >= width and scaled.height >= height:
                x = (scaled.width - width) // 2
                y = (scaled.height - height) // 2
                image = scaled.crop((x, y, x + width, y + height))
            else:
                x = max(0, (width - scaled.width) // 2)
                y = max(0, (height - scaled.height) // 2)
                canvas.paste(scaled, (x, y))
                image = canvas
            details.append({"name": name, "factor": factor, "output_size": list(original_size)})
        elif name == "greyscale":
            image = ImageOps.grayscale(image).convert("RGB")
            details.append({"name": name})
        elif name == "salt_and_pepper":
            import numpy as np

            array = np.asarray(image).copy()
            fraction = round(rng.uniform(0.01, 0.025), 4)
            count = max(1, int(width * height * fraction))
            ys = np.random.default_rng(rng.randrange(2**32)).integers(0, height, count)
            xs = np.random.default_rng(rng.randrange(2**32)).integers(0, width, count)
            salt = np.random.default_rng(rng.randrange(2**32)).integers(0, 2, count).astype(bool)
            array[ys[~salt], xs[~salt]] = 0
            array[ys[salt], xs[salt]] = 255
            image = Image.fromarray(array)
            details.append({"name": name, "pixel_fraction": fraction, "salt_and_pepper_pixels": count})
    return image, details


def source_image_extension(path):
    with Image.open(path) as image:
        fmt = (image.format or "JPEG").upper()
    return fmt, {"JPEG": ".jpg", "JPG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif", "BMP": ".bmp"}.get(fmt, ".png")


def source_unique_links(links):
    per_image = links.groupby("image_id")["article_id"].nunique()
    unique_ids = set(per_image[per_image == 1].index)
    result = links[links["image_id"].isin(unique_ids)].copy()
    result = result.sort_values(["article_id", "image_id", "section_index"])
    return result.drop_duplicates(["article_id", "image_id"])


def make_selection_manifest(articles, links):
    rng = random.Random(SEED)
    unique_links = source_unique_links(links)
    grouped = {
        article_id: group.to_dict(orient="records")
        for article_id, group in unique_links.groupby("article_id")
    }
    article_rows = articles.set_index("article_id").to_dict(orient="index")
    eligible_image_articles = sorted(
        article_id
        for article_id in grouped
        if len(article_sentences({"article_id": article_id, **article_rows[article_id]})) >= 2
    )
    if len(eligible_image_articles) < 1600:
        fail(f"Only {len(eligible_image_articles)} articles have a unique image; need 1,600.")
    selected_image_articles = rng.sample(eligible_image_articles, 1600)
    image_slots = []
    cursor = 0
    for condition, count in IMAGE_COUNTS.items():
        for index in range(1, count + 1):
            article_id = selected_image_articles[cursor]
            cursor += 1
            image_link = rng.choice(grouped[article_id])
            record_id = f"{condition}_{index:04d}"
            techniques = plan_transformations(condition, rng)
            image_slots.append(
                {
                    "record_id": record_id,
                    "condition": condition,
                    "index": index,
                    "article_id": article_id,
                    "article_title": str(article_rows[article_id]["title"]),
                    "article_url": str(article_rows[article_id]["article_url"]),
                    "image_id": str(image_link["image_id"]),
                    "relative_path": str(image_link["relative_path"]),
                    "section_index": int(image_link["section_index"]),
                    "techniques": techniques,
                }
            )
    image_article_ids = set(selected_image_articles)
    remaining_articles = sorted(
        article_id
        for article_id in set(articles["article_id"]) - image_article_ids
        if len(article_sentences({"article_id": article_id, **article_rows[article_id]})) >= 2
    )
    if len(remaining_articles) < 200:
        fail("Fewer than 200 unused articles remain for text-only query sets.")
    selected_text_articles = rng.sample(remaining_articles, 200)
    text_slots = []
    cursor = 0
    for condition, count in TEXT_COUNTS.items():
        for index in range(1, count + 1):
            article_id = selected_text_articles[cursor]
            cursor += 1
            record_id = f"{condition}_{index:04d}"
            typo_count = rng.randint(1, 10) if condition == "text_typo" else 0
            text_slots.append(
                {
                    "record_id": record_id,
                    "condition": condition,
                    "index": index,
                    "article_id": article_id,
                    "article_title": str(article_rows[article_id]["title"]),
                    "article_url": str(article_rows[article_id]["article_url"]),
                    "number_of_typos": typo_count,
                }
            )
    query_slots = []
    for slot in text_slots:
        slot = dict(slot)
        slot["typo_seed"] = stable_seed(slot["record_id"])
        query_slots.append(slot)
    both_conditions = {
        "both_normal": (0, 0),
        "both_typo_only": (3, 0),
        "both_image_corruption_only": (0, 2),
        "both_typo_and_image_corruption": (2, 2),
    }
    for condition, count in both_conditions.items():
        for image_slot in [item for item in image_slots if item["condition"] == condition]:
            slot = dict(image_slot)
            slot["number_of_typos"] = both_conditions[condition][0]
            slot["query_record_id"] = image_slot["record_id"]
            slot["typo_seed"] = stable_seed(slot["record_id"] + "_typo")
            slot["number_of_image_techniques"] = both_conditions[condition][1]
            query_slots.append(slot)
    all_article_ids = [item["article_id"] for item in image_slots + text_slots]
    if len(all_article_ids) != 1800 or len(set(all_article_ids)) != 1800:
        fail("Selection did not produce 1,800 globally distinct article IDs.")
    all_image_ids = [item["image_id"] for item in image_slots]
    if len(all_image_ids) != 1600 or len(set(all_image_ids)) != 1600:
        fail("Selection did not produce 1,600 globally distinct source images.")
    return {
        "seed": SEED,
        "image_slots": image_slots,
        "text_slots": text_slots,
        "query_slots": query_slots,
    }


def load_or_create_manifest(articles, links, resume):
    manifest_path = STAGING / "selection_manifest.json"
    if manifest_path.exists():
        if not resume:
            fail(f"Benchmark already has a selection manifest; use --resume: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("seed") != SEED:
            fail("Existing benchmark manifest uses a different seed.")
        return manifest
    if resume:
        fail("--resume was requested, but the benchmark manifest does not exist.")
    manifest = make_selection_manifest(articles, links)
    STAGING.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def read_image_observations(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_image_outputs(image_slots, resume):
    records_by_id = {}
    for slot in image_slots:
        source = SOURCE_ROOT / slot["relative_path"]
        try:
            fmt, extension = source_image_extension(source)
        except Exception as error:
            fail(f"Could not read selected source image {source}: {error}")
        original_rel = Path("images") / "source" / image_filename(slot, extension)
        original_path = OUTPUT_ROOT / original_rel
        if not (resume and original_path.exists()):
            original_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, original_path)
        if slot["techniques"]:
            output_rel = corrupted_image_path(slot, slot["techniques"])
            output_path = OUTPUT_ROOT / output_rel
            transform_details = []
            if not (resume and output_path.exists()):
                rng = random.Random(stable_seed(slot["record_id"] + "_transform"))
                with Image.open(original_path) as input_image:
                    transformed, transform_details = apply_transformations(
                        input_image, slot["techniques"], rng
                    )
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    transformed.save(output_path, format="JPEG", quality=93, optimize=True)
            else:
                detail_path = STAGING / "transform_details.json"
                cached = json.loads(detail_path.read_text(encoding="utf-8")) if detail_path.exists() else {}
                transform_details = cached.get(slot["record_id"], [])
            if not transform_details:
                rng = random.Random(stable_seed(slot["record_id"] + "_transform"))
                with Image.open(original_path) as input_image:
                    _, transform_details = apply_transformations(input_image, slot["techniques"], rng)
            image_rel = output_rel.as_posix()
        else:
            image_rel = original_rel.as_posix()
            transform_details = []
        records_by_id[slot["record_id"]] = {
            "record_id": slot["record_id"],
            "condition": slot["condition"],
            "seed": SEED,
            "answer": {
                "article_id": slot["article_id"],
                "title": slot["article_title"],
                "article_url": slot["article_url"],
            },
            "image": {
                "image_id": slot["image_id"],
                "source_relative_path": slot["relative_path"],
                "section_index": slot["section_index"],
                "linked_article_count": 1,
                "original_image_path": str((OUTPUT_ROOT / original_rel).resolve()),
                "original_image_path_relative": original_rel.as_posix(),
                "image_path": str((OUTPUT_ROOT / image_rel).resolve()),
                "image_path_relative": image_rel,
                "source_format": fmt,
            },
            "number_of_image_techniques": len(slot["techniques"]),
            "applied_transformations": transform_details,
            **corruption_fields(transform_details),
        }
        if not slot["condition"].startswith("both_"):
            filename = image_filename_for_json(slot)
            write_json(JSON_ROOT / slot["condition"] / filename, records_by_id[slot["record_id"]])
    return records_by_id


def image_filename_for_json(slot):
    condition = slot["condition"]
    index = slot["index"]
    return f"{condition}_{index:04d}.json"


def update_cached_image_filenames(image_records, image_slots, query_slots):
    replacements = {}
    for record in image_records.values():
        fields = corruption_fields(record["applied_transformations"])
        if not fields:
            continue
        image = record["image"]
        old_relative = image["image_path_relative"]
        new_relative = corrupted_image_path(record, fields.values()).as_posix()
        new_path = OUTPUT_ROOT / new_relative
        if old_relative == new_relative:
            continue
        old_path = OUTPUT_ROOT / old_relative
        if old_path.exists():
            old_path.rename(new_path)
        if not new_path.is_file():
            fail(f"Missing renamed image for {record['record_id']}: {new_path}")
        replacements[old_relative] = new_relative
        image["image_path_relative"] = new_relative
        image["image_path"] = str(new_path.resolve())
        record.update(fields)
    if not replacements:
        return False
    for slot in image_slots:
        if not slot["condition"].startswith("both_"):
            path = JSON_ROOT / slot["condition"] / image_filename_for_json(slot)
            write_json(path, image_records[slot["record_id"]])
    for slot in query_slots:
        if slot["condition"].startswith("both_"):
            path = JSON_ROOT / slot["condition"] / query_slot_filename(slot)
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                attach_image_metadata(record, image_records[slot["record_id"]])
                write_json(path, record)
    preview = OUTPUT_ROOT / "Preview.html"
    if preview.is_file():
        html = preview.read_text(encoding="utf-8")
        for old_relative, new_relative in replacements.items():
            html = html.replace(old_relative, new_relative)
        preview.write_text(html, encoding="utf-8")
    return True


def image_caption_prompt(records):
    labels = [record["record_id"] for record in records]
    return (
        "For the attached images, return one short, factual English observation "
        "per image. Describe only what is visibly present. Do not infer identity, "
        "article title, location, date, or context. The images are in this order: "
        + ", ".join(labels)
        + ". Pair each observation with the matching record_id in the JSON schema."
    )


def caption_combined_images(image_records, resume):
    caption_path = STAGING / "image_observations.json"
    observations = read_image_observations(caption_path) if resume else {}
    combined = [item for item in image_records.values() if item["condition"].startswith("both_")]
    missing = [item for item in combined if item["record_id"] not in observations]
    for start in range(0, len(missing), BATCH_SIZE):
        batch = missing[start : start + BATCH_SIZE]
        paths = [Path(item["image"]["original_image_path"]) for item in batch]
        images = [image_to_base64(path) for path in paths]
        response = ollama_json(
            VISION_MODEL,
            image_caption_prompt(batch),
            image_observation_schema(batch),
            images=images,
            num_predict=320,
        )
        for item in response.get("records", []):
            if item.get("record_id") in {record["record_id"] for record in batch}:
                observations[item["record_id"]] = clean_english(item.get("observation", ""))
        if any(not observations.get(item["record_id"]) for item in batch):
            fail("Vision model omitted an image observation in a combined batch.")
        caption_path.write_text(json.dumps(observations, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        print(f"Observed combined images: {len(observations)}/{len(combined)}")
    return observations


def query_quality(query, article, cited_ids, sentence_cards, category, image_observation=""):
    issues = []
    words = query.split()
    if not 5 <= len(words) <= 18:
        issues.append("query length outside the preferred 5-18 word range")
    if not query.endswith("?"):
        issues.append("query is not phrased as a question")
    if not query.isascii():
        issues.append("query contains non-ASCII characters")
    title_phrase = " ".join(TOKEN_RE.findall(str(article["title"]))).casefold()
    query_phrase = " ".join(TOKEN_RE.findall(query)).casefold()
    if title_phrase and title_phrase in query_phrase:
        issues.append("query states the answer title")
    if re.search(r"\bS\d{1,2}\b", query, re.IGNORECASE):
        issues.append("query contains an internal sentence label")
    if re.search(
        r"\b(?:(?:according to|based on) (?:the |this |these )?"
        r"(?:source|article|passage|text|sentence|evidence|provided information)\b"
        r"|in sentence \d+\b|source text\b|the source says\b)",
        query,
        re.IGNORECASE,
    ):
        issues.append("query refers to source wording instead of asking naturally")
    cited_text = " ".join(
        item["source_text"] for item in sentence_cards if item["sentence_id"] in cited_ids
    )
    cited_tokens = {term.casefold() for term in TOKEN_RE.findall(cited_text + " " + image_observation)}
    query_tokens = {term.casefold() for term in TOKEN_RE.findall(query)}
    if len(query_tokens.intersection(cited_tokens)) < 2:
        issues.append("query has weak lexical grounding in cited text")
    uncertainty_text = re.sub(r"\b(?:\d{1,2}\s+May|May\s+\d{1,2})\b", " ", cited_text)
    if re.search(r"\b(might|may|could|possibly)\b", uncertainty_text, re.I) and not re.search(
        r"\b(might|may|could|possibly)\b", query, re.I
    ):
        issues.append("query may remove uncertainty stated in evidence")
    from difflib import SequenceMatcher

    source_tokens = [term.casefold() for term in TOKEN_RE.findall(str(article["text"]))]
    ordered_query = [term.casefold() for term in TOKEN_RE.findall(query)]
    if SequenceMatcher(None, ordered_query, source_tokens, autojunk=False).find_longest_match().size >= 8:
        issues.append("query copies eight or more consecutive article words")
    return issues


def query_slot_filename(slot):
    return query_filename(slot)


def make_query_candidate_schema(batch):
    return query_response_schema(batch)


def query_prompt_records(batch, articles_by_id, observations, previous_queries):
    return generation_prompt(batch, articles_by_id, observations, previous_queries)


def create_query_json(slot, candidate, articles_by_id, image_records, observations):
    article = articles_by_id[slot["article_id"]]
    sentence_cards = article_sentences(article)
    cited_numbers = candidate.get("supporting_sentence_numbers", [])
    cited_ids = [f"S{int(number):02d}" for number in cited_numbers if isinstance(number, int)]
    valid_ids = {item["sentence_id"] for item in sentence_cards}
    cited_ids = list(dict.fromkeys(item for item in cited_ids if item in valid_ids))
    issues = []
    if len(cited_ids) < 2:
        cited_ids = [item["sentence_id"] for item in sentence_cards[:2]]
        issues.append("model citations were invalid; first two source sentences substituted")
    query = clean_english(candidate.get("query", ""))
    if not query:
        query = clean_english("Find the article about " + sentence_cards[0]["model_text"][:70])
        issues.append("model query was empty; a draft clue was constructed from source text")
    observation = observations.get(slot["record_id"], "")
    issues.extend(
        query_quality(query, article, cited_ids, sentence_cards, slot["condition"], observation)
    )
    cited = [item for item in sentence_cards if item["sentence_id"] in cited_ids]
    reference = make_reference(cited_ids, sentence_cards, article)
    if len(reference.split()) < 6:
        issues.append("reference evidence is shorter than six words")
    query_type = "text_and_image" if slot["condition"].startswith("both_") else "text"
    record = {
        "record_id": slot["record_id"],
        "condition": slot["condition"],
        "seed": SEED,
        "query_type": query_type,
        "query": query,
        "original_query": query,
        "number_of_typos": 0,
        "answer": {
            "article_id": slot["article_id"],
            "title": slot["article_title"],
            "article_url": slot["article_url"],
        },
        "reference": reference,
        "evidence": {
            "supporting_sentence_ids": cited_ids,
            "supporting_sentences": [
                {"sentence_id": item["sentence_id"], "text": item["source_text"]}
                for item in cited
            ],
            "image_observation": observation,
        },
        "image": None,
        "query_quality": {
            "status": "review_required" if issues else "passed",
            "issues": list(dict.fromkeys(issues)),
            "human_review_required": True,
        },
        "semantic_uniqueness_review": "human_review_required",
    }
    if query_type == "text_and_image":
        attach_image_metadata(record, image_records[slot["record_id"]])
    typo_count = int(slot.get("number_of_typos", 0))
    if typo_count:
        typed_query, edits = typo_variant(query, typo_count, random.Random(slot["typo_seed"]))
        record["original_query"] = query
        record["query"] = typed_query
        record["number_of_typos"] = typo_count
        record["typo_edits"] = edits
    return record


def generate_query_records(query_slots, articles_by_id, image_records, observations, resume):
    seen_query_strings = set()
    records_by_id = {}
    slots_to_generate = []
    for slot in query_slots:
        path = JSON_ROOT / slot["condition"] / query_slot_filename(slot)
        if resume and path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            records_by_id[slot["record_id"]] = record
            seen_query_strings.add(
                " ".join(TOKEN_RE.findall(record.get("query", ""))).casefold()
            )
            seen_query_strings.add(
                " ".join(TOKEN_RE.findall(record.get("original_query", ""))).casefold()
            )
            continue
        slot["sentence_cards"] = article_sentences(articles_by_id[slot["article_id"]])
        slots_to_generate.append(slot)
    batches = [
        slots_to_generate[start : start + BATCH_SIZE]
        for start in range(0, len(slots_to_generate), BATCH_SIZE)
    ]
    deferred = {}
    unresolved = []
    for batch in batches:
        prompt = query_prompt_records(
            batch, articles_by_id, observations, sorted(seen_query_strings)
        )
        if batch[0]["record_id"] in deferred:
            prompt += "\nWrite a different question from this rejected attempt: " + deferred[batch[0]["record_id"]]
        response = None
        for attempt in range(2):
            try:
                response = ollama_json(
                    TEXT_MODEL, prompt, make_query_candidate_schema(batch), num_predict=512
                )
                break
            except Exception as error:
                if attempt:
                    raise
                prompt += "\nReturn a complete schema-valid JSON object. Error: " + str(error)
        candidates = {
            item.get("record_id"): item
            for item in response.get("records", [])
            if isinstance(item, dict)
        }
        for slot in batch:
            record_id = slot["record_id"]
            candidate = candidates.get(slot["record_id"], {})
            record = None
            query_key = base_key = ""
            hard_issues = []
            attempts = 6 if record_id in deferred else 3
            for retry in range(attempts):
                record = create_query_json(
                    slot, candidate, articles_by_id, image_records, observations
                )
                query_key = " ".join(TOKEN_RE.findall(record["query"])).casefold()
                base_key = " ".join(TOKEN_RE.findall(record["original_query"])).casefold()
                issues = record["query_quality"]["issues"]
                hard_issues = [
                    issue for issue in issues
                    if issue not in {
                        "query has weak lexical grounding in cited text",
                        "query may remove uncertainty stated in evidence",
                        "query copies eight or more consecutive article words",
                    }
                ]
                duplicate = query_key in seen_query_strings or base_key in seen_query_strings
                if not duplicate and not hard_issues:
                    break
                if retry == attempts - 1:
                    break
                duplicate_values = sorted(seen_query_strings)
                retry_prompt = query_prompt_records(
                    [slot], articles_by_id, observations, duplicate_values
                )
                retry_prompt += (
                    f"\nRepair attempt {retry + 1}. Previous question: {record['original_query']!r}"
                    "\nYour previous question failed these checks: "
                    + ("; ".join(hard_issues) if hard_issues else "it duplicated an existing query")
                    + ". Write a different, natural user question. Never include sentence IDs, "
                    "citation instructions, or phrases such as 'according to'. Put evidence "
                    "sentence numbers only in supporting_sentence_numbers. Avoid these existing "
                    "query strings: " + " | ".join(duplicate_values[-30:])
                )
                revised = ollama_json(
                    TEXT_MODEL,
                    retry_prompt,
                    make_query_candidate_schema([slot]),
                    num_predict=256,
                )
                revised_candidates = {
                    item.get("record_id"): item
                    for item in revised.get("records", [])
                    if isinstance(item, dict)
                }
                candidate = revised_candidates.get(slot["record_id"], {})
            if duplicate or hard_issues:
                reason = ", ".join(hard_issues) if hard_issues else "duplicate query"
                if record_id in deferred:
                    unresolved.append(record_id)
                    print(f"Needs a verified repair: {record_id} ({reason})")
                else:
                    deferred[record_id] = record["original_query"]
                    batches.append([slot])
                    print(f"Deferred {record_id} for a second pass ({reason})")
                continue
            seen_query_strings.add(query_key)
            seen_query_strings.add(base_key)
            records_by_id[slot["record_id"]] = record
            filename = query_slot_filename(slot)
            write_json(JSON_ROOT / slot["condition"] / filename, record)
        print(f"Generated text records: {len(records_by_id)}/{len(query_slots)}")
    if unresolved:
        fail("Could not produce valid queries for: " + ", ".join(unresolved))
    return records_by_id


def attach_local_retrieval_screen(query_records, articles):
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute(
            "CREATE VIRTUAL TABLE article_search USING FTS5(article_id UNINDEXED, title, content)"
        )
        connection.executemany(
            "INSERT INTO article_search (article_id, title, content) VALUES (?, ?, ?)",
            ((row.article_id, row.title, row.text) for row in articles.itertuples(index=False)),
        )
    except sqlite3.Error as error:
        print(f"FTS screening unavailable: {error}")
        return
    file_by_record = {}
    for condition in list(TEXT_COUNTS) + [
        "both_normal", "both_typo_only", "both_image_corruption_only",
        "both_typo_and_image_corruption",
    ]:
        for path in (JSON_ROOT / condition).glob("*.json"):
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            file_by_record[stored.get("record_id")] = path
    for record in query_records:
        supporting_sentences = record.get("evidence", {}).get("supporting_sentences", [])
        if supporting_sentences:
            record["reference"] = clean_english(" ".join(item["text"] for item in supporting_sentences))
        query = record["query"]
        terms = list(dict.fromkeys(
            token.casefold()
            for token in TOKEN_RE.findall(query)
            if token.casefold() not in STOPWORDS and len(token) > 2
        ))
        candidates = []
        if terms:
            expression = " OR ".join(f'"{term}"' for term in terms)
            try:
                rows = connection.execute(
                    "SELECT article_id, title, bm25(article_search) FROM article_search "
                    "WHERE article_search MATCH ? ORDER BY bm25(article_search) LIMIT 10",
                    (expression,),
                ).fetchall()
                candidates = [
                    {"article_id": row[0], "title": row[1], "bm25": float(row[2])}
                    for row in rows
                ]
            except sqlite3.Error:
                candidates = []
        target = record["answer"]["article_id"]
        ranks = [index for index, item in enumerate(candidates, 1) if item["article_id"] == target]
        record["local_retrieval_screen"] = {
            "target_rank_in_top_10": ranks[0] if ranks else None,
            "candidate_articles": candidates,
            "human_review_required": True,
            "scope": "Local full-text shortlist only; not a semantic uniqueness guarantee.",
        }
        path = file_by_record.get(record["record_id"])
        if path is None:
            fail(f"Could not locate JSON file for record {record['record_id']}.")
        write_json(path, record)
    connection.close()


def find_json_path(record):
    condition = record["condition"]
    path = JSON_ROOT / condition
    matches = list(path.glob("*.json"))
    for item in matches:
        try:
            data = json.loads(item.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("record_id") == record["record_id"]:
            return item
    fail(f"Could not locate JSON file for record {record['record_id']}.")


def read_all_json(condition):
    directory = JSON_ROOT / condition
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    ]


def parquet_row(record):
    image = record.get("image") or {}
    answer = record.get("answer", {})
    evidence = record.get("evidence", {})
    return {
        "record_id": record.get("record_id"),
        "condition": record["condition"],
        "seed": record.get("seed", SEED),
        "query_type": record.get("query_type"),
        "query": record.get("query"),
        "original_query": record.get("original_query"),
        "number_of_typos": record.get("number_of_typos", 0),
        "answer_article_id": answer.get("article_id"),
        "answer_title": answer.get("title"),
        "article_url": answer.get("article_url"),
        "source_image_id": image.get("image_id"),
        "source_relative_path": image.get("source_relative_path"),
        "image_path": image.get("image_path"),
        "image_path_relative": image.get("image_path_relative"),
        "original_image_path": image.get("original_image_path"),
        "original_image_path_relative": image.get("original_image_path_relative"),
        "number_of_image_techniques": record.get("number_of_image_techniques", 0),
        "corruption_1": record.get("corruption_1"),
        "corruption_2": record.get("corruption_2"),
        "corruption_3": record.get("corruption_3"),
        "applied_transformations": json.dumps(record.get("applied_transformations", []), ensure_ascii=False),
        "typo_edits": json.dumps(record.get("typo_edits", []), ensure_ascii=False),
        "reference": record.get("reference"),
        "supporting_sentence_ids": json.dumps(evidence.get("supporting_sentence_ids", [])),
        "supporting_sentences": json.dumps(evidence.get("supporting_sentences", []), ensure_ascii=False),
        "image_observation": evidence.get("image_observation"),
        "query_quality": json.dumps(record.get("query_quality", {}), ensure_ascii=False),
        "local_retrieval_screen": json.dumps(record.get("local_retrieval_screen", {}), ensure_ascii=False),
        "semantic_uniqueness_review": record.get("semantic_uniqueness_review"),
    }


def write_parquets():
    parquet_root = OUTPUT_ROOT / "parquet"
    parquet_root.mkdir(parents=True, exist_ok=True)
    for condition in CONDITIONS:
        frame = pd.DataFrame(parquet_row(record) for record in read_all_json(condition))
        frame.to_parquet(parquet_root / f"{condition}.parquet", index=False)
        print(f"Wrote {condition}.parquet: {len(frame)} rows")


def validate_outputs(manifest):
    all_records = []
    for condition in CONDITIONS:
        records = read_all_json(condition)
        expected = TEXT_COUNTS.get(condition, IMAGE_COUNTS.get(condition))
        if len(records) != expected:
            fail(f"{condition} has {len(records)} JSON files; expected {expected}.")
        for record in records:
            if record.get("condition") != condition or record.get("seed") != SEED:
                fail(f"Bad condition or seed in {record.get('record_id')}.")
            all_records.append(record)
    article_ids = [record["answer"]["article_id"] for record in all_records]
    if len(article_ids) != 1800 or len(set(article_ids)) != 1800:
        fail("Benchmark does not have 1,800 distinct answer articles.")
    image_records = [record for record in all_records if record.get("image")]
    image_ids = [record["image"]["image_id"] for record in image_records]
    if len(image_ids) != 1600 or len(set(image_ids)) != 1600:
        fail("Benchmark does not have 1,600 distinct source images.")
    query_records = [record for record in all_records if record.get("query")]
    normalized_queries = [" ".join(TOKEN_RE.findall(record["query"])).casefold() for record in query_records]
    if len(normalized_queries) != 600 or len(set(normalized_queries)) != 600:
        fail("Benchmark query strings are not globally distinct.")
    query_owner = {}
    for record in query_records:
        for value in {record.get("query", ""), record.get("original_query", "")}:
            normalized = " ".join(TOKEN_RE.findall(value)).casefold()
            if not normalized:
                continue
            owner = query_owner.get(normalized)
            if owner is not None and owner != record["record_id"]:
                fail(f"Duplicate query or typo-less query across records: {normalized}")
            query_owner[normalized] = record["record_id"]
    for record in image_records:
        image_path = Path(record["image"]["image_path"])
        if not image_path.is_file():
            fail(f"Missing viewable image file for {record['record_id']}: {image_path}")
        expected_techniques = record.get("number_of_image_techniques", 0)
        if len(record.get("applied_transformations", [])) != expected_techniques:
            fail(f"Wrong corruption technique count for {record['record_id']}.")
        fields = corruption_fields(record.get("applied_transformations", []))
        if any(record.get(field) != value for field, value in fields.items()):
            fail(f"Corruption fields do not match the techniques for {record['record_id']}.")
        if fields and image_path.name != corrupted_image_path(record, fields.values()).name:
            fail(f"Corruption names are missing from the image filename for {record['record_id']}.")
    for condition, count in TEXT_COUNTS.items():
        if condition == "text_typo":
            for record in read_all_json(condition):
                if not 1 <= record["number_of_typos"] <= 10:
                    fail(f"Invalid typo count in {record['record_id']}.")
                if len(record.get("typo_edits", [])) != record["number_of_typos"]:
                    fail(f"Typo edit count mismatch in {record['record_id']}.")
    for condition, expected_typos in (("both_typo_only", 3), ("both_typo_and_image_corruption", 2)):
        for record in read_all_json(condition):
            if record["number_of_typos"] != expected_typos:
                fail(f"Invalid typo count in {record['record_id']}.")
            if len(record.get("typo_edits", [])) != expected_typos:
                fail(f"Typo edit count mismatch in {record['record_id']}.")
    for condition in CONDITIONS:
        parquet_path = OUTPUT_ROOT / "parquet" / f"{condition}.parquet"
        if not parquet_path.is_file():
            fail(f"Missing Parquet file: {parquet_path}")
        frame = pd.read_parquet(parquet_path)
        expected = TEXT_COUNTS.get(condition, IMAGE_COUNTS.get(condition))
        if len(frame) != expected:
            fail(f"{parquet_path.name} has {len(frame)} rows; expected {expected}.")
    return {
        "records": len(all_records),
        "articles": len(set(article_ids)),
        "unique_source_images": len(set(image_ids)),
        "query_records": len(query_records),
        "queries_flagged": sum(
            record.get("query_quality", {}).get("status") == "review_required"
            for record in query_records
        ),
    }


def write_readme(summary):
    text = f"""# Multimodal retrieval benchmark

Generated locally with seed {SEED}. The source Parquet files and images on Google Drive were read only.

## Contents

- 100 normal text queries and 100 text queries with 1–10 typos.
- 300 normal images and 300 each with one, two, or three image corruption techniques.
- 100 records in each combined text-image condition: normal, three text typos only, two image techniques only, and two text typos plus two image techniques.
- One JSON file per record and one Parquet index per condition under `parquet/`.
- Every image record points to a directly viewable local image file under `images/`.

There are {summary['records']} records, {summary['articles']} distinct answer articles, {summary['unique_source_images']} distinct source images, and {summary['query_records']} query records. {summary['queries_flagged']} query records have generation-quality warnings. All query records retain a local full-text retrieval shortlist and require human review for semantic uniqueness; lexical retrieval does not prove that no other article could answer a clue.

Typos are individual character insertions, deletions, substitutions, or adjacent transpositions. Each typo record includes its clean query, the edited query, and the number and kinds of edits. Image corruption parameters are recorded per image. Horizontal mirroring and vertical flipping are separate techniques.

JSON records and Parquet rows include an absolute local `image_path` that opens directly, plus `image_path_relative` for portability. `source_relative_path` records the original Drive relative path for provenance.

Corrupted image filenames list the techniques in application order. The `corruption_1`, `corruption_2`, and `corruption_3` fields name the corresponding techniques, and `applied_transformations` retains their parameters.
"""
    if (OUTPUT_ROOT / "FILE_LOCATIONS.md").is_file():
        text += "\nSee [file locations](FILE_LOCATIONS.md), the [JSON record guide](JSON_RECORDS.md), and the [Parquet column guide](PARQUET_COLUMNS.md).\n"
    (OUTPUT_ROOT / "README.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Continue an existing local benchmark run.")
    parser.add_argument(
        "--skip-vision", action="store_true",
        help="Generate combined questions from article text without model-generated image captions.",
    )
    args = parser.parse_args()
    ensure_ollama_models()
    if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()) and not args.resume:
        fail(f"{OUTPUT_ROOT} already contains files; use --resume or move it first.")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    JSON_ROOT.mkdir(parents=True, exist_ok=True)
    STAGING.mkdir(parents=True, exist_ok=True)
    articles = pd.read_parquet(DATASET_ROOT / "usable_articles.parquet")
    links = pd.read_parquet(DATASET_ROOT / "usable_article_images.parquet")
    articles_by_id = {
        row["article_id"]: row
        for row in articles.to_dict(orient="records")
    }
    manifest = load_or_create_manifest(articles, links, args.resume)
    image_slots = manifest["image_slots"]
    query_slots = manifest["query_slots"]
    print(f"Manifest ready: {len(image_slots)} distinct images, {len(query_slots)} query records.")
    image_record_cache = STAGING / "image_records.json"
    if args.resume and image_record_cache.is_file():
        image_records = json.loads(image_record_cache.read_text(encoding="utf-8"))
        if update_cached_image_filenames(image_records, image_slots, query_slots):
            write_json(image_record_cache, image_records)
    else:
        image_records = save_image_outputs(image_slots, args.resume)
        # Persist transform details for clean resume and auditing.
        image_record_cache.write_text(
            json.dumps(image_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    observations = (
        {} if args.skip_vision
        else caption_combined_images(image_records, args.resume)
    )
    query_records_by_id = generate_query_records(
        query_slots, articles_by_id, image_records, observations, args.resume
    )
    query_records = list(query_records_by_id.values())
    attach_local_retrieval_screen(query_records, articles)
    # Re-read query JSONs after the local retrieval screen updated them.
    # Combined records receive their already generated local image metadata.
    for slot in query_slots:
        if not slot["condition"].startswith("both_"):
            continue
        path = JSON_ROOT / slot["condition"] / query_slot_filename(slot)
        record = json.loads(path.read_text(encoding="utf-8"))
        attach_image_metadata(record, image_records[slot["record_id"]])
        write_json(path, record)
    # Save the image-only records after query records have been generated.
    for slot in image_slots:
        if slot["condition"].startswith("both_"):
            continue
        path = JSON_ROOT / slot["condition"] / image_filename_for_json(slot)
        record = image_records[slot["record_id"]]
        write_json(path, record)
    # Query Parquet rows need the image metadata for combined conditions; it was
    # attached above before the Parquet aggregation.
    write_parquets()
    summary = validate_outputs(manifest)
    for guide in ("FILE_LOCATIONS.md", "JSON_RECORDS.md", "PARQUET_COLUMNS.md"):
        staged_guide = STAGING / guide
        if staged_guide.is_file():
            staged_guide.replace(OUTPUT_ROOT / guide)
    write_readme(summary)
    print(json.dumps(summary, indent=2))
    print(f"Benchmark written locally: {OUTPUT_ROOT}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"BENCHMARK GENERATION FAILED: {error}", file=sys.stderr)
        sys.exit(1)
