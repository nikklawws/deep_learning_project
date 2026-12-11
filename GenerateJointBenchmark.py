"""Split the shared-image release and build a verified joint-input extension."""

import argparse
import base64
from collections import defaultdict
import hashlib
from html import escape
import json
from pathlib import Path
import random
import re
import shutil

import pandas as pd

import GenerateBenchmark as benchmark
import ReviseBenchmark as shared


ROOT = shared.BENCHMARK
JOINT_RELEASE = ROOT / 'joint_evaluation'
JOINT_STAGE = ROOT / '.staging' / 'joint_revision'
CONDITIONS = {'uncertain_normal': 'uncertain_both_normal',
              'uncertain_typo_corruption': 'uncertain_both_typo_corruption'}
IMAGE_PATH_FIELDS = ('image_path', 'image_path_relative')
CLEAN_PATH_FIELDS = ('original_image_path', 'original_image_path_relative')
PROPER_PHRASE = re.compile(r"\b[A-Z][A-Za-z]{2,}(?:[ \t]+(?:[A-Z][A-Za-z]{2,}|of|the|and|de)){1,5}\b")
YEAR = re.compile(r'\b(?:1[5-9]\d{2}|20[012]\d)\b')
CONNECTORS = {'and', 'de', 'of', 'the'}
OPENERS = {'a', 'an', 'after', 'at', 'before', 'during', 'following', 'for', 'in', 'on', 'since', 'the', 'this'}
GENERIC = {'the united states', 'united states', 'world war', 'north east', 'south west',
           'external links', 'new york', 'see also', 'united kingdom'}


def phrase_candidates(text, title):
    title_words = set(shared.normalized(title).split())
    candidates = {}
    for match in PROPER_PHRASE.finditer(text[:6000]):
        words = match.group().split()
        while words and words[0].lower() in OPENERS:
            words.pop(0)
        while words and words[-1].lower() in CONNECTORS:
            words.pop()
        if not 2 <= len(words) <= 6:
            continue
        phrase = ' '.join(words)
        key = shared.normalized(phrase)
        if key not in GENERIC and not (set(key.split()) <= title_words):
            candidates.setdefault(key, (phrase, match.start(), False))
    for match in YEAR.finditer(text[:3200]):
        year = match.group()
        if year not in title_words:
            candidates.setdefault(year, (year, match.start(), True))
    return candidates


def supporting_excerpt(text, normalized_phrase):
    phrase_re = re.compile(r'\b' + r'\W+'.join(map(re.escape, normalized_phrase.split())) + r'\b', re.I)
    for sentence in benchmark.SENTENCE_RE.split(text):
        match = phrase_re.search(sentence)
        if match:
            return sentence[max(0, match.start() - 150):match.end() + 150].strip()
    return ''


def build_text_lookup(index):
    cache = {}

    def lookup(phrase):
        if phrase not in cache:
            expression = f'content : "{phrase}"'
            rows = index.execute('SELECT article_id FROM articles WHERE articles MATCH ?', (expression,)).fetchall()
            cache[phrase] = {aid for (aid,) in rows}
        return cache[phrase]

    return lookup


def choose_moves(records, articles, lookup, occupied):
    used = set()
    plans = []
    for condition, records_for_condition in records.items():
        order = sorted(records_for_condition, key=lambda source: benchmark.stable_seed(source['record_id'] + '_joint'))
        for record in order:
            if sum(plan['source']['condition'] == condition for plan in plans) == 50:
                break
            target = record['answer']['article_id']
            image_ids = {row['article_id'] for row in record['image_candidate_articles']}
            phrases = phrase_candidates(articles[target]['text'], articles[target]['title'])
            proposals = []
            number = 1 + sum(plan['source']['condition'] == condition for plan in plans)
            record_id = f'{CONDITIONS[condition]}_{number:04d}'
            for key, (phrase, position, year) in phrases.items():
                if key in used:
                    continue
                hits = lookup(key)
                if len(hits) < 2 or hits & image_ids != {target}:
                    continue
                # Prefer useful named clues near the lead with genuine alternatives.
                priority = (year, not 2 <= len(hits) <= 35, position // 300, abs(len(hits) - 6), key)
                proposals.append((priority, key, phrase, hits))
            for _, key, phrase, hits in sorted(proposals):
                query = f'Which article associated with this image mentions "{phrase}"?'
                count = record['number_of_typos']
                if count:
                    variant, edits = benchmark.typo_variant(query, count, random.Random(benchmark.stable_seed(record_id + '_typo')))
                else:
                    variant, edits = query, []
                keys = {shared.normalized(value) for value in (query, variant)}
                if keys & occupied or (count and len(keys) != 2):
                    continue
                witnesses = []
                for aid in sorted(hits - {target}, key=lambda aid: benchmark.stable_seed(record_id + aid)):
                    evidence = supporting_excerpt(articles[aid]['text'], key)
                    if evidence:
                        witnesses.append({'article_id': aid, 'title': articles[aid]['title'], 'excerpt': evidence})
                    if len(witnesses) == 3:
                        break
                target_excerpt = supporting_excerpt(articles[target]['text'], key)
                if not witnesses or not target_excerpt:
                    continue
                occupied.update(keys)
                used.add(key)
                plans.append({'source': record, 'record_id': record_id, 'condition': CONDITIONS[condition],
                              'query': variant, 'original_query': query, 'typo_edits': edits,
                              'phrase': phrase, 'normalized_phrase': key, 'text_count': len(hits),
                              'text_witnesses': witnesses, 'target_excerpt': target_excerpt})
                break
        count = sum(plan['source']['condition'] == condition for plan in plans)
        if count != 50:
            raise RuntimeError(f'{condition} has only {count} eligible joint replacements.')
    return plans


def load_previous_release():
    records = {}
    for condition in CONDITIONS:
        directory = shared.SHARED_RELEASE / 'hybrid' / condition / 'json'
        records[condition] = []
        for path in sorted(directory.glob('*.json')):
            record = shared.load_json(path)
            record.pop('data')
            record['_source_path'] = path.relative_to(shared.SHARED_RELEASE).as_posix()
            records[condition].append(record)
        assert len(records[condition]) == 100
    return records


def initial_queries(records):
    values = set()
    for path in (ROOT / 'json').glob('*/*.json'):
        row = shared.load_json(path)
        if row.get('query'):
            values.update(shared.normalized(row[key]) for key in ('query', 'original_query'))
    for rows in records.values():
        for row in rows:
            values.update(shared.normalized(row[key]) for key in ('query', 'original_query'))
    return values


def make_joint_record(plan):
    source = plan['source']
    record = shared.load_json(shared.SHARED_RELEASE / source['_source_path'])
    condition = plan['condition']
    number = plan['record_id'].rsplit('_', 1)[1]
    count = record['number_of_typos']
    label = f'02typos_02techniques_{number}' if count else number
    suffix = ''.join('__' + t['name'] for t in record['applied_transformations'])
    rel = f'hybrid/{condition}/json/{condition}_{label}{suffix}.json'
    record['source_shared_record_id'] = record['record_id']
    record['record_id'] = plan['record_id']
    record['condition'] = condition
    record['query'] = plan['query']
    record['original_query'] = plan['original_query']
    if count:
        record['typo_edits'] = plan['typo_edits']
    record['reference'] = benchmark.clean_english(plan['target_excerpt'])
    record['evidence'] = {'supporting_sentence_ids': [], 'supporting_sentences': [], 'image_observation': '',
                          'matched_corpus_excerpt': plan['target_excerpt']}
    record['query_quality'] = {'status': 'passed', 'issues': [], 'human_review_required': True}
    record['semantic_uniqueness_review'] = 'verified_candidate_intersection'
    record['disambiguation_source'] = 'text_and_image'
    record.pop('local_retrieval_screen', None)
    record['joint_answer_evidence'] = {
        'text_match_rule': 'case-insensitive FTS5 token-phrase match in dataset article text',
        'text_phrase': plan['phrase'], 'text_candidate_count': plan['text_count'],
        'text_only_alternatives': plan['text_witnesses'],
        'image_candidate_article_count': len(record['image_candidate_articles']),
        'joint_candidate_article_ids': [record['answer']['article_id']],
    }
    for key in IMAGE_PATH_FIELDS:
        record['image'][key] = rel
    if not count:
        for key in CLEAN_PATH_FIELDS:
            record['image'][key] = rel
    return record


def stage_release(plans, records, lookup):
    moved = {plan['source']['record_id'] for plan in plans}
    manifest_path = JOINT_STAGE/'manifest.json'
    previous = shared.load_json(manifest_path) if manifest_path.is_file() else []
    manifest = []
    for condition, candidates in records.items():
        retained = [record for record in candidates if record['record_id'] not in moved]
        assert len(retained) == 50
        for record in retained:
            path = Path(record['_source_path'])
            copy_verified(shared.SHARED_RELEASE/path, JOINT_RELEASE/path)
        original_table = shared.SHARED_RELEASE/'hybrid'/condition/'parquet'/f'{condition}.parquet'
        frame = pd.read_parquet(original_table)
        frame = frame[frame['record_id'].isin({record['record_id'] for record in retained})].reset_index(drop=True)
        assert len(frame) == 50
        shared.write_parquet(JOINT_RELEASE/'hybrid'/condition/'parquet'/f'{condition}.parquet', frame)
    output = defaultdict(list)
    for plan in plans:
        record = make_joint_record(plan)
        answer = record['answer']['article_id']
        rule = record['joint_answer_evidence']
        text_ids = lookup(plan['normalized_phrase'])
        image_ids = {item['article_id'] for item in record['image_candidate_articles']}
        witnesses = {item['article_id'] for item in rule['text_only_alternatives']}
        assert len(text_ids) == rule['text_candidate_count'] > 1 and len(image_ids) > 1
        assert text_ids & image_ids == {answer} and witnesses <= text_ids - image_ids and witnesses
        assert record['number_of_typos'] == record['number_of_image_techniques'] == len(record.get('typo_edits', []))
        assert hashlib.sha256(base64.b64decode(record['data'], validate=True)).hexdigest() == record['sha256']
        path = record['image']['image_path']
        benchmark.write_json(JOINT_RELEASE/path, record)
        row = benchmark.parquet_row(record)
        row.update(linked_article_count=len(image_ids), disambiguation_source='text_and_image',
                   image_candidate_articles=json.dumps(record['image_candidate_articles'], ensure_ascii=False),
                   image_reused_across_conditions=record['image_reused_across_conditions'],
                   source_shared_record_id=record['source_shared_record_id'],
                   joint_answer_evidence=json.dumps(rule, ensure_ascii=False),
                   text_candidate_count=len(text_ids))
        output[record['condition']].append(row)
        manifest.append({'source_path': plan['source']['_source_path'], 'destination_path': path,
                         'article_id': answer, 'image_id': record['image']['image_id'],
                         'sha256': record['sha256'], 'text_phrase': plan['phrase']})
    assert len({item['article_id'] for item in manifest}) == 100
    for condition, rows in output.items():
        assert len(rows) == len({row['source_image_id'] for row in rows}) == 50
        shared.write_parquet(JOINT_RELEASE/'hybrid'/condition/'parquet'/f'{condition}.parquet', pd.DataFrame(rows))
    keep_paths = {Path(record['_source_path']) for rows in records.values() for record in rows
                  if record['record_id'] not in moved}
    new_paths = {Path(item['destination_path']) for item in manifest}
    obsolete = ({Path(item['destination_path']) for item in previous} - new_paths) | {
        Path(plan['source']['_source_path']) for plan in plans
    } - keep_paths
    for path in obsolete:
        target = JOINT_RELEASE/path
        assert target.resolve().is_relative_to(JOINT_RELEASE.resolve())
        target.unlink(missing_ok=True)
    benchmark.write_json(manifest_path, manifest)
    print('Staged and verified 100 joint-only records and all four 50-row Parquets.', flush=True)


def copy_verified(source, target, replace=False):
    data = source.read_bytes()
    if target.is_file():
        if target.read_bytes() == data:
            return
        if not replace:
            raise RuntimeError(f'Existing file differs from the verified copy: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + '.jointtmp')
    temp.write_bytes(data)
    temp.replace(target)
    assert target.read_bytes() == data


def publish_release(evaluation, manifest, records):
    if not evaluation.is_dir() or not (evaluation/'explanation').is_dir():
        raise FileNotFoundError(f'Could not locate the evaluation and explanation folders under {evaluation}')
    moved = {Path(item['source_path']) for item in manifest}
    new = {Path(item['destination_path']) for item in manifest}
    archived = {Path(record['_source_path']) for rows in records.values() for record in rows}
    retained = archived - moved
    tables = {condition: Path('hybrid')/condition/'parquet'/f'{condition}.parquet'
              for condition in (*CONDITIONS, *CONDITIONS.values())}

    allowed = archived | new
    for condition in tables:
        directory = evaluation/'hybrid'/condition/'json'
        found = {path.relative_to(evaluation) for path in directory.glob('*.json')}
        if found - allowed:
            raise RuntimeError(f'Unexpected files in {directory}; review before publishing.')
    for path in sorted(archived):
        existing = evaluation/path
        if existing.is_file():
            original = shared.SHARED_RELEASE/path
            if existing.read_bytes() != original.read_bytes():
                raise RuntimeError(f'The mounted file changed after the previous release: {existing}')
        elif path in retained:
            raise FileNotFoundError(existing)
    needed = sum((JOINT_RELEASE/path).stat().st_size for path in new if not (evaluation/path).exists())
    if needed + 10_000_000 > shutil.disk_usage(evaluation).free:
        raise RuntimeError(f'Need {needed:,} bytes plus room for Parquet and guides on the mounted Drive.')
    for path in sorted(new):
        copy_verified(JOINT_RELEASE/path, evaluation/path)
    for condition in CONDITIONS.values():
        path = tables[condition]
        copy_verified(JOINT_RELEASE/path, evaluation/path, replace=True)
    for path in sorted(moved):
        assert (evaluation/path).resolve().is_relative_to(evaluation.resolve())
        (evaluation/path).unlink(missing_ok=True)
    for condition in CONDITIONS:
        path = tables[condition]
        copy_verified(JOINT_RELEASE/path, evaluation/path, replace=True)
    for condition, path in tables.items():
        table = pd.read_parquet(evaluation/path)
        present = {candidate for candidate in (evaluation/'hybrid'/condition/'json').glob('*.json')}
        assert len(table) == len(present) == 50
        assert {evaluation/value for value in table['image_path']} == present
        assert all((evaluation/value).is_file() for value in table['original_image_path'])
        print(f'{condition}: verified 50 JSONs and 50 Parquet rows on G:', flush=True)


def new_card(record):
    condition = record['condition']
    has_typos = record['number_of_typos'] > 0
    is_joint = 'joint_answer_evidence' in record
    label = ('Both inputs required' if is_joint else 'Shared image, text identifies the answer')
    label += ', two typos and two corruptions' if has_typos else ', clean inputs'
    clean = f'<p><strong>Clean query</strong> {escape(record["original_query"])}</p>' if has_typos else ''
    linked = ', '.join(escape(row['title']) for row in record['image_candidate_articles'])
    techniques = ', '.join(escape(item['name'].replace('_', ' ')) for item in record['applied_transformations'])
    transforms = f'<p><strong>Image techniques</strong> {techniques}</p>' if techniques else ''
    proof = ''
    if is_joint:
        details = record['joint_answer_evidence']
        alternatives = ', '.join(escape(row['title']) for row in details['text_only_alternatives'])
        proof = f'<p><strong>Other text matches</strong> {alternatives}</p>'
    return (f'<article><h2>{label}</h2><p class="meta"><code>{condition}</code> · 50 records</p>'
            f'<p class="query">{escape(record["query"])}</p>{clean}'
            f'<p><strong>Intended answer</strong> {escape(record["answer"]["title"])}</p>'
            f'<figure><img src="data:image/jpeg;base64,{shared.thumbnail(record)}" alt="Shared evaluation image"></figure>'
            f'{transforms}<details><summary>Candidate articles</summary><p><strong>Articles sharing the image</strong> {linked}</p>'
            f'{proof}</details></article>')


def update_docs(evaluation):
    title = '## Shared-image conditions'
    summary = f'''{title}

The four shared-image conditions have 50 records each. The two `uncertain_*` conditions contain the retained questions that are intended to identify an article from text alone. The two `uncertain_both_*` conditions use the other 100 image records, with new questions that require the combination of both inputs under the benchmark's relevance rule.

| Condition | Records | Text input | Image input |
| --- | ---: | --- | --- |
| `uncertain_normal` | 50 | Clean, identifies one intended article | Unaltered shared image |
| `uncertain_typo_corruption` | 50 | Two typo edits, identifies one intended article | Shared image, two corruptions |
| `uncertain_both_normal` | 50 | Clean, phrase matches several articles | Unaltered shared image |
| `uncertain_both_typo_corruption` | 50 | Two typo edits, clean phrase matches several articles | Shared image, two corruptions |

For `uncertain_both_*`, at least two corpus articles match the clean text clue and at least two articles are linked to the source image. Exactly one article appears in both sets. The split preserves the original 200 distinct target articles, image bytes, and corruption settings. This verifies ambiguity under the stated dataset rules. Single-modality model accuracy requires a separate baseline test.
'''
    schema = f'''{title}

All four conditions retain image provenance and the source image's linked-article list. A joint-only record also stores its original record ID as `source_shared_record_id` and sets `disambiguation_source` to `text_and_image`. `joint_answer_evidence` contains the exact phrase-matching rule, the clean phrase, the number of corpus articles it matched, example text-only alternatives with excerpts, the image candidate count, and the sole article ID in the intersection. The result is a reproducible candidate-set check. The original clean query and its deterministic typo edits are stored together in noisy records. The input image stays embedded in its JSON.
'''
    samples = []
    for condition in (*CONDITIONS, *CONDITIONS.values()):
        sample_path = next(iter(sorted((JOINT_RELEASE/'hybrid'/condition/'json').glob('*.json'))))
        samples.append(shared.load_json(sample_path))
    cards = '\n'.join(new_card(record) for record in samples)
    for docs in (ROOT, evaluation/'explanation'):
        local = docs == ROOT
        route = 'joint_evaluation/hybrid' if local else 'hybrid'
        paths = f'Find the four conditions under `{route}/`. Each has a `json/` folder and its own file under `parquet/`. Each JSON combines the record and base64 image.\n'
        parquet = schema + '\nIn Parquet, `joint_answer_evidence` is a JSON string and `text_candidate_count` is an integer. `image_path` leads to the corresponding merged JSON.\n'
        for name, section in {'README.md': summary, 'FILE_LOCATIONS.md': summary + '\n' + paths,
                              'JSON_RECORDS.md': schema, 'PARQUET_COLUMNS.md': parquet}.items():
            path = docs/name
            previous = path.read_text(encoding='utf-8')
            content = re.split(r'\n## (?:Shared-image extension|Shared-image conditions)\n', previous, maxsplit=1)[0].rstrip()
            shared.write_text(path, content + '\n\n' + section)
        preview = docs/'Preview.html'
        page = preview.read_text(encoding='utf-8')
        page = re.sub(r'<article><h2>(?:Shared image,|Both inputs required,).*?</article>\s*', '', page, flags=re.S)
        page = re.sub(r'each of the (?:ten|twelve|fourteen) conditions', 'each of the fourteen conditions', page)
        page = page.replace('</main>', cards + '\n</main>', 1)
        assert page.count('<article>') == 14
        shared.write_text(preview, page)
    copy_verified(benchmark.ROOT/'requirements.md', evaluation/'explanation'/'requirements.md', replace=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, help='Publish the verified split to a mounted evaluation folder.')
    args = parser.parse_args()
    articles = pd.read_parquet(benchmark.DATASET_ROOT / 'usable_articles.parquet')
    article_rows = {row['article_id']: row for row in articles.to_dict(orient='records')}
    index = shared.lookup_index(articles)
    lookup = build_text_lookup(index)
    records = load_previous_release()
    plans = choose_moves(records, article_rows, lookup, initial_queries(records))
    stage_release(plans, records, lookup)
    if args.evaluation:
        manifest = shared.load_json(JOINT_STAGE/'manifest.json')
        publish_release(args.evaluation, manifest, records)
        update_docs(args.evaluation)


if __name__ == '__main__':
    main()
