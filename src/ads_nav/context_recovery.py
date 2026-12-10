"""Recover saved context responses without guessing participant associations."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from ads_nav.study import read_jsonl, write_jsonl, write_json, file_digest, digest, scene_from_dict, validate_context
from ads_nav.vision import parse_structured_response


def conservative_repair(raw, roster):
    notes = []
    stripped = raw.strip()
    if stripped.startswith('```') and stripped.endswith('```'):
        stripped = '\n'.join(stripped.splitlines()[1:-1])
        notes.append('Removed enclosing Markdown fence')
    value = json.loads(stripped)
    groups = value.get('interactions')
    if not isinstance(groups, list):
        raise ValueError('Cannot repair missing interaction array')
    kept = []
    for group in groups:
        if not isinstance(group, dict) or set(group) != {'type', 'participants', 'uncertain'}:
            raise ValueError('Cannot repair malformed group fields')
        if group['type'] not in {'conversation', 'photography', 'group_activity'}:
            notes.append('Discarded unsupported group type; no substitute relationship inferred')
            continue
        ids = group['participants']
        if not isinstance(ids, list) or type(group['uncertain']) is not bool:
            raise ValueError('Cannot repair malformed participant array or uncertainty')
        invalid = any(not isinstance(i, str) for i in ids)
        if not invalid:
            invalid = len(ids) != len(set(ids)) or not set(ids) <= set(roster)
        if invalid or (not group['uncertain'] and sum(roster.get(i, 0) for i in ids) < 2):
            group = {**group, 'participants': [], 'uncertain': True}
            notes.append('Abstained on invalid or insufficient participant association')
        elif not ids and not group['uncertain']:
            group = {**group, 'uncertain': True}
            notes.append('Marked empty association uncertain')
        kept.append(group)
    if value.get('active_group') is False and kept:
        kept = [{**g, 'participants': [], 'uncertain': True} for g in kept]
        value['active_group'] = None
        notes.append('Conflicting scene and group assertions marked unresolved')
    value['interactions'] = kept
    return parse_structured_response(json.dumps(value), set(roster)), notes


def recover(scenes_path, cache_path, manifest_path, output, resolved=None):
    scenes = read_jsonl(scenes_path)
    cache_rows = read_jsonl(cache_path)
    if not cache_rows or 'identity' not in cache_rows[0]:
        raise ValueError('Expected inference cache identity header')
    cache = {r['sample_id']: r for r in cache_rows[1:]}
    if len(cache) != len(cache_rows) - 1:
        raise ValueError('Duplicate cache IDs')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('input_sha256') != file_digest(scenes_path):
        raise ValueError('Scene input differs from original inference manifest')
    identity = {k:v for k,v in manifest.items() if k not in {'errors', 'valid_contexts'}}
    if cache_rows[0]['identity'] != digest(identity):
        raise ValueError('Cache and manifest identities differ')
    errors = {r['sample_id']: r for r in manifest['errors']}
    patches = {r['sample_id']: r for r in read_jsonl(resolved)} if resolved else {}
    scene_ids = {r['sample_id'] for r in scenes}
    if len(scene_ids) != len(scenes) or not set(patches) <= scene_ids:
        raise ValueError('Duplicate scene IDs or unknown replacement IDs')
    if not set(cache) <= scene_ids:
        raise ValueError('Cache contains unknown scene IDs')
    rows, pending, logs = [], [], []
    counts = Counter()
    for source in scenes:
        row = dict(source)
        scene = scene_from_dict(row['scene'])
        image = (scenes_path.parent / row['image']).resolve()
        row['image'] = str(image)
        identifier = row['sample_id']
        cached = cache.get(identifier)
        if cached and cached['image_sha256'] != hashlib.sha256(image.read_bytes()).hexdigest():
            raise ValueError(f'Image changed for {identifier}')
        try:
            if identifier in patches:
                patch = patches[identifier]
                if patch['scene'] != source['scene'] or Path(patch['image']).resolve() != image:
                    raise ValueError('Replacement scene or image identity mismatch')
                if patch.get('context_source') == 'unresolved':
                    raise ValueError('Replacement context still unresolved')
                validate_context(patch, scene)
                row.update({k:v for k,v in patch.items() if k not in {'scene', 'image'}})
                counts['replacement_inference'] += 1
            elif cached:
                row['context'] = cached['context']
                row['context_source'] = 'vlm_annotation_assisted'
                validate_context(row, scene)
                for key in ('personalization', 'personalization_error', 'personalization_error_kind', 'personalization_latency_s', 'qa_answers'):
                    if key in cached:
                        row[key] = cached[key]
                counts['original_cached'] += 1
            else:
                if source.get('instruction') or source.get('questions'):
                    raise ValueError('Instruction or QA trials require complete inference')
                raw = errors.get(identifier, {}).get('raw_response')
                if not isinstance(raw, str):
                    raise ValueError('No saved raw response')
                context, notes = conservative_repair(raw, {a.agent_id:a.people_count for a in scene.agents})
                row['context'] = context
                row['context_source'] = 'vlm_annotation_assisted_schema_repair'
                row['context_recovery'] = {'policy':'abstain-not-associate/1', 'notes':notes,
                    'raw_response_sha256':hashlib.sha256(raw.encode()).hexdigest()}
                validate_context(row, scene)
                logs.append({'sample_id':identifier, **row['context_recovery']})
                counts['recovered_with_abstention_policy'] += 1
        except (ValueError, KeyError, TypeError) as error:
            row['context_source'] = 'unresolved'
            pending.append({**source, 'image': str(image)})
            logs.append({'sample_id':identifier, 'error':str(error)})
            counts['pending'] += 1
        rows.append(row)
    write_jsonl(output, rows)
    pending_path = output.with_suffix('.pending.jsonl')
    write_jsonl(pending_path, pending)
    write_json(output.with_suffix('.recovery.json'), {'policy':'abstain-not-associate/1',
        'counts':dict(counts), 'records':logs, 'source_sha256':file_digest(scenes_path),
        'cache_sha256':file_digest(cache_path), 'manifest_sha256':file_digest(manifest_path),
        'warning':'Schema recovery with abstention is a separate experimental condition. It does not validate social facts.'})
    print(json.dumps(dict(counts)))
    print('Pending scenes:', pending_path)
    if pending:
        print('Run inference on pending scenes and recover again with --resolved. Do not run planning yet.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resolved',type=Path)
    a=p.parse_args()
    recover(a.scenes,a.cache,a.manifest,a.output,a.resolved)


if __name__ == '__main__':
    main()
