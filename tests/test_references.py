"""Reference separation, missing labels, and dataset leakage regression checks."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from ads_nav.references import dataset_reference, evaluate_reference_set, export_references
from ads_nav.study import write_jsonl


def scene(*states):
    return SimpleNamespace(agents=[SimpleNamespace(agent_id=f'Agent{i}', engagement=s, people_count=1)
                                   for i, s in enumerate(states)])


def decision():
    return {'sample_id': 'one', 'method': 'strict', 'choice': 'straight',
        'context': {'active_group': False, 'interaction_type': 'independent_people',
                    'people_count': 2, 'interactions': [], 'caption': 'Two people.', 'explanation': 'Pass safely.'},
        'eligible_candidates': ['straight', 'bypass_right'], 'wait_reason': None,
        'selected_violation_ids': [], 'requirements': [],
        'scores': [{'path': 'straight', 'route_effort': 1}, {'path': 'bypass_right', 'route_effort': 1.25}]}


def test_dataset_never_invents_route_or_pair_labels():
    ref = dataset_reference({'Interaction_Type': 'Unmapped category', 'Robot': {'Action': {'Basic': 'Turn Left'}}},
                            scene('Conversing', 'Conversing'), 'one', 0, {})
    assert ref['interaction_exists'] is True
    assert ref['interaction_type'] is None
    assert ref['groups'] is None and ref['requirements'] is None
    assert ref['acceptable_routes'] == {} and ref['people_count'] is None
    assert ref['action_class'] == 'bypass'


def test_unknown_engagement_not_negative():
    ref = dataset_reference({}, scene('Unclear'), 'one', 0, {})
    assert ref['interaction_exists'] is None
    assert dataset_reference({}, scene(), 'one', 0, {})['interaction_exists'] is None


def test_explicit_type_mapping_and_original_text():
    ref = dataset_reference({'Interaction_Type': 'Talking', 'Description': {'Perception': 'Two people.',
                              'Chain of Thought Reasoning': 'Avoid interruption.'}},
                            scene('Conversing'), 'one', 3, {'Talking': 'conversation'})
    assert ref['interaction_type'] == 'conversation'
    assert ref['source']['original_interaction_type'] == 'Talking'
    assert ref['caption_references'] == ['Two people.']
    assert ref['explanation_references'] == ['Avoid interruption.']


def test_dataset_and_manual_metrics_keep_different_meanings(tmp_path):
    decisions = tmp_path / 'decisions.jsonl'
    write_jsonl(decisions, [decision()])
    dataset = dataset_reference({'Robot': {'Action': {'Basic': 'Turn Left'}}},
                                scene('Not Engaging'), 'one', 0, {})
    for source, ref in [('dataset', dataset), ('manual', {'sample_id': 'one', 'provenance': 'manual',
            'annotator_id': 'author', 'acceptable_routes': {'straight': True, 'bypass_right': True},
            'interaction_exists': True})]:
        labels, output = tmp_path / f'{source}.jsonl', tmp_path / f'{source}.json'
        write_jsonl(labels, [ref])
        evaluate_reference_set(decisions, labels, output)
        report = json.loads(output.read_text())
        metrics = report['methods']['strict']['metrics']
        if source == 'dataset':
            assert metrics['action_class_agreement_proxy']['value'] == 0
            assert 'selected_acceptability' not in metrics
            assert metrics['existence_accuracy']['value'] == 1
        else:
            assert metrics['selected_acceptability']['value'] == 1
            assert metrics['existence_accuracy']['value'] == 0
        assert report['reference_provenance'] == [source]


def test_dataset_cannot_claim_route_acceptability(tmp_path):
    labels, decisions = tmp_path / 'labels.jsonl', tmp_path / 'decisions.jsonl'
    write_jsonl(labels, [{'sample_id': 'one', 'provenance': 'dataset', 'annotator_id': 'SNEI',
                          'acceptable_routes': {'straight': True}}])
    write_jsonl(decisions, [decision()])
    with pytest.raises(ValueError, match='does not establish'):
        evaluate_reference_set(decisions, labels, tmp_path / 'out.json')


def test_export_duplicate_policy_and_filtering(tmp_path, monkeypatch):
    import ads_nav.references as module
    original = {'Agents': {}, 'Interaction_Type': 'Talking'}
    records = [(0, json.dumps(original), b'one'), (1, json.dumps(original), b'one'),
               (2, json.dumps(original), b'conflict'), (3, json.dumps({'Agents': {}}), b'conflict')]
    monkeypatch.setattr(module, 'iter_snei_records', lambda _: iter(records))
    parquet = tmp_path / 'source.parquet'
    parquet.write_bytes(b'fixture')
    export_references(parquet, tmp_path / 'refs')
    rows = module.read_jsonl(tmp_path / 'refs/references.dataset.jsonl')
    assert len(rows) == 1
    assert len(module.read_jsonl(tmp_path / 'refs/references.original.jsonl')) == 1
    selected = tmp_path / 'scenes.jsonl'
    write_jsonl(selected, [{'sample_id': 'missing'}])
    with pytest.raises(ValueError, match='unambiguous'):
        export_references(parquet, tmp_path / 'bad', selected)


def test_singleton_source_fields_are_normalized():
    ref = dataset_reference({'Interaction_Type': ['Talking'], 'Robot': {'Action': {'Basic': ['Stop']}},
                              'Description': {'Perception': ['Two people.']}},
                            scene(), 'one', 0, {'Talking': 'conversation'})
    assert ref['interaction_type'] == 'conversation'
    assert ref['action_class'] == 'wait'
    assert ref['caption_references'] == ['Two people.']


def test_cli_both_sources_emit_separate_reports(tmp_path, monkeypatch):
    import sys
    from ads_nav.references import main
    decisions, dataset, manual = (tmp_path / n for n in ('decisions.jsonl', 'dataset.jsonl', 'manual.jsonl'))
    write_jsonl(decisions, [decision()])
    write_jsonl(dataset, [dataset_reference({}, scene('Not Engaging'), 'one', 0, {})])
    write_jsonl(manual, [{'sample_id': 'one', 'provenance': 'manual', 'annotator_id': 'author',
                         'interaction_exists': True}])
    output = tmp_path / 'reports'
    monkeypatch.setattr(sys, 'argv', ['references', 'evaluate', '--decisions', str(decisions),
        '--dataset-labels', str(dataset), '--manual-labels', str(manual), '--output', str(output)])
    main()
    assert json.loads((output / 'metrics.dataset.json').read_text())['methods']['strict']['metrics']['existence_accuracy']['value'] == 1
    assert json.loads((output / 'metrics.manual.json').read_text())['methods']['strict']['metrics']['existence_accuracy']['value'] == 0
    assert (output / 'sources.json').exists()
