import json
import pytest
from ads_nav.context_recovery import conservative_repair


def context(groups, active=None):
    return {'active_group':active,'interaction_type':'independent_people','people_count':2,
            'interactions':groups,'caption':'Two people.','explanation':'Association is unclear.'}


def test_unknown_type_not_reinterpreted_as_group():
    value,notes=conservative_repair(json.dumps(context([{'type':'unknown','participants':[1,2],'uncertain':True}])),{'Agent1':1,'Agent2':1})
    assert value['interactions']==[]
    assert value['active_group'] is None
    assert notes


def test_numeric_ids_are_not_guessed():
    value,_=conservative_repair(json.dumps(context([{'type':'conversation','participants':[1,2],'uncertain':False}],True)),{'Agent1':1,'Agent2':1})
    assert value['interactions'][0]=={'type':'conversation','participants':[],'uncertain':True}


def test_single_person_association_abstains_but_annotated_group_can_resolve():
    raw=json.dumps(context([{'type':'photography','participants':['Agent1'],'uncertain':False}],True))
    assert conservative_repair(raw,{'Agent1':1})[0]['interactions'][0]['uncertain'] is True
    assert conservative_repair(raw,{'Agent1':3})[0]['interactions'][0]['uncertain'] is False


def test_malformed_json_stays_failed():
    with pytest.raises(ValueError):
        conservative_repair('{"active_group":',{'Agent1':1})


def test_noninteraction_group_not_counted_as_relationship():
    raw=json.dumps(context([{'type':'independent_people','participants':['Agent1'],'uncertain':False}],False))
    assert conservative_repair(raw,{'Agent1':1})[0]['interactions']==[]


def test_conflicting_scene_does_not_keep_resolved_group():
    raw=json.dumps(context([{'type':'conversation','participants':['Agent1','Agent2'],'uncertain':False}],False))
    value,_=conservative_repair(raw,{'Agent1':1,'Agent2':1})
    assert value['active_group'] is None
    assert value['interactions'][0]['participants']==[]


def test_recovery_preserves_sources_and_writes_pending(tmp_path):
    from pathlib import Path
    from ads_nav.context_recovery import recover
    from ads_nav.study import read_jsonl, write_jsonl, write_json, digest, file_digest
    source=read_jsonl(Path(__file__).parents[1]/'examples/scenes.jsonl')[0]
    source['image']='image.jpg'
    (tmp_path/'image.jpg').write_bytes(b'fixture')
    scenes=tmp_path/'scenes.jsonl'
    write_jsonl(scenes,[source])
    identity={'input_sha256':file_digest(scenes)}
    write_jsonl(tmp_path/'cache.jsonl',[{'identity':digest(identity)}])
    raw=json.dumps(context([{'type':'unknown','participants':[1],'uncertain':True}]))
    write_json(tmp_path/'manifest.json',{**identity,'errors':[{'sample_id':source['sample_id'],'raw_response':raw}],'valid_contexts':0})
    output=tmp_path/'recovered.jsonl'
    recover(scenes,tmp_path/'cache.jsonl',tmp_path/'manifest.json',output)
    assert read_jsonl(output)[0]['context_source']=='vlm_annotation_assisted_schema_repair'
    assert read_jsonl(tmp_path/'recovered.pending.jsonl')==[]
    assert read_jsonl(scenes)[0]==source
