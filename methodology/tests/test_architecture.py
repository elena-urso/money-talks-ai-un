"""Phases 01-02: screening vocabulary, lossless segmentation and run freezing. No model is involved."""
import csv
import json
from pathlib import Path
import shutil

import pytest
import yaml

from ffs.core import FFSValidationError, Project
from ffs.preprocess import compile_matchers, load_patterns, make_spacy_segmenter, match_full_speech, mark_segments, preprocess, segment_candidate

ROOT = Path(__file__).resolve().parents[1]


def test_fixed_100_expression_inventory_and_word_boundaries():
    patterns = compile_matchers(load_patterns(ROOT / 'data/screening_expressions.csv'), False)
    sentence = 'Foreign aid is crucial. AI can be dangerous. Artificial intelligence matters.'
    spans = match_full_speech(sentence, patterns)
    assert any(s['expression'] == 'AI' for s in spans)
    assert all(s['matched_text'].casefold() != 'ai' or sentence[s['start_offset']:s['end_offset']] == 'AI' for s in spans)
    assert all(sentence[s['start_offset']:s['end_offset']] == s['matched_text'] for s in spans)
    assert all(not (s['matched_text'].casefold() == 'ai' and sentence[s['start_offset']-1:s['end_offset']].casefold() == 'aid') for s in spans)


def test_segmentation_is_lossless_and_independent_of_keywords():
    nlp = make_spacy_segmenter()
    text = 'We consider peace first.  Artificial intelligence is important! This follows.\n\nAnd the final sentence remains.'
    a = segment_candidate(text, 'S999', 8, nlp)
    b = segment_candidate(text, 'S999', 8, nlp)
    assert a == b
    assert ''.join(x['text'] for x in a) == text
    assert a[0]['start_offset'] == 0 and a[-1]['end_offset'] == len(text)
    patterns = compile_matchers(load_patterns(ROOT / 'data/screening_expressions.csv'), False)
    marked, _ = mark_segments(a, match_full_speech(text, patterns))
    assert any(s['keyword_match'] == 'YES' for s in marked)
    assert any(s['keyword_match'] == 'NO' for s in marked)


def test_cross_boundary_keyword_marks_both_without_moving_boundaries():
    segs = [dict(segment_id='S1-001', start_offset=0, end_offset=8),
            dict(segment_id='S1-002', start_offset=8, end_offset=17)]
    spans = [dict(expression_id='K001', start_offset=7, end_offset=11)]
    a, crossing = mark_segments(segs, spans)
    assert [x['keyword_match'] for x in a] == ['YES', 'YES']
    assert crossing[0]['segments_intersected'] == ['S1-001', 'S1-002']
    assert a[0]['end_offset'] == 8


def synthetic_project(tmp_path, count=2):
    for folder in ['data', 'prompts', 'ffs']:
        shutil.copytree(ROOT / folder, tmp_path / folder)
    shutil.copy2(ROOT / 'requirements.txt', tmp_path / 'requirements.txt')
    config = yaml.safe_load((ROOT / 'research_config.yaml').read_text())
    config['input']['expected_rows'] = count
    config['outputs']['root'] = 'runs'
    with (tmp_path/'data'/'discorsi_2025.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['speech_id','date','speaker','text'])
        writer.writeheader()
        for i in range(count):
            writer.writerow({'speech_id':f'S{i+1:03d}', 'date':'', 'speaker':'',
                             'text': 'The speaker is concerned about artificial intelligence. ' +
                                     'We discuss its consequences for our country. ' * 10 + f' Unique source {i}.'})
    (tmp_path/'research_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    return Project(tmp_path / 'research_config.yaml')


def test_phases_01_02_freeze_and_segment_a_synthetic_corpus(tmp_path):
    p = synthetic_project(tmp_path)
    manifest = p.freeze()
    assert manifest['run_id'] == p.run_id
    assert set(manifest['implementation_hashes']) == {'ffs/core.py', 'ffs/preprocess.py', 'ffs/qwen.py',
                                                       'requirements.txt'}
    report = preprocess(p)
    assert report['source_total'] == 2 and report['candidates'] == 2 and report['no_llm_calls']
    segments = json.loads((p.out / '02' / 'candidate_segments.json').read_text())
    master = {m['speech_id']: m for m in json.loads((p.out / '02' / 'master_speeches.json').read_text())}
    for sid in ('S001', 'S002'):
        assert ''.join(s['text'] for s in segments if s['speech_id'] == sid) == master[sid]['original_text']
    # Re-running is idempotent: frozen artifacts are written once and must be identical.
    assert Project(tmp_path / 'research_config.yaml').freeze() == manifest
    assert preprocess(p) == report


def test_duplicate_source_text_flags_all_duplicate_rows(tmp_path):
    p = synthetic_project(tmp_path)
    csv_path = p.csv_path
    records = list(csv.DictReader(csv_path.open(encoding='utf-8',newline='')))
    records[1]['text'] = records[0]['text']
    with csv_path.open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    p = Project(tmp_path/'research_config.yaml')
    report = preprocess(p)
    assert report['candidates'] == 0
    assert len(report['input_errors']) == 2
    assert all('duplicate_speech_text' in r['reasons'] for r in report['input_errors'])
