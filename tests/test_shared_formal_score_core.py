import numpy as np

from experiments.pamf_lora_main.shared_formal_score_core import summarize


def test_six_scene_and_same_packet_repair_damage():
    labels = np.array([0, 1, 0, 1])
    rx = np.array(['a', 'a', 'b', 'b'])
    day = np.array(['d1', 'd1', 'd2', 'd2'])
    predictions = np.tile(labels, (7, 5, 1)).astype(np.int16)
    predictions[:, 0, 0] = 1
    predictions[1:, 4, 1] = 0
    result = summarize(predictions, labels, rx, day, ('direct','r17','real','dura','fusion'), draws=20, seed=42)
    direct = result['overall']['paired']['direct']
    assert direct['clean']['repaired'] == 1 and direct['clean']['harmed'] == 0
    assert direct['practical_high']['repaired'] == 1 and direct['practical_high']['harmed'] == 1
    assert direct['six_scene']['repaired'] == 6 and direct['six_scene']['harmed'] == 6
    assert result['overall']['readouts']['fusion']['six_scene_accuracy_percent'] == 75.0
    assert result['overall']['paired_ci95_pp']['direct']['practical_high'][0] <= 0
    assert result['overall']['paired_ci95_pp']['direct']['practical_high'][1] >= 0
    assert set(result['by_receiver']) == {'a','b'}
    assert set(result['by_day']) == {'d1','d2'}


def test_acceptance_requires_each_metric_to_match_highest_available_control():
    from experiments.pamf_lora_main.shared_jointfailure_formal_score import verdict
    modes = ('direct','r17','real','dura','fusion')
    def row(six, low, clean):
        return {'six_scene_accuracy_percent':six, 'practical_low_urban':{'accuracy_percent':low},
                'clean':{'accuracy_percent':clean}}
    readings = {'direct':row(70,50,90), 'r17':row(75,60,92), 'real':row(80,55,94),
                'dura':row(78,61,93), 'fusion':row(80,60,94)}
    result = verdict({'overall':{'readouts':readings}}, modes)
    assert not result['meets_available_controls']
    assert result['metrics']['six_scene']['meets']
    assert not result['metrics']['practical_low_urban']['meets']
    assert result['metrics']['clean']['meets']
