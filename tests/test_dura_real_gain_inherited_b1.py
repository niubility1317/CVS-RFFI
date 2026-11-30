from experiments.pamf_lora_main.dura_real_gain_inherited_b1 import load_benchmark_sources


def test_archived_baseline_binds_before_source_runtime():
    order=[]
    def baseline(project):
        assert order==[]
        order.append('baseline')
        return 'fixed-dura'
    def source(project,frozen):
        assert order==['baseline']
        order.append('source')
        return 'source-iq','ids','r17'
    assert load_benchmark_sources('project',{},baseline,source)==('fixed-dura','source-iq','ids','r17')
    assert order==['baseline','source']
