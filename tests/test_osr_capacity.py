from experiments.osr.capacity import outstanding


def test_only_confirmed_finished_worker_can_release_its_unrealized_reservation(tmp_path):
    job = dict(pid=98,peak_mib=4096)
    f = tmp_path/'98/stat'
    f.parent.mkdir()
    assert outstanding(job,'gpu',{},tmp_path)==4096
    for state in ['R','S','T','D','I']:
        f.write_text(f'98 (python ) worker) {state} 18')
        assert outstanding(job,'gpu',{},tmp_path)==4096
        assert outstanding(job,'gpu',{('gpu',98):1024},tmp_path)==3072
    f.write_text('98 (python ) worker) Z 18')
    assert outstanding(job,'gpu',{},tmp_path)==0
    assert outstanding(job,'gpu',{('gpu',98):1024},tmp_path)==3072
    for status in ['STARTING','RESERVED']:
        assert outstanding(dict(job,status=status),'gpu',{},tmp_path)==4096
    assert outstanding(dict(job,pid=None),'gpu',{},tmp_path)==4096
