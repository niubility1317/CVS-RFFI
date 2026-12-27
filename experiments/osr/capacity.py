"""Read-only accounting for a single N607 reservation while holding the shared GPU lock."""
from pathlib import Path


def outstanding(job,uid,apps,proc=Path('/proc')):
    pid = job.get('pid')
    resident = apps.get((uid,pid),0)
    if job.get('status','RUNNING')=='RUNNING' and pid and (uid,pid) not in apps:
        # A stopped dispatcher may not have reaped its finished workers.
        # A queued, stopped or unobservable process retains the entire reservation.
        try:
            fields = (proc/str(pid)/'stat').read_bytes().rpartition(b') ')[2].split()
        except (FileNotFoundError,PermissionError):
            fields = []
        if fields[:1]==[b'Z']:
            return 0
    return max(0,job['peak_mib']-resident)
