"""Five-pass PAMF on every frozen received-frame action model, same source draw policy."""
import sys

import cross_replay_run as cross
from cross_replay_run import LOCAL_RUN as RUN, LOCAL_REPLAY_ARMS as ARMS, LOCAL_STREAMS as STREAMS, stream


if __name__=="__main__":
    cross.policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        cross.st.joint.N5_RUN=cross.st.WISIG_PARENT
    cross.run(*sys.argv[1:],local=True)
