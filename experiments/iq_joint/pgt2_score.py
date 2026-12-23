"""Truth-side scoring starts only after all three readers and seven views freeze."""
import sys
import pgt2_paper as plan
import pagr_ablate_score as score

if __name__=="__main__":
    side,group=sys.argv[1:]
    if group=="summary":
        score.finish(side,plan)
    elif group in plan.GROUPS[side]:
        score.evaluate(side,group,plan)
    else:
        raise ValueError("Outside PGT2 evaluation")
