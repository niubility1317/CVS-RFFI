"""Independent scoring of packet-local candidate routing."""
import sys
from pathlib import Path
import e112_score as score

if __name__=="__main__":
    score.NAMES=["raw","matched","joint","adaptive"]
    score.score(Path(sys.argv[1]),Path(sys.argv[2]))
