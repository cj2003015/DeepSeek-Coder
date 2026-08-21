import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval_common.pal_runner import run_pal_eval
from humaneval import HumanEval


if __name__ == '__main__':
    run_pal_eval(HumanEval, accepts_language=True)
