import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval_common.pal_runner import run
from mbpp import MBPP


if __name__ == '__main__':
    run(MBPP, accepts_language=False)
