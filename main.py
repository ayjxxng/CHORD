"""Entry point.

    python main.py [args...]              # downstream training
    python main.py --pretrain [args...]   # masked latent prediction pretraining

All remaining flags are forwarded to the selected script; see
``python main.py --help`` and ``python main.py --pretrain --help``.
"""

import os
import sys

# Avoid creating bytecode files beside the source tree.
sys.dont_write_bytecode = True

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    if "--pretrain" in sys.argv:
        sys.argv.remove("--pretrain")
        from chord.pretrain import main as run
    else:
        from chord.train import main as run
    run()


if __name__ == "__main__":
    main()
