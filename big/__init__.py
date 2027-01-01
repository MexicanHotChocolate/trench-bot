"""The big pretrained model (big/README.md)."""

import os
import sys
import sysconfig
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "data" / "hf"))  # the 3.4 GB stay in this folder, like everything else
os.environ.setdefault("USE_HUB_KERNELS", "0")  # transformers would download ready-made programs for the graphics card while it trains. It works without them
if sys.platform == "win32" and sys.prefix != sys.base_prefix:
    # PyTorch also takes files from the Python of your Windows user. Old ones from Intel in there hide the graphics card, so it only gets to see .venv
    sysconfig.get_config_vars()["userbase"] = sys.prefix
