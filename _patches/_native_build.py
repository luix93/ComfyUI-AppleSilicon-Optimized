"""Keep native binaries specific to one PyTorch runtime and source tree."""

import hashlib
import os

import torch


def build_root():
    # Ninja records absolute input paths. Separate checkouts using the same
    # environment would otherwise invalidate each other's object files.
    identity = (f"{torch.__version__}:{torch.version.git_version}:"
                f"{os.path.realpath(torch.__file__)}:{os.path.realpath(__file__)}")
    suffix = hashlib.sha256(identity.encode()).hexdigest()[:16]
    return os.path.join("/tmp/asfp8_build", suffix)
