'''
platform & accelerator helpers (macOS/Metal vs CUDA)
'''

import sys


IS_MACOS: bool = sys.platform == 'darwin'


def multi_gpu_supported() -> bool:
    return not IS_MACOS     # macOS has 1 GPU so can't use tf.distribute.MirroredStrategy


def xla_supported(xla: bool | None) -> bool:
    if xla and IS_MACOS:    # jit_compule is unreliable on Metal so warn and disable
        print('warning: XLA is not supported on macOS (Metal), continuing without it')
        return False
    return bool(xla)        # if on Windows/Linux, return value of xla
