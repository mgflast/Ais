# Installation

## Installing Ais

Ais works on Windows, Linux and macOS (see [macOS](#macos-apple-silicon) below). To ensure Ais's requirements do not clash with other packages, we recommend creating a separate environment to install Ais in. Using anaconda prompt, for example, run:

```
conda create --name ais
conda activate ais
conda install python==3.10
conda install pip
pip install git+https://github.com/mgflast/Ais
```

Run Ais with either of these commands:

```
ais
ais-cryoet
```

## CUDA & TensorFlow

To enable processing on the GPU, TensorFlow must be set up to use CUDA. This can be a bit of a pain, as only particular combinations of versions of TensorFlow, CUDA, cuDNN, and protobuf (a Python package) tend to work. When installing Ais via pip, the versioning should be handled, but CUDA must still be manually installed. For instructions, see:

- [Installing CUDA](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html)
- [Installing cuDNN](https://docs.nvidia.com/deeplearning/cudnn/install-guide/index.html)

Ais supports TensorFlow 2.8.2 to 2.21. The simplest setup is TensorFlow 2.21 (Python 3.10 to 3.13), which ships its own CUDA and cuDNN libraries, so that only the NVIDIA driver needs to be installed:

```
pip install "tensorflow[and-cuda]==2.21.*"
pip install ais-cryoet
```

On native Windows, TensorFlow 2.10 is the last version with GPU support.

TensorFlow 2.16 and later come with Keras 3. Ais saves models in the Keras 2 format there too, so a model trained with any supported TensorFlow loads in every Ais version, including 1.2.40 and earlier. The exception is a custom architecture with layers or settings outside those of the built-in architectures: it is saved in the Keras 3 format, with a warning, and needs `ais convert model.scnm [converted.scnm]` in an environment with Keras 2 (TensorFlow 2.15 or older, or a newer TensorFlow with the matching tf-keras installed, e.g. `pip install "tf-keras==2.21.*"`, and the environment variable `TF_USE_LEGACY_KERAS=1`) before an older Ais can read it.

When running Ais from within an IDE some paths may need to be manually specified. In PyCharm, add the path to the zlib `.dll` to the run configuration environment variables as follows to enable TensorFlow using the GPU:

```
LIBRARY_PATH=C:\Program Files\zlib123dllx64\dll_x64
```

## macOS (Apple Silicon)

Using Ais on macOS requires an Apple Silicon mac (M1 or later) running macOS 12 or later, and Python 3.9 to 3.11 (TensorFlow has no macOS wheels for Python 3.12 or later). Metal GPU packages (`tensorflow-macos`, `tensorflow-metal`) are installed automatically.

To check that TensorFlow sees the GPU:

```sh
python -c "import tensorflow as tf; print(tf.config.list_physical_devices())"
```

### Differences on macOS

- `ais segment -gpu` is optional, as the single Metal GPU is used.
- `--xla` is ignored with a warning. `ais train` skips `MirroredStrategy`, so multi-GPU options have no effect.
- `CMD` works as `CTRL` (e.g. `CMD` + `S` to save), and `OPTION` + `left mouse button` can be used in place of the middle mouse button, which most Macs lack.
- Image filters and the 3D overlay ray trace run as fragment shaders, as macOS OpenGL stops at version 4.1. Results are intended to match the compute-shader versions used on Windows and Linux, but images may not be pixel-identical.
