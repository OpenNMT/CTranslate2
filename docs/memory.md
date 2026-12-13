# Memory management

## From Python

To release the resources used by model instances, you can simply delete the object, e.g.:

```python
del translator
```

In some cases, you might want to temporarily unload the model and load it back later. The [`Translator`](python/ctranslate2.Translator.rst) object provides the methods `unload_model` and `load_model` for this purpose. The model can be either fully unloaded or moved to the CPU memory.

## Host memory after GPU model loading on Linux

CTranslate2 uses temporary CPU buffers to load and convert weights before moving
them to the GPU. On Linux with glibc, freed buffers can leave pages resident in
the process. Host memory usage can therefore stay high after a full unload or
grow across repeated loads, especially when different threads perform the loads.

If retained host memory is a problem, you can try setting
`MALLOC_MMAP_THRESHOLD_=131072` when launching a dedicated inference worker:

```bash
MALLOC_MMAP_THRESHOLD_=131072 python worker.py
```

This opt-in glibc setting applies to the entire worker process, including CPU
allocations during inference, and can slow model loading. Measure the impact
under your workload before enabling it. See
[issue #2194](https://github.com/OpenNMT/CTranslate2/issues/2194) for the
reproduction and measurements.
