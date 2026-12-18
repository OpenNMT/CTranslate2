# Memory management

## From Python

To release the resources used by model instances, you can simply delete the object, e.g.:

```python
del translator
```

In some cases, you might want to temporarily unload the model and load it back later. The [`Translator`](python/ctranslate2.Translator.rst) object provides the methods `unload_model` and `load_model` for this purpose. The model can be either fully unloaded or moved to the CPU memory.

A full unload (`unload_model(to_cpu=False)`) of a CPU model clears the
process-wide CPU allocator cache after releasing the model weights. A
`to_cpu=True` request for a model already on the CPU leaves it loaded and does
not clear the cache. Other loaded models keep their live buffers, but future
inference can repopulate the cache.

## From C++ and other bindings

To release cached CPU buffers on unload, call
`ctranslate2::clear_cpu_allocator_cache()` from C++ (or the binding's
equivalent) once the model is idle and all references to its weights have
been released. It releases unused buffers held by CTranslate2 without
flushing the backing allocator's own cache or touching live buffers. It is
a no-op when CTranslate2's CPU cache is disabled. It does not guarantee a
matching drop in process RSS.

## Host memory after GPU model loading on Linux

GPU model loading stages and converts weights in CPU memory. On Linux with
glibc, freed buffers can leave pages resident after a full unload. Host memory
can grow across repeated loads, especially from different threads.

If this is a problem, try launching a dedicated worker with
`MALLOC_MMAP_THRESHOLD_=131072 python worker.py`. This opt-in setting affects
CPU allocations process-wide, including during inference, and can slow model
loading. Benchmark your workload before enabling it. See
[issue #2194](https://github.com/OpenNMT/CTranslate2/issues/2194) for the
reproduction and measurements.
