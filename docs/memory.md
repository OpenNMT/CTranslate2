# Memory management

## From Python

To release the resources used by model instances, you can simply delete the object, e.g.:

```python
del translator
```

In some cases, you might want to temporarily unload the model and load it back later. The [`Translator`](python/ctranslate2.Translator.rst) object provides the methods `unload_model` and `load_model` for this purpose. The model can be either fully unloaded or moved to the CPU memory.

## Clearing cached CPU buffers

The CPU allocator cache is shared across all models in a process and retains
up to 512 MiB of unused buffers by default. To configure or disable it
(set to 0), set `CT2_CPU_ALLOCATOR_CACHE_MB` before the first use of the CPU
allocator (including a call to clear its cache).

A successful Python `unload_model()` that releases a model clears unused
buffers from this shared cache. Other language bindings should explicitly
clear the cache after releasing their model references. Deleting a Python
model instance does not automatically clear the shared cache.

To release unused buffers explicitly, call
[`ctranslate2.clear_cpu_allocator_cache()`](python/ctranslate2.clear_cpu_allocator_cache.rst)
from Python or `ctranslate2::clear_cpu_allocator_cache()` from C++
(declared in `ctranslate2/allocator.h`). This does nothing if CPU caching
is disabled, does not affect buffers still in use, and does not flush
the backing allocator's own cache. Other allocations can repopulate the cache,
and releasing the buffers does not guarantee a matching drop in process RSS.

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
