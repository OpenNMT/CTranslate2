#pragma once

namespace ctranslate2 {
  namespace cuda {

    // Preserve the original reduction order for precision-sensitive quantized
    // models. A function-local TLS value is shared across translation units.
    inline bool& fast_rounded_norm_policy() {
      static thread_local bool enabled = true;
      return enabled;
    }

    inline bool use_fast_rounded_norm() { return fast_rounded_norm_policy(); }

    class UseFastRoundedNormInScope {
    public:
      explicit UseFastRoundedNormInScope(bool enabled)
        : _previous(fast_rounded_norm_policy()) {
        fast_rounded_norm_policy() = enabled;
      }
      ~UseFastRoundedNormInScope() { fast_rounded_norm_policy() = _previous; }
      UseFastRoundedNormInScope(const UseFastRoundedNormInScope&) = delete;
      UseFastRoundedNormInScope& operator=(const UseFastRoundedNormInScope&) = delete;
    private:
      bool _previous;
    };
  }
}
