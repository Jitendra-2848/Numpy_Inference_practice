# KV cache simulator — allocate a (max_seq, n_heads, head_dim) buffer, "append" tokens by writing rows, and show that reading a slice is a view (arr[:t].base is not None).
import numpy as np;


max_seq   = 128
n_heads   = 8       # n_kv_heads (GQA)
head_dim  = 128
dtype     = np.float16

k_cache = np.zeros((max_seq, n_heads, head_dim), dtype=dtype)
v_cache = np.zeros((max_seq, n_heads, head_dim), dtype=dtype)

print(k_cache)

print(f"Cache allocated: {k_cache.nbytes / 1024:.1f} KiB (per K), "
      f"{(k_cache.nbytes + v_cache.nbytes) / 1024:.1f} KiB total")


seq = 0

for i in range(5):
    k = np.random.randn(n_heads,head_dim).astype(dtype)
    v = np.random.randn(n_heads,head_dim).astype(dtype)
    k_cache[seq] = k
    v_cache[seq] = v
    seq += 1

print(f"\nAfter {seq} tokens, cache shape: {k_cache.shape}")

print(k_cache[:5].base)
print(k_cache[:5].base)

print(k_cache[:5].base is None)
print(k_cache[:5].base is not None)
