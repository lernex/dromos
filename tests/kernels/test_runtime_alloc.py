"""lx_rt_alloc's memory is zeroed before the call returns (kernels.h, "Runtime"): a stream of the engine's own
(lx_rt_stream_create, which never waits for the legacy default stream) may write a new allocation at once, and what it
writes stands.

The CUDA backend used to zero with a plain cudaMemset, which runs on the legacy default stream. An allocation was handed
out with its memset still queued there behind the memsets of the larger buffers allocated before it, and the zeroing
could land after a stream had written it. Logos's 4,096-token prefill step lost its metadata that way: its sequence
offsets read 0, and the last-row gather read row -1 and faulted. Under CUDA_LAUNCH_BLOCKING=1 or compute-sanitizer every
call is serialized, so neither showed it.
"""

import ctypes

LX_COPY_H2D, LX_COPY_D2H = 0, 1


def _bind(lib):
    lib.lx_rt_alloc.restype = ctypes.c_int
    lib.lx_rt_alloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int64]
    lib.lx_rt_free.restype = ctypes.c_int
    lib.lx_rt_free.argtypes = [ctypes.c_void_p]
    lib.lx_rt_copy.restype = ctypes.c_int
    lib.lx_rt_copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
    lib.lx_rt_stream_create.restype = ctypes.c_int
    lib.lx_rt_stream_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.lx_rt_stream_destroy.restype = ctypes.c_int
    lib.lx_rt_stream_destroy.argtypes = [ctypes.c_void_p]
    lib.lx_rt_stream_sync.restype = ctypes.c_int
    lib.lx_rt_stream_sync.argtypes = [ctypes.c_void_p]
    lib.lx_rt_device_sync.restype = ctypes.c_int


def _alloc(lib, n):
    p = ctypes.c_void_p()
    assert lib.lx_rt_alloc(ctypes.byref(p), n) == 0
    return p


def test_a_stream_may_write_a_new_allocation_at_once(lx):
    lib = lx.lib
    _bind(lib)
    stream = ctypes.c_void_p()
    assert lib.lx_rt_stream_create(ctypes.byref(stream)) == 0
    n = 16384
    pattern = (ctypes.c_int32 * n)(*range(1, n + 1))
    back = (ctypes.c_int32 * n)()
    try:
        for _ in range(4):
            # Large buffers first: on the old path their zeroing queued ahead of the small one's for about a millisecond.
            big = [_alloc(lib, 512 << 20) for _ in range(2)]
            small = _alloc(lib, 4 * n)
            # The stream writes the small buffer the moment it is handed out, then reads it back.
            assert lib.lx_rt_copy(small, ctypes.cast(pattern, ctypes.c_void_p), 4 * n, LX_COPY_H2D, stream) == 0
            assert lib.lx_rt_stream_sync(stream) == 0
            assert lib.lx_rt_device_sync() == 0  # anything still queued anywhere has run by now
            assert lib.lx_rt_copy(ctypes.cast(back, ctypes.c_void_p), small, 4 * n, LX_COPY_D2H, stream) == 0
            assert lib.lx_rt_stream_sync(stream) == 0
            wrong = sum(1 for i in range(n) if back[i] != pattern[i])
            assert wrong == 0, f"{wrong} of {n} values written right after lx_rt_alloc were lost"
            for p in big + [small]:
                assert lib.lx_rt_free(p) == 0
    finally:
        lib.lx_rt_stream_destroy(stream)


def test_a_new_allocation_reads_zero(lx):
    lib = lx.lib
    _bind(lib)
    stream = ctypes.c_void_p()
    assert lib.lx_rt_stream_create(ctypes.byref(stream)) == 0
    n = 1 << 20
    back = (ctypes.c_uint8 * n)()
    try:
        p = _alloc(lib, n)
        assert lib.lx_rt_copy(ctypes.cast(back, ctypes.c_void_p), p, n, LX_COPY_D2H, stream) == 0
        assert lib.lx_rt_stream_sync(stream) == 0
        assert bytes(back) == bytes(n)
        assert lib.lx_rt_free(p) == 0
    finally:
        lib.lx_rt_stream_destroy(stream)
