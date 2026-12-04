"""Single-request Global paged KV, independent of byte/window caches.

Pages are allocated lazily, never concatenated. Native attention reads a device
pointer table, including GQA, directly. A hard page budget fails explicitly.
"""
import torch

from src.infer.native import backend


class PagedKVCache:
    def __init__(self, page_size=32, max_pages=1024):
        if page_size < 1 or max_pages < 1:
            raise ValueError("positive page size and budget required")
        self.page_size, self.max_pages = page_size, max_pages
        self.pages = []
        self.length = 0
        self.k_table = self.v_table = None

    def size(self):
        return self.length

    def append(self, k, v):
        if not k.is_cuda or k.size(0) != 1 or k.shape != v.shape:
            raise ValueError("paged KV currently requires CUDA batch=1 matching K/V")
        if self.length + k.size(2) > self.max_pages * self.page_size:
            raise ValueError("global page budget exceeded; full-history KV is never evicted implicitly")
        if self.k_table is None:
            self.k_table = torch.empty(self.max_pages, device=k.device, dtype=torch.int64)
            self.v_table = torch.empty_like(self.k_table)
            self.kv_heads, self.head_dim, self.dtype = k.size(1), k.size(3), k.dtype
        if (k.size(1), k.size(3), k.dtype) != (self.kv_heads, self.head_dim, self.dtype):
            raise ValueError("paged KV layout changed")
        offset = 0
        while offset < k.size(2):
            page, pos = divmod(self.length, self.page_size)
            if page == len(self.pages):
                shape = (1, self.kv_heads, self.page_size, self.head_dim)
                pk, pv = k.new_empty(shape), v.new_empty(shape)
                self.pages.append((pk, pv))
                self.k_table[page].fill_(pk.data_ptr())
                self.v_table[page].fill_(pv.data_ptr())
            count = min(self.page_size - pos, k.size(2) - offset)
            pk, pv = self.pages[page]
            pk[:, :, pos:pos + count].copy_(k[:, :, offset:offset + count])
            pv[:, :, pos:pos + count].copy_(v[:, :, offset:offset + count])
            self.length += count
            offset += count

    def retain_first(self, count):
        if not 0 <= count <= self.length:
            raise ValueError("invalid retained prefix")
        self.length = count
        del self.pages[(count + self.page_size - 1) // self.page_size:]

    def native_attention(self, q, k, v, mask=None):
        if q.size(0) != 1 or q.size(2) != 1:
            raise ValueError("paged decode requires a single query")
        if mask is not None:
            # The reference Global mask's new-document BOS query sees only
            # the original BOS. Other arbitrary masks are unsupported here.
            expected = torch.tensor([[[[True, False]]]], device=mask.device)
            if self.length != 1 or not torch.equal(mask, expected):
                raise ValueError("unsupported paged attention mask")
        else:
            self.append(k, v)
        kind = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}[self.dtype]
        y = backend().paged_attention(q[0, :, 0].float().contiguous(), self.k_table, self.v_table,
                                      self.kv_heads, self.page_size, self.length, kind)
        return y.to(q.dtype)[None, :, None, :]
