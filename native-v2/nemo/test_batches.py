"""Run on an idle GPU with a packed Nano target and the matching DFlash2 pack."""
import argparse
import ctypes as c
import time
import numpy as np
from nemo_native_decoder import Decoder


def check_prefixes(d, ids):
    """Force every possible accepted prefix, then compare all logits and the next proposal."""
    L, p, ok = d.lib, d.p, d.check
    assert d.width == 4
    def replay(batch):
        ok(L.nc_reset(p))
        for i in range(0, len(ids), 4):
            ok(L.nc_batch(p, (c.c_int*4)(*ids[i:i+4]), 4, 0, None, None))
        results = []
        for rows,n in [(r,n) for r in (2,3,4) for n in range(1,r+1)]:
            tokens = (c.c_int*4)(1410+n, 1572, 1321, 1025)
            scores = np.empty((4, 262144), np.float32)
            if batch:
                best = (c.c_int*4)()
                ok(L.nc_batch(p, tokens, rows, 1, best, scores.ctypes.data))
                ok(L.nc_commit(p, n))
            else:
                for j in range(n):
                    ok(L.nc_run(p, tokens[j], 1))
                    ok(L.nc_logits(p, scores[j].ctypes.data))
            draft = (c.c_int*3)()
            ok(L.nc_draft(p, 1180, draft))
            results.append((scores[:n].copy(), list(draft)))
        return results
    reference = replay(False)
    trial = replay(True)
    for (a, proposal), (b, proposed) in zip(reference, trial):
        np.testing.assert_array_equal(a, b)
        assert proposal == proposed, (proposal, proposed)
    print('PASS: all nine verification/commit combinations, target logits and draft ring at', len(ids))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('target')
    ap.add_argument('--long', action='store_true')
    args = ap.parse_args()
    d = Decoder(args.target, 65536, 'pack')
    try:
        prompt = d.encode("Return a JSON array containing the integers 1 through 80, in order.")
        ids = (prompt * 256)[:4096]
        assert len(ids) == 4096
        check_prefixes(d, ids[:32])
        if args.long:
            check_prefixes(d, ids)
        for size in ([77, 2059] if args.long else [77]):
            outputs = []
            for width,window,gate in [(1,3,False), (4,1,False), (4,2,False), (4,3,False), (4,3,True)]:
                d.confidence = gate
                d.width, d.window = width, window
                start = time.perf_counter()
                outputs.append(list(d.tokens(ids[:size], dict(temperature=.6, top_k=20, top_p=.95, seed=42), 48)))
                print(size, width, window, gate, len(outputs[-1]), 'tokens', round(time.perf_counter()-start, 3), 'seconds')
                assert d.lookups >= size*280 and 0 <= d.hits <= d.lookups
            assert all(o==outputs[0] for o in outputs) and d.verify_batches > 0
            print('PASS: same sampled tokens', size)
    finally:
        d.close()


if __name__ == '__main__':
    main()
