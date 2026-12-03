"""Slot-claim semantics on bitmap pages: atomicity, conflicts, cold pages."""

from __future__ import annotations

import threading

import pytest

from app.faults import FaultController
from app.pool import BufferPool, EvictionError, PageNotFound, SlotConflict
from app.storage import PageStorage


def _bits(data: bytes) -> set[int]:
    """Slot numbers whose bit is set in ``data``."""
    out = set()
    for byte_index, byte in enumerate(data):
        for bit in range(8):
            if byte & (1 << bit):
                out.add(byte_index * 8 + bit)
    return out


def test_claim_sets_bits_and_bumps_revision(pool_factory):
    bp, _, storage = pool_factory(page_size=16)  # 128 slots
    bp.write_page("bm", b"")  # all-zero bitmap, revision 1

    r = bp.claim_slots("bm", [0, 7, 8, 100])
    assert r["claimed_slots"] == [0, 7, 8, 100]  # sorted, de-duplicated
    assert r["revision"] == 2 and r["flushed_revision"] == 0 and r["dirty"] is True

    view = bp.read_page("bm")
    assert view["data"][0] == 0b1000_0001  # slots 0 and 7 in the first byte
    assert view["data"][1] == 0b0000_0001  # slot 8 = LSB of the second byte
    assert view["data"][12] == 0b0001_0000  # slot 100 = byte 12, bit 4
    assert _bits(view["data"]) == {0, 7, 8, 100}
    # The claim lives in memory only: nothing on disk yet.
    assert storage.exists("bm") is False


def test_claim_conflict_is_all_or_nothing_and_reports_occupied(pool_factory):
    bp, *_ = pool_factory(page_size=16)
    bp.write_page("bm", b"")
    bp.claim_slots("bm", [0, 1])

    with pytest.raises(SlotConflict) as ei:
        bp.claim_slots("bm", [1, 2, 3])
    assert ei.value.occupied_slots == [1]
    assert ei.value.requested_slots == [1, 2, 3]
    assert ei.value.page_id == "bm"

    view = bp.read_page("bm")
    assert view["revision"] == 2  # rejected claim did not bump the revision
    assert _bits(view["data"]) == {0, 1}  # slots 2 and 3 were NOT set


def test_claim_reports_every_occupied_slot(pool_factory):
    bp, *_ = pool_factory(page_size=16)
    bp.write_page("bm", b"")
    bp.claim_slots("bm", [3, 5, 9])
    with pytest.raises(SlotConflict) as ei:
        bp.claim_slots("bm", [1, 3, 5, 9, 12])
    assert ei.value.occupied_slots == [3, 5, 9]


def test_claim_requires_existing_page(pool_factory):
    bp, *_ = pool_factory()
    with pytest.raises(PageNotFound):
        bp.claim_slots("ghost", [0])


def test_claim_slot_validation(pool_factory):
    bp, *_ = pool_factory(page_size=16)  # slots 0..127
    bp.write_page("bm", b"")
    for bad in ([], [-1], [128], [10**9], ["1"], [True], [None]):
        with pytest.raises(ValueError):
            bp.claim_slots("bm", bad)
    # Duplicates collapse into one claim.
    r = bp.claim_slots("bm", [3, 3, 1, 1])
    assert r["claimed_slots"] == [1, 3]
    assert _bits(bp.read_page("bm")["data"]) == {1, 3}


def test_claimed_bits_survive_flush_and_reload(pool_factory, tmp_path):
    bp, *_ = pool_factory(page_size=16)
    bp.write_page("bm", b"")
    bp.claim_slots("bm", [5])
    f = bp.flush_page("bm")
    assert f["newly_flushed_revision"] == 2

    # Simulate a restart: a brand new pool over the same data directory.
    faults2 = FaultController()
    storage2 = PageStorage(str(tmp_path / "data"), 16, faults2)
    bp2 = BufferPool(storage2, faults2, 3)
    view = bp2.read_page("bm")
    assert _bits(view["data"]) == {5}
    assert view["revision"] == 2 and view["flushed_revision"] == 2
    # The reloaded page can be claimed further.
    r = bp2.claim_slots("bm", [6])
    assert r["revision"] == 3
    assert _bits(bp2.read_page("bm")["data"]) == {5, 6}


def test_unflushed_claim_is_lost_on_restart(pool_factory, tmp_path):
    bp, *_ = pool_factory(page_size=16)
    bp.write_page("bm", b"")
    bp.flush_page("bm")  # durable: empty bitmap at revision 1
    bp.claim_slots("bm", [5])  # in memory only

    faults2 = FaultController()
    storage2 = PageStorage(str(tmp_path / "data"), 16, faults2)
    bp2 = BufferPool(storage2, faults2, 3)
    view = bp2.read_page("bm")
    assert _bits(view["data"]) == set()  # claim never reached the disk
    assert view["revision"] == 1


def test_claim_on_cold_page_loads_and_claims(pool_factory):
    bp, *_ = pool_factory(max_cached_pages=2, page_size=16)
    bp.write_page("bm", b"")
    bp.claim_slots("bm", [0])
    bp.flush_page("bm")  # durable at revision 2
    # Push the bitmap page out of the cache.
    bp.write_page("a", b"a")
    bp.write_page("b", b"b")
    assert "bm" not in bp.stats()["cached_page_ids"]

    r = bp.claim_slots("bm", [1])  # cold claim
    assert r["revision"] == 3 and r["dirty"] is True
    assert "bm" in bp.stats()["cached_page_ids"]
    assert _bits(bp.read_page("bm")["data"]) == {0, 1}


def test_cold_conflict_needs_no_eviction_and_no_flush(pool_factory):
    """Cache full of dirty pages + broken disk: a conflicting claim on a cold
    bitmap page must still answer directly, without any eviction or flush."""
    bp, faults, _ = pool_factory(max_cached_pages=2, page_size=16)
    bp.write_page("bm", b"")
    bp.claim_slots("bm", [0])
    bp.flush_page("bm")
    bp.write_page("a", b"a")  # dirty
    bp.write_page("b", b"b")  # dirty; 'bm' is now evicted
    assert "bm" not in bp.stats()["cached_page_ids"]

    faults.configure(fail=True)  # any flush (e.g. for eviction) would fail
    with pytest.raises(SlotConflict) as ei:
        bp.claim_slots("bm", [0])
    assert ei.value.occupied_slots == [0]
    # No eviction happened: the cache is exactly as before, still all dirty.
    stats = bp.stats()
    assert set(stats["cached_page_ids"]) == {"a", "b"}
    assert stats["dirty_pages"] == 2


def test_cold_claim_eviction_flush_failure_preserves_bitmap(pool_factory):
    """A cold claim of free slots needs room; when the eviction flush fails
    the claim must fail and the on-disk bitmap must stay untouched."""
    bp, faults, storage = pool_factory(max_cached_pages=2, page_size=16)
    bp.write_page("bm", b"")
    bp.claim_slots("bm", [0])
    bp.flush_page("bm")  # on-disk bitmap: slot 0 taken, revision 2
    bp.write_page("a", b"a")
    bp.write_page("b", b"b")  # both dirty; 'bm' evicted

    faults.configure(fail=True)
    with pytest.raises(EvictionError):
        bp.claim_slots("bm", [1])  # free on disk, but no room can be made

    on_disk = storage.read("bm")
    assert on_disk.revision == 2
    assert _bits(on_disk.data) == {0}  # original bitmap preserved
    # The victim's unflushed modifications survived as well.
    assert bp.read_page("a")["data"].startswith(b"a")
    assert set(bp.stats()["cached_page_ids"]) == {"a", "b"}

    faults.configure(fail=False)
    r = bp.claim_slots("bm", [1])  # same claim now succeeds
    assert r["revision"] == 3
    assert _bits(bp.read_page("bm")["data"]) == {0, 1}


def test_concurrent_identical_claims_single_winner(pool_factory):
    bp, *_ = pool_factory(max_cached_pages=4, page_size=16)
    bp.write_page("bm", b"")
    n = 8
    barrier = threading.Barrier(n)
    wins: list[dict] = []
    conflicts: list[SlotConflict] = []

    def worker():
        barrier.wait(timeout=10)
        try:
            wins.append(bp.claim_slots("bm", [10, 11, 12]))
        except SlotConflict as exc:
            conflicts.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not [t for t in threads if t.is_alive()], "deadlock detected"

    assert len(wins) == 1
    assert len(conflicts) == n - 1
    for c in conflicts:
        assert c.occupied_slots == [10, 11, 12]
    view = bp.read_page("bm")
    assert _bits(view["data"]) == {10, 11, 12}
    assert view["revision"] == 2  # exactly one successful claim


def test_concurrent_disjoint_claims_all_succeed(pool_factory):
    bp, *_ = pool_factory(max_cached_pages=4, page_size=16)
    bp.write_page("bm", b"")
    n = 8
    barrier = threading.Barrier(n)
    results: list[dict] = []
    errors: list[Exception] = []

    def worker(k):
        barrier.wait(timeout=10)
        try:
            results.append(bp.claim_slots("bm", [k * 4, k * 4 + 1]))
        except Exception as exc:  # pragma: no cover - failure surface
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    assert len(results) == n
    view = bp.read_page("bm")
    assert _bits(view["data"]) == {s for k in range(n) for s in (k * 4, k * 4 + 1)}
    assert view["revision"] == 1 + n  # every claim advanced the revision once


def test_concurrent_mixed_claims_never_double_allocate(pool_factory):
    """Overlapping concurrent claims: successes are pairwise disjoint and the
    final bitmap is exactly the union of the successful claims."""
    bp, *_ = pool_factory(max_cached_pages=4, page_size=16)
    bp.write_page("bm", b"")
    groups = [
        [0, 1, 2], [2, 3, 4], [4, 5, 6], [0, 6, 7],
        [1, 3, 5], [7, 8, 9], [2, 5, 8], [0, 4, 8],
        [10, 11], [11, 12], [12, 10], [10, 11, 12],
    ]
    barrier = threading.Barrier(len(groups))
    wins: list[list[int]] = []
    conflicts: list[SlotConflict] = []

    def worker(slots):
        barrier.wait(timeout=10)
        try:
            wins.append(bp.claim_slots("bm", slots)["claimed_slots"])
        except SlotConflict as exc:
            conflicts.append(exc)

    threads = [threading.Thread(target=worker, args=(g,)) for g in groups]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not [t for t in threads if t.is_alive()], "deadlock detected"
    assert len(wins) + len(conflicts) == len(groups)
    assert wins, "at least one claim must succeed"

    # No slot was handed out twice.
    flat = [s for group in wins for s in group]
    assert len(flat) == len(set(flat))
    # The bitmap is exactly the union of the winning groups.
    view = bp.read_page("bm")
    assert _bits(view["data"]) == set(flat)
    assert view["revision"] == 1 + len(wins)
    # Every conflict genuinely overlapped an already-claimed slot.
    for c in conflicts:
        assert c.occupied_slots
        assert set(c.occupied_slots) <= set(flat)


def test_concurrent_claims_on_cold_page_single_winner(pool_factory):
    """Two racing claims on a bitmap page that is not cached: both peek at
    the disk, both see the slots free, but only one claim lands."""
    bp, *_ = pool_factory(max_cached_pages=1, page_size=16)
    bp.write_page("bm", b"")
    bp.flush_page("bm")
    bp.write_page("other", b"x")  # evicts 'bm' (cache holds a single page)
    assert "bm" not in bp.stats()["cached_page_ids"]

    barrier = threading.Barrier(2)
    outcomes: list[object] = []

    def worker():
        barrier.wait(timeout=10)
        try:
            outcomes.append(bp.claim_slots("bm", [5]))
        except SlotConflict as exc:
            outcomes.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    wins = [o for o in outcomes if isinstance(o, dict)]
    losses = [o for o in outcomes if isinstance(o, SlotConflict)]
    assert len(wins) == 1 and len(losses) == 1
    assert losses[0].occupied_slots == [5]
    assert _bits(bp.read_page("bm")["data"]) == {5}


def test_stress_claims_survive_eviction_churn(pool_factory):
    """Claims racing with constant evictions: every successful claim's bit
    must be set afterwards (no claim may be lost silently)."""
    bp, *_ = pool_factory(max_cached_pages=2, page_size=16)
    bp.write_page("bm", b"")
    bp.flush_page("bm")
    n_workers = 6
    slots_per_worker = 8  # worker k owns slots [k*8, k*8+8)
    stop = threading.Event()
    claimed: list[set[int]] = [set() for _ in range(n_workers)]
    errors: list[Exception] = []

    def claimer(k):
        local_claims: set[int] = set()
        for slot in range(k * slots_per_worker, (k + 1) * slots_per_worker):
            while slot not in local_claims:
                try:
                    bp.claim_slots("bm", [slot])
                    local_claims.add(slot)
                except SlotConflict:
                    errors.append(RuntimeError(f"slot {slot} double-allocated"))
                    return
                except EvictionError:
                    continue  # eviction flush hit a fault; retry
        claimed[k] = local_claims

    def churner():
        # Keep the cache under pressure so 'bm' is evicted and reloaded often.
        i = 0
        while not stop.is_set():
            try:
                bp.write_page(f"filler-{i % 3}", f"f{i}".encode())
                if i % 5 == 0:
                    bp.flush_page("bm")
            except Exception:  # noqa: BLE001 - churn is best effort
                pass
            i += 1

    threads = [threading.Thread(target=claimer, args=(k,)) for k in range(n_workers)]
    threads.append(threading.Thread(target=churner))
    for t in threads[:-1]:
        t.start()
    threads[-1].start()
    for t in threads[:-1]:
        t.join(timeout=60)
    stop.set()
    threads[-1].join(timeout=10)

    assert not errors
    expected = set().union(*claimed)
    assert len(expected) == n_workers * slots_per_worker
    # Every successful claim's bit is still set, however often 'bm' was
    # evicted and reloaded while the claims were flying.
    assert _bits(bp.read_page("bm")["data"]) == expected
    # And after a final flush the claims are durable as well.
    bp.flush_page("bm")
    assert _bits(bp.read_page("bm")["data"]) == expected
