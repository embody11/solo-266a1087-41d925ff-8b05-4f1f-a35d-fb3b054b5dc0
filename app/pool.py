"""In-memory buffer pool with per-page locking and explicit flush/eviction.

Concurrency model (single process, multiple worker threads)
-----------------------------------------------------------
* ``_registry_lock`` guards the page dictionary and cache-size bookkeeping.
* Each :class:`PageEntry` has its own lock, so disk I/O for one page never
  blocks reads or writes of *other* cached pages.
* A flush holds the per-entry lock only long enough to snapshot the current
  revision and later to publish the flushed revision. The actual disk write
  happens without the entry lock, so a new write to the same page can land in
  memory while the previous revision is still being written.
* A separate per-entry ``flush_lock`` serializes disk flushes of one page,
  guaranteeing that revisions reach the disk in order and that a slow flush
  cannot be overtaken by a faster one writing a newer revision.
* Eviction may only remove a page whose current revision is already durable
  (``revision == flushed_revision``). When room must be made, the victim is
  flushed first; if that flush fails the victim keeps all its modifications,
  stays in the cache and the caller receives :class:`EvictionError`.
* An entry that has left the cache for good is marked ``detached`` under its
  own lock. Mutations (writes, slot claims) check the flag under the same
  lock and retry on a fresh entry, so a page that is evicted between "obtain"
  and "lock" can never swallow a modification silently.

Slot claims
-----------
:meth:`BufferPool.claim_slots` treats a page as a bitmap (see ``bitmap.py``)
and atomically sets a group of slots: either every requested slot is free and
all are claimed at once (revision + 1), or the whole group is rejected with a
:class:`SlotConflict` naming the occupied slots. If the bitmap page is not
cached, the on-disk bitmap is inspected *without* inserting the page into the
cache, so a conflict is reported without triggering any eviction or flush;
only an all-free group pays for loading the page (which may evict, and a
failing eviction flush fails the claim while leaving the bitmap untouched).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from .bitmap import normalize_slots, occupied_slots, set_slots
from .faults import FaultController
from .storage import PageNotFound as StoragePageNotFound
from .storage import PageStorage, validate_page_id


class EvictionError(RuntimeError):
    """Raised when a page replacement cannot be completed.

    ``transient`` marks contention that resolves by itself shortly (another
    thread is mid-eviction); internal obtain loops retry those. A failed
    eviction *flush* is never transient and always propagates.
    """

    def __init__(
        self,
        message: str,
        *,
        page_id: str | None = None,
        transient: bool = False,
    ) -> None:
        super().__init__(message)
        self.page_id = page_id
        self.transient = transient


class PageNotFound(KeyError):
    """Raised when neither the cache nor the disk knows a page."""


class SlotConflict(RuntimeError):
    """Raised when a slot claim finds some of the requested slots occupied."""

    def __init__(
        self,
        page_id: str,
        requested_slots: list[int],
        occupied: list[int],
    ) -> None:
        super().__init__(
            f"slot claim on page {page_id!r} rejected: "
            f"slots already occupied: {occupied}"
        )
        self.page_id = page_id
        self.requested_slots = list(requested_slots)
        self.occupied_slots = list(occupied)


@dataclass
class PageEntry:
    data: bytes
    revision: int
    flushed_revision: int
    lock: threading.RLock = field(default_factory=threading.RLock)
    cond: threading.Condition = field(init=False)
    flush_lock: threading.Lock = field(default_factory=threading.Lock)
    evicting: bool = False
    # Set once the entry has been removed from the registry for good. A
    # detached entry can never be modified again, so its contents always
    # match what is on disk; mutators that find themselves holding a
    # detached entry must retry against the registry.
    detached: bool = False

    def __post_init__(self) -> None:
        self.cond = threading.Condition(self.lock)

    @property
    def dirty(self) -> bool:
        return self.revision != self.flushed_revision


class BufferPool:
    def __init__(self, storage: PageStorage, faults: FaultController, max_cached_pages: int) -> None:
        if max_cached_pages < 1:
            raise ValueError("max_cached_pages must be >= 1")
        self._storage = storage
        self._faults = faults
        self.max_cached_pages = max_cached_pages
        self.page_size = storage.page_size
        self._pages: dict[str, PageEntry] = {}
        self._registry_lock = threading.RLock()

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        with self._registry_lock:
            entries = list(self._pages.items())
            cached = list(self._pages.keys())
        dirty = 0
        for _, entry in entries:
            with entry.lock:
                if entry.dirty:
                    dirty += 1
        return {
            "page_size": self.page_size,
            "max_cached_pages": self.max_cached_pages,
            "cached_pages": len(entries),
            "dirty_pages": dirty,
            "cached_page_ids": cached,
            "faults": self._faults.snapshot(),
        }

    # ------------------------------------------------------------ primitives
    def _touch_locked(self, page_id: str) -> None:
        """Move a page to the MRU end of the insertion-ordered dict."""
        entry = self._pages.pop(page_id)
        self._pages[page_id] = entry

    def _wait_if_evicting(self, page_id: str, entry: PageEntry) -> PageEntry | None:
        with entry.lock:
            while entry.evicting:
                entry.cond.wait()
        with self._registry_lock:
            latest = self._pages.get(page_id)
        if latest is None:
            return None
        if latest is not entry:
            with latest.lock:
                while latest.evicting:
                    latest.cond.wait()
        return latest

    def _acquire_existing(self, page_id: str) -> PageEntry | None:
        with self._registry_lock:
            entry = self._pages.get(page_id)
        if entry is None:
            return None
        return self._wait_if_evicting(page_id, entry)

    def _obtain_entry(self, page_id: str, *, create: bool) -> PageEntry:
        """Return a stable, non-evicting entry, loading/creating it if needed."""
        for _ in range(50):
            entry = self._acquire_existing(page_id)
            if entry is not None:
                return entry

            if not create and not self._storage.exists(page_id):
                raise PageNotFound(page_id)
            try:
                self._ensure_capacity(loading=page_id)
            except EvictionError as exc:
                if not exc.transient:
                    raise
                # Another thread is mid-eviction; a slot frees up shortly.
                continue
            with self._registry_lock:
                entry = self._pages.get(page_id)
                if entry is None:
                    if self._storage.exists(page_id):
                        stored = self._storage.read(page_id)
                        entry = PageEntry(stored.data, stored.revision, stored.revision)
                    elif create:
                        entry = PageEntry(b"\x00" * self.page_size, 0, 0)
                    else:  # pragma: no cover - existence checked above
                        raise PageNotFound(page_id)
                    self._pages[page_id] = entry
            entry = self._wait_if_evicting(page_id, entry)
            if entry is not None:
                return entry
        raise EvictionError("cache entry was repeatedly evicted by concurrent work; retry")

    # -------------------------------------------------------------- capacity
    def _ensure_capacity(self, loading: str | None = None) -> None:
        for _ in range(50):
            with self._registry_lock:
                if len(self._pages) < self.max_cached_pages:
                    return
            self._evict_one(skip=loading)
        raise EvictionError("could not make room in the cache; retry")

    def _evict_one(self, skip: str | None = None) -> None:
        """Evict the LRU page, making its current revision durable first.

        Eligibility rule: a page may only leave the cache once its current
        revision is on disk. A clean victim can be dropped immediately; a
        dirty victim is flushed and then dropped. If that flush fails the
        victim keeps all of its in-memory modifications, stays cached and the
        caller receives :class:`EvictionError`.

        ``skip`` names a page the caller is about to load: evicting the very
        page being loaded would be pointless (its fresh entry is discovered
        on retry), so it is never chosen as the victim. If every candidate
        is already being evicted by other threads, this waits for one of
        those evictions to finish instead of failing; the caller re-checks
        capacity afterwards.
        """
        with self._registry_lock:
            victim_id: str | None = None
            victim: PageEntry | None = None
            in_progress: PageEntry | None = None
            for page_id, entry in self._pages.items():  # LRU -> MRU order
                if page_id == skip:
                    continue
                with entry.lock:
                    if entry.evicting:
                        if in_progress is None:
                            in_progress = entry
                        continue
                    entry.evicting = True
                    victim_id, victim = page_id, entry
                    break
        if victim is None:
            if in_progress is not None:
                # Another thread is mid-eviction (possibly blocked on a slow
                # flush). Wait for it to free a slot rather than failing or
                # busy-spinning; _ensure_capacity re-checks afterwards. The
                # wait happens WITHOUT the registry lock: the evictor needs
                # that lock to finish its work.
                with in_progress.lock:
                    while in_progress.evicting:
                        in_progress.cond.wait()
                return
            raise EvictionError(
                "no eviction candidate available (all pages are being evicted)",
                transient=True,
            )

        assert victim_id is not None and victim is not None
        try:
            with victim.flush_lock:
                with victim.lock:
                    revision, data = victim.revision, victim.data
                    was_dirty = victim.dirty
                if was_dirty:
                    # Disk I/O without the entry lock: other pages remain fully
                    # available while this flush is in progress.
                    self._storage.write(victim_id, revision, data)
                    with victim.lock:
                        victim.flushed_revision = revision
                # Lock order is always registry -> entry, so the registry is
                # never acquired while an entry lock is held. Remove the
                # victim from the dictionary first (it stays marked evicting
                # until that is done), then wake any waiters; a racing caller
                # will simply load/create a fresh entry.
                with self._registry_lock:
                    self._pages.pop(victim_id, None)
                with victim.lock:
                    victim.evicting = False
                    victim.detached = True
                    victim.cond.notify_all()
        except OSError as exc:
            with victim.lock:
                # Nothing was published: data, revision and flushed_revision
                # are all unchanged, so every modification is preserved.
                victim.evicting = False
                victim.cond.notify_all()
            raise EvictionError(
                f"replacement failed: flush of page {victim_id!r} did not succeed, "
                "its in-memory modifications were preserved",
                page_id=victim_id,
            ) from exc

    # ---------------------------------------------------------------- public
    def read_page(self, page_id: str) -> dict:
        validate_page_id(page_id)
        entry = self._obtain_entry(page_id, create=False)
        with entry.lock:
            result = {
                "page_id": page_id,
                "data": bytes(entry.data),
                "revision": entry.revision,
                "flushed_revision": entry.flushed_revision,
                "dirty": entry.dirty,
            }
        with self._registry_lock:
            if page_id in self._pages:
                self._touch_locked(page_id)
        return result

    def write_page(self, page_id: str, data: bytes) -> dict:
        validate_page_id(page_id)
        if len(data) > self.page_size:
            raise ValueError(f"payload of {len(data)} bytes exceeds page size {self.page_size}")
        # Normalize to the fixed page size; short writes are zero-padded.
        data = data + b"\x00" * (self.page_size - len(data))

        for _ in range(50):
            entry = self._obtain_entry(page_id, create=True)
            with entry.lock:
                if entry.evicting or entry.detached:
                    # The entry was evicted between obtain and lock; a write
                    # here would never be seen again. Retry on a fresh entry.
                    continue
                entry.revision += 1
                entry.data = data
                revision = entry.revision
                flushed_revision = entry.flushed_revision
                break
        else:
            raise EvictionError("cache entry was repeatedly evicted by concurrent work; retry")
        with self._registry_lock:
            if page_id in self._pages:
                self._touch_locked(page_id)
        return {
            "page_id": page_id,
            "revision": revision,
            "flushed_revision": flushed_revision,
            "dirty": revision != flushed_revision,
            "size": self.page_size,
        }

    # ------------------------------------------------------------ slot claims
    def claim_slots(self, page_id: str, slots: list[int]) -> dict:
        """Atomically claim a group of bitmap slots on an existing page.

        Slot ``n`` is bit ``n % 8`` of byte ``n // 8`` (slot 0 is the least
        significant bit of the first byte); a 0 bit means free. If every
        requested slot is free, all of them are set at once and the page
        revision advances by one; the modification stays in memory and
        follows the usual read/flush interfaces. If any requested slot is
        already taken, nothing is changed and :class:`SlotConflict` reports
        the occupied slot numbers.

        When the bitmap page is not cached, the on-disk bitmap is checked
        first *without* inserting the page into the cache: a conflict is
        therefore reported without any eviction or flush, even when the
        cache is full. Only an all-free group loads the page, which may
        require an eviction; if the flush needed for that eviction fails,
        the claim fails with :class:`EvictionError` and the bitmap (in
        memory and on disk) is left untouched.
        """
        validate_page_id(page_id)
        wanted = normalize_slots(slots, self.page_size)
        for _ in range(50):
            entry = self._acquire_existing(page_id)
            if entry is None:
                entry = self._load_for_claim(page_id, wanted)
                if entry is None:
                    continue  # page got cached meanwhile; use the live entry
            result = self._claim_on_entry(page_id, entry, wanted)
            if result is not None:
                return result
        raise EvictionError("claim could not be completed: page kept being evicted; retry")

    def _load_for_claim(self, page_id: str, wanted: list[int]) -> PageEntry | None:
        """Cold-page claim path: peek at the on-disk bitmap before paying for
        a cache slot. Returns ``None`` if the page appeared in the cache
        meanwhile (the caller then retries against the live entry)."""
        try:
            stored = self._storage.read(page_id)
        except StoragePageNotFound:
            raise PageNotFound(page_id) from None
        occupied = occupied_slots(stored.data, wanted)
        if occupied:
            # A page that is not cached cannot have in-memory modifications
            # (detached entries are immutable), so the disk bitmap is
            # authoritative -- unless it was (re-)cached in the meantime.
            if self._acquire_existing(page_id) is not None:
                return None
            raise SlotConflict(page_id, wanted, occupied)
        # All free on disk: load the page (may evict; a failing eviction
        # flush raises EvictionError and leaves this bitmap untouched).
        return self._obtain_entry(page_id, create=False)

    def _claim_on_entry(self, page_id: str, entry: PageEntry, wanted: list[int]) -> dict | None:
        """Check-and-set on a cached entry. Returns ``None`` when the entry
        was being evicted or already detached, in which case the caller
        retries so the claim lands on the registered entry."""
        with entry.lock:
            if entry.evicting or entry.detached:
                return None
            occupied = occupied_slots(entry.data, wanted)
            if occupied:
                raise SlotConflict(page_id, wanted, occupied)
            entry.data = set_slots(entry.data, wanted)
            entry.revision += 1
            revision = entry.revision
            flushed_revision = entry.flushed_revision
        with self._registry_lock:
            if page_id in self._pages:
                self._touch_locked(page_id)
        return {
            "page_id": page_id,
            "claimed_slots": list(wanted),
            "revision": revision,
            "flushed_revision": flushed_revision,
            "dirty": revision != flushed_revision,
            "size": self.page_size,
        }

    def flush_page(self, page_id: str) -> dict:
        validate_page_id(page_id)
        entry = self._obtain_entry(page_id, create=False)

        with entry.lock:
            while entry.evicting:
                entry.cond.wait()
        with entry.flush_lock:
            with entry.lock:
                revision = entry.revision
                from_revision = entry.flushed_revision
                if revision == from_revision:
                    return {
                        "page_id": page_id,
                        "flushed_revision": revision,
                        "newly_flushed_revision": None,
                        "from_revision": revision,
                        "dirty": False,
                    }
                data = entry.data

            # No entry lock held here: a concurrent write to this same page
            # can create a newer revision while this revision is being written.
            self._storage.write(page_id, revision, data)

            with entry.lock:
                # Flushes are serialized by flush_lock, so flushed_revision
                # only moves forward and revision order on disk is preserved.
                if entry.flushed_revision < revision:
                    entry.flushed_revision = revision
                durable = entry.flushed_revision
                current = entry.revision
            return {
                "page_id": page_id,
                "flushed_revision": durable,
                "newly_flushed_revision": revision,
                "from_revision": from_revision,
                "dirty": current != durable,
            }
