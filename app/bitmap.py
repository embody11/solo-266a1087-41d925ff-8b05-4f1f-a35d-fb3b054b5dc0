"""Bitmap slot arithmetic for atomic slot claims.

A page is treated as a bitmap of ``page_size * 8`` slots. Slot numbering is
little-endian within each byte: slot 0 is the least significant bit of the
first byte, slot 1 the next bit, and slot ``n`` is bit ``n % 8`` of byte
``n // 8``. A bit value of 0 means the slot is free, 1 means it is claimed.
"""

from __future__ import annotations


def max_slots(page_size: int) -> int:
    """Number of slots that fit in a page of ``page_size`` bytes."""
    return page_size * 8


def normalize_slots(slots: list[int], page_size: int) -> list[int]:
    """Validate the requested slot numbers and return them sorted, de-duplicated.

    Raises :class:`ValueError` for an empty request, non-integer entries or
    slot numbers outside ``[0, page_size * 8)``.
    """
    if not slots:
        raise ValueError("slots must be a non-empty list")
    limit = max_slots(page_size)
    for slot in slots:
        if isinstance(slot, bool) or not isinstance(slot, int):
            raise ValueError(f"slot {slot!r} is not an integer")
        if slot < 0 or slot >= limit:
            raise ValueError(
                f"slot {slot} is out of range: a {page_size}-byte page holds "
                f"slots 0..{limit - 1}"
            )
    return sorted(set(slots))


def occupied_slots(data: bytes, slots: list[int]) -> list[int]:
    """Return the subset of ``slots`` whose bit is already set in ``data``."""
    return [s for s in slots if data[s >> 3] & (1 << (s & 7))]


def set_slots(data: bytes, slots: list[int]) -> bytes:
    """Return a copy of ``data`` with the bits for ``slots`` set to 1."""
    buf = bytearray(data)
    for s in slots:
        buf[s >> 3] |= 1 << (s & 7)
    return bytes(buf)
