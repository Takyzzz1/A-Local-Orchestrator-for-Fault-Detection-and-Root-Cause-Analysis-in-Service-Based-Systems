# Amendment 04 — correct preregistered load-generator input path

Committed 2026-12-24 before any official slot. `collection/PREREG_pilot_n1n6.md` remains unchanged.

The preregistration table included `references/hotelReservation/wrk2/hotel_routes.lua`, which does not exist in this checkout. The runtime route actually passed to `wrk2` is `collection/kit/tools/wrk2/hotel_routes.lua`. This amendment supersedes only that missing path row in the locked-input table.

- Actual runtime file: `collection/kit/tools/wrk2/hotel_routes.lua`
- SHA-256: `4c1039284f0f2f6de7830753cbb9d2c31e0b418792eaa41015c50294e175c29b`
- No script or threshold changed. No official slot has started.
