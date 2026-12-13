# Dataset Attribution & Provenance

- **Dataset:** Adult (Census Income)
- **Creators:** Barry Becker and Ronny Kohavi (1996)
- **Source:** UCI Machine Learning Repository — <https://archive.ics.uci.edu/dataset/2/adult> (mirrored via OpenML `data_id=1590`, version 2, 48,842 rows)
- **Direct archive files:**
  - `adult.data` (32,561 rows)
  - `adult.test` (16,281 rows)
  - `adult.names` (schema and provenance notes)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Integrity:** Exact SHA-256 checksums are pinned in `checksums.sha256` and verified on every pipeline run before any processing begins. Runtime code never downloads over the network.
- **Note on pooling & splitting:** The official UCI `adult.data` / `adult.test` files are pooled, exact duplicates (~50 rows) are removed deterministically so identical records cannot leak across train and test, and a stratified 80/20 split (`random_state=255`) is created and cryptographically sealed into `artifacts/vault/` before any fitting or EDA.
