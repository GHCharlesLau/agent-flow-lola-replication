# Original Data Review — Upworthy Research Archive

## File Inventory

| File | Size | Description |
|------|------|-------------|
| `upworthy-archive-confirmatory-packages-03.12.2020.csv` | 63.4 MB | **Primary dataset** — A/B tests confirmed by Upworthy (LOLA paper uses this) |
| `upworthy-archive-exploratory-packages-03.12.2020.csv` | 13.6 MB | Exploratory tests (pre-registered hypotheses not confirmed) |
| `upworthy-archive-holdout-packages-03.12.2020.csv` | 13.5 MB | Holdout tests (reserved for future research) |
| `upworthy-archive-undeployed-packages.01.12.2021.csv` | 31.6 MB | Tests that were never deployed to users |

## Data Dimensions

**Confirmatory dataset**: 105,551 rows x 17 columns

## Column Definitions

| Column | Type | Description |
|--------|------|-------------|
| `Unnamed: 0` | int | Row index (not needed) |
| `created_at` | datetime | When the test package was created |
| `updated_at` | datetime | Last update timestamp |
| `clickability_test_id` | string | **Unique test identifier** — groups packages belonging to the same A/B test |
| `excerpt` | string | Article excerpt text (10.6% missing) |
| `headline` | string | **Headline text** — the key input for LLM prediction |
| `lede` | string | Article lede/intro text (0.1% missing) |
| `slug` | string | URL slug for the article |
| `eyecatcher_id` | string | Image/clickbait element ID (0.1% missing) |
| `impressions` | int | **Number of impressions** (page views for this headline variant) |
| `clicks` | int | **Number of clicks** on this headline variant |
| `significance` | float | Statistical significance score |
| `first_place` | bool | Whether this variant won first place |
| `winner` | bool | Whether this variant was the winner |
| `share_text` | string | Share text (86.1% missing — not useful) |
| `square` | string | Square image data (67.0% missing — not useful) |
| `test_week` | int | Week identifier (YYYYWW format, e.g., 201446 = week 46 of 2014) |

## Key Statistics

| Statistic | Value |
|-----------|-------|
| Unique headline tests | 22,743 |
| Total packages (headline variants) | 105,551 |
| Total impressions | 376,529,158 |
| Total clicks | 5,741,684 |
| Average CTR | 1.52% |
| Packages per test (mean) | 4.64 |
| Packages per test (median) | 4.0 |
| Packages per test (range) | 1–20 |
| Date range | 2013-01-24 to 2015-04-30 |
| Test week range | 201303 to 201517 |
| Duplicate rows | 0 |

## Data Quality Assessment

**Good:**
- No duplicate rows
- Key variables (`headline`, `impressions`, `clicks`, `clickability_test_id`) have 0% missing
- `headline` text is present for all packages

**Missing values (non-critical):**
- `share_text`: 86.1% missing — can be ignored
- `square`: 67.0% missing — can be ignored
- `excerpt`: 10.6% missing — may be used as optional context for LLM

**Potential issues:**
- Some tests have only 1 package (K=1 arm) — not valid for bandit experiments, should be filtered out
- Impressions range from 11 to 146,783 — very low-impression tests may be unreliable

## Discrepancies with Paper's Table 2

The raw confirmatory dataset has MORE data than what the LOLA paper reports. The paper likely applied filtering:

| Statistic | Raw Data | Paper (Table 2) | Difference |
|-----------|----------|-----------------|------------|
| Tests | 22,743 | 17,681 | -22.2% |
| Packages | 105,551 | 77,245 | -26.8% |
| Impressions | 376M | 277M | -26.3% |
| Clicks | 5.7M | 3.7M | -35.1% |
| Avg packages/test | 4.64 | 4.37 | -5.8% |

**Likely filters applied by the paper (to be verified in Phase 2):**
1. Remove tests with fewer than 2 headline variants (K >= 2)
2. Remove tests with very low impressions
3. Possibly remove tests with missing or duplicate headlines
4. May use a specific time window or subset of the data

## Data Cleaning Steps Needed (Phase 2)

1. Drop `Unnamed: 0`, `share_text`, `square` columns
2. Filter tests: keep only those with K >= 2 arms
3. Filter tests: keep only those with minimum impressions per headline (e.g., >= 50)
4. Compute CTR = clicks / impressions for each package
5. Sort by `created_at` for chronological train/val/test split (70/10/20)
6. Deduplicate headlines within the same test (if any)
