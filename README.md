# Image search with geometric verification

This is an expansion of Part 1: Image search with vector representations. Part 2 adds a second program, `./verify`, on top of the retrieval of Part 1 (`./search`). For every query, `./verify` takes the Top-C candidates of one of the five search methods (**Exact**, **LSH**, **Hypercube**, **IVFFlat**, **IVFPQ**), matches the SIFT descriptors of the query against every candidate with Lowe's ratio test, estimates a homography with **RANSAC** (normalised DLT), and **reranks** the candidates by the number of inliers. It also measures how accurate the estimated homographies are against the HPatches ground truth `H_1_j`.

OpenCV is used only to read images and run SIFT, and Eigen only for the SVD and the descriptor matrix product.

Authors:
* ΚΑΝΕΛΛΑΚΗ ΜΑΡΙΑ 1115202300060
* ΒΟΪΣΤΡΙΚΟΒ ΝΙΚΗΤΑ 1115202300019

---

## 1. Requirements

* Linux, `g++` with C++20 support, `make`
* OpenCV 4 with the `features2d` module (SIFT), found by `pkg-config --cflags opencv4`
* Eigen 3: found by `pkg-config eigen3`, or in `/usr/include/eigen3`, or in `3rdparty/include`
* Data (not part of the repository):
  * HPatches: one sub-directory per sequence with `1.ppm … 6.ppm` **and the ground-truth files `H_1_2 … H_1_6`**
  * MIRFlickr-25K: a directory containing `im<number>.jpg`
* Memory: SIFT on the largest HPatches images needs about 1.5 GB per worker thread. Feature extraction uses 4 threads, so have ~8 GB free for the first run.
* Disk: the BoVW vector cache of Part 1 (~26 MB) plus the SIFT feature store (`cache/features/`, about 0.2 MB per image: ~670 MB for the ~3,200 images verified during tuning).
* Time: the first `./verify` run on a new set of candidates extracts their SIFT features (minutes), later runs only load them. Verification itself takes about 3-6 s per query at C = 50 (section 9).

## 2. Build

```
make            # builds ./search and ./verify
make test       # builds and runs every tests/test_*.cpp with AddressSanitizer + UBSan
make debug      # ./search_debug and ./verify_debug with -g and sanitizers
make clean
```

Warnings are enabled (`-Wall -Wextra -Wpedantic`), the build is warning-free. OpenCV and Eigen headers are included with `-isystem`.

`matching.cpp` is compiled with `-march=native` in the optimised build, so the descriptor matrix product can use AVX2/FMA. This makes matching 2.3-2.5× faster and does not change any result (section 8.2). It is still single-threaded.

## 3. Run

```
./verify -hp <hpatches_dir> -mir <mirflickr_dir> -split <split_file> \
         -vocab <K> -D <int> -set <validation|test> -o <output_file> \
         [-S <int>] [-seed <int>] \
         <method> [method options] \
         [-C <int>] [-rho <double>] [-tau <double>] [-T <int>] [-p <double>] [-adaptive 0|1]
```

Example (the values chosen in section 9):

```
./verify -hp hpatches-sequences-release -mir mirflickr -split split.txt -vocab 256 -D 25000 \
         -set test -o verify_out.txt -ivfflat -kclusters 1000 -nprobe 20 \
         -C 50 -rho 0.7 -tau 10 -T 2000 -adaptive 1 -p 0.99 -seed 1
```

**Run the program from the repository root.** Both caches (`cache/bow_….bin` and `cache/features/`) are relative to the current directory.

The shared options, the method options and the error handling are exactly those of `./search` (Part1.md, sections 3.1-3.2), with one difference: for `-ivfflat` and `-ivfpq`, `-kclusters` has no default in `./verify` and must be given. An option that does not belong to the program (e.g. `-C` for `./search`) is rejected with exit status 2.

### 3.1 Verification parameters (all optional)

| Option | Meaning | Default |
|---|---|---|
| `-C <int>` | candidates per query taken from the search method and verified (at least 10) | 50 |
| `-rho <double>` | Lowe ratio: a match is kept if `d1 < rho · d2`, in (0, 1) | 0.8 |
| `-tau <double>` | inlier threshold on the reprojection error, pixels (greater than 0) | 3 |
| `-T <int>` | maximum number of RANSAC trials (at least 1) | 2000 |
| `-p <double>` | desired probability of at least one all-inlier sample, in (0, 1) | 0.99 |
| `-adaptive 0\|1` | 1: shrink the trial limit from the best inlier ratio so far (section 8.3) | 1 |

The defaults are the values of the assignment. The values we chose on validation are in section 9.2.

### 3.2 Scripts

Two scripts run the experiments of section 9 (after `make`, from the repository root, with the data folders `hpatches-sequences-release` and `mirflickr`).

**`scripts/tune_verify.sh <method> "<method params>" "<verify params>" ["<verify params>" ...]`** runs `./verify` once per verification parameter string and appends three rows per run (all / illumination / viewpoint) to a CSV file: method, parameters, set, D, category, R@5 / R@10 / mAP@10 before reranking, after reranking by matches and after reranking by inliers, relevant pairs in Top-C, valid / accurate (1, 3, 5 px) homography rates, mean corner error, candidate / verification / total time per query (ms), queries with fewer than C candidates, and wall time of the whole run (s). The output file and the stderr log of every run are kept in `results/runs_verify/`.

```
scripts/tune_verify.sh exact "" "-C 50 -rho 0.8" "-C 50 -rho 0.7"
SET=test D=10000 OUT=results/extra.csv scripts/tune_verify.sh ivfflat "-kclusters 1000 -nprobe 20" "-C 20"
```

`SET` (default `validation`), `D` (25000), `VOCAB` (256), `OUT` (`results/verify_tuning.csv`) and `RUNS` (`results/runs_verify`) can be overridden.

**`scripts/experiments_verify.sh <phase>`** contains every run of the study. The retrieval parameters are the ones chosen in Part 1 and are not re-tuned. The chosen verification parameters are the `*_BEST` variables at the top.

| Phase | What it runs | Results |
|---|---|---|
| `rho` | ρ ∈ {0.6, 0.7, 0.75, 0.8, 0.85, 0.9}, Exact, C = 50, validation, D = 25000 | `results/verify_rho.csv` |
| `tau` | τ ∈ {1, 2, 3, 4, 6, 8} (10 and 12 were added by hand) with the chosen ρ | `results/verify_tau.csv` |
| `trials` | T ∈ {50, 200, 500, 2000, 5000} × adaptive {0, 1} with the chosen ρ, τ | `results/verify_trials.csv` |
| `C` | C ∈ {20, 50, 100} × the five methods, validation | `results/verify_C.csv` |
| `test` | chosen values, five methods, test set, D = 1000, 5000, 10000, 25000 | `results/verify_test.csv` |
| `test_C` | the other two values of C on test, D = 25000 | `results/verify_test_C.csv` |

The phases were run in this order. After each tuning phase the chosen value was written into the script before the next one.

## 4. Output

```
<METHOD NAME>
Query: <sequence_id>
Candidates: <int>
Before-Rank-1: <image_id>
...
Before-Rank-10: <image_id>
After-Rank-1: <image_id>
After-Inliers-1: <int>
After-MedianError-1: <double|NA>
...                                   (k = 1 … 10)
Before-Recall@5: <double>
Before-Recall@10: <double>
Before-AP@10: <double>
After-Recall@5: <double>
After-Recall@10: <double>
After-AP@10: <double>
... (one block per query)
MeanBeforeRecall@5: <double>
MeanBeforeRecall@10: <double>
MeanBeforeMAP@10: <double>
MeanAfterRecall@5: <double>
MeanAfterRecall@10: <double>
MeanAfterMAP@10: <double>
AverageCandidateTimeMs: <double>
AverageVerificationTimeMs: <double>
AverageTotalTimeMs: <double>
ValidHomographyRate: <double>
AccurateHomographyRate5px: <double>
MeanCornerErrorPx: <double|NA>
```

* `Candidates` is the number of candidates the method returned (C, or fewer for LSH / Hypercube). Missing positions are written as `-` with 0 inliers and median `NA`, and count as non-relevant.
* `After-MedianError-k` is the median reprojection error of the final inliers, in pixels, `NA` when RANSAC found no homography for that candidate. Numbers have 6 decimals.
* `AverageCandidateTimeMs`: the `query()` call of the search method for C results. `AverageVerificationTimeMs`: SIFT matching + RANSAC + reranking of the C candidates. Reading the stored features from disk and the evaluation against the ground truth are not timed. `AverageTotalTimeMs` is the sum.
* The file is written atomically (`<file>.tmp`, then renamed).
* **On stderr, not in the file:** progress per query and, for *all*, *illumination* and *viewpoint* queries, the before / matches / after metrics and the homography statistics (relevant pairs in Top-C, valid rate, accurate rate at 1, 3 and 5 px, mean corner error, times, queries with fewer than C candidates). These per-category numbers are the ones used in the study.

### 4.1 Homography metrics

They are computed over the **relevant pairs** (I1, Ij), j = 2 … 6, of every query: 23 · 5 = 115 pairs.

* **Corner error** of a pair: `E = ¼ Σ ||H_est(a_i) − H_gt(a_i)||` over the four corners `(0,0), (w,0), (w,h), (0,h)` of the query image I1 at full resolution, where `H_gt` is `H_1_j` from HPatches.
* **ValidHomographyRate** = valid pairs / 115. A pair is valid if Ij was among the C candidates, RANSAC succeeded with at least 4 inliers, `H_est` is finite and invertible, and no corner is sent to infinity.
* **AccurateHomographyRate@t** = valid pairs with `E < t` pixels / 115 (t = 1, 3, 5. Only 5 px is in the file).
* **MeanCornerErrorPx** = mean of E over the valid pairs only.

A relevant pair that is not in Top-C, a failed RANSAC and an invalid H all count as failures in both rates and never get a corner error (it is never set to 0). Because of this, `ValidHomographyRate` can never exceed "relevant pairs in Top-C / 115", which is the Recall@C of the search method.

## 5. Files

### New modules (`include/` + `src/`)

| Module | Description |
|---|---|
| `features` (extended) | `extract_features`: SIFT keypoint positions + descriptors + image size (the BoVW `extract` of Part 1 is the same call without positions) |
| `feature_store` | one binary file per image in `cache/features/` (positions as float, descriptors as uint8), parallel, resumable extraction of the missing images |
| `search_index` | builds the chosen index and wraps it in one `SearchFn(q, k)`, shared by `./search` and `./verify` |
| `matching` | 2-NN SIFT matching with Lowe's ratio test |
| `homography` | `Homography` (3×3, double), projection, reprojection error, degeneracy checks, Hartley normalisation, normalised DLT, inlier evaluation, refit, corner error |
| `homography.h` | includes `homography.hpp` (the header name used by the assignment) |
| `ransac` | RANSAC with the adaptive trial limit |
| `rerank` | verification of one candidate (matching + RANSAC), per-pair seed, reranking by inliers, baseline reranking by matches |
| `homography_eval` | reads `H_1_j`, evaluates the relevant pairs of a query, valid / accurate rates and mean corner error |
| `verify_output` | per-query results, summaries (any subset of queries), the output file |
| `verify_main.cpp` | `./verify`: vectors → database → index → Top-C → features → verification → output |

`args` was extended with `Program::Verify` (the verification options and the required `-kclusters`). `main.cpp` (`./search`) now uses `search_index` and is otherwise unchanged.

### `tests/`

23 test programs, one per module, run by `make test` with sanitizers. The new ones: `test_feature_store`, `test_matching`, `test_homography`, `test_ransac`, `test_rerank`, `test_homography_eval`, `test_verify_output`, `test_verify_args`, `test_search_index`. They check, among others:

* matching against a textbook version with real (square-root) distances on random descriptors, the worst-case float cancellation, ties, `rho` edge cases, candidates with fewer than 2 descriptors, query sizes around the 256-row block
* DLT recovering known homographies from 4 and from 20 points, degenerate samples (duplicates, collinear points, concave / twisted quads, tiny area), refit with noisy inliers and severe outliers
* RANSAC on the tutorial example (5 inliers, 2 outliers) for many seeds, `M < 4`, all points collinear, the adaptive limit (the lecture example w = 0.5, w = 0, w = 1, never increasing), fixed T running all trials, reproducibility
* the reranking order (inliers, then median error, then original rank failed candidates last)
* the corner error and the rates on hand-made cases, including pairs outside Top-C and invalid estimates
* the output file format, `NA` values, fewer than C candidates.

### Other new files

| File | Description |
|---|---|
| `scripts/tune_verify.sh`, `scripts/experiments_verify.sh` | the verification experiments (section 3.2) |
| `results/verify_<phase>.csv` | every run of the study (section 9) |
| `report/report2.pdf` | the report of the experimental study |
| `Part1.md` | the README of Part 1 (`./search`), referenced for the shared options |

## 6. Data flow

```
 Part 1 pipeline: BoVW vectors (cache) → database (115 HPatches + D MIRFlickr, shuffled) → index
                 │
                 ▼
 for each query: Top-C = index.query(q, C)                        (timed: candidate time)
                 │
                 ▼
 SIFT features of the queries and of every candidate that appears in some Top-C
   cache/features/<id>.feat exists? ── yes ──► load
                 │ no
                 ▼
   extract (4 threads, full resolution, grayscale) and store       (not timed)
                 │
                 ▼
 for each query, for each of its C candidates:                    (timed: verification time,
     matches = ratio test (q descriptors → candidate descriptors)   one thread)
     RANSAC(matches) → H, inliers, median error
   rerank by (inliers ↓, median error ↑, original rank ↑)
                 │
                 ▼
 metrics before / after (and the matches baseline) against the 5 relevant images
 corner error of every relevant pair against H_1_j
                 │
                 ▼
 output file (section 4) + per-category summary on stderr
```

## 7. Reproducibility and the feature store

* The BoVW vectors, the database order and the indexes are built exactly as in Part 1, with the same `-seed`, so the "before" ranking of `./verify` is the ranking of `./search` (the first 10 of the C candidates).
* Each RANSAC run has its own seed, `derive_seed(derive_seed(seed, query), row)`, from the database row of the candidate and not from its rank. So the same (query, candidate) pair gets the same random samples for every C and every search method, and a change of C or of the method never changes the verification of a pair that both runs contain. The same command gives the same output file apart from the times.
* SIFT features are extracted once per image and stored in `cache/features/hpatches/<sequence>/<j>.feat` and `cache/features/mir/im<n>.feat`. Only the images that appear in some Top-C are extracted, so the first run of a new method / C / D extracts the new candidates and later runs only load files. The files are written atomically, so an interrupted run resumes where it stopped. SIFT descriptors are whole numbers in [0, 255] and are stored as uint8 without loss (saving throws if a value is not). Delete `cache/features/` to force re-extraction.
* Extraction uses 4 threads (memory, section 1). **Matching and RANSAC run on one thread**, one candidate after the other. The times in the study are single-threaded.

## 8. Design and algorithmic decisions

### 8.1 Features

* OpenCV SIFT with default parameters on the grayscale image at **full resolution**. The images are not resized, so keypoint coordinates are in the pixel frame of the HPatches ground truth and the corner error needs no rescaling.
* The descriptors are the same ones that build the BoVW vectors. The store adds the keypoint positions and the image size.

### 8.2 Matching (Lowe's ratio test)

* For every query descriptor, the nearest and second nearest candidate descriptors by Euclidean distance are found, and the match (p_i, p'_j1) is kept if `d1 < ρ · d2`. The test is done on squared distances (`D1 < ρ² D2`), which is the same test without square roots.
* Brute force, exact. The squared distances use `||q||² + ||b||² − 2 q·b`, with all dot products of a block of 256 query descriptors against the candidate computed as one matrix product (Eigen, float). Because SIFT values are integers ≤ 255, every dot product is an integer below 128 · 255² < 2²⁴ and is exact in float. The sum is formed in double. The distances are therefore identical to the direct loop (checked by a test), and the matches do not depend on the vectorisation. This is 2.3-2.5× faster with `-march=native` (section 2).
* `d1 = d2` is ambiguous and rejected (strict `<`), among equal nearest distances the lowest index wins. A candidate with fewer than 2 descriptors gives no matches.
* Only the query → candidate direction is used (no mutual / cross check), as in the assignment.

### 8.3 RANSAC

* **Sample:** 4 distinct matches, uniformly at random (`mt19937_64` with rejection sampling, so there is no modulo bias).
* **Degenerate samples are rejected before the DLT**, in *either* image: duplicate points, three (nearly) collinear points (`|(b−a)×(c−a)| / L² < 10⁻⁴`, L the longest side), a quad that changes orientation between the two images (a point on different sides of a line through two others: no homography can map it), and a quad area below 1 px². A rejected sample still counts as a trial.
* **Model:** normalised DLT. Each point set is moved to its centroid and scaled so that the mean distance is √2 (Hartley), the 2n × 9 system is solved by SVD (smallest right singular vector), and H = T₂⁻¹ H_n T₁. A solution is rejected if the 8th singular value is ≈ 0 (rank < 8), H is not finite, or H is not numerically invertible (`|det| / ||H||³_F < 10⁻¹²` or condition number > 10¹⁰).
* **Inliers:** `e_i = ||p'_i − H(p_i)|| < τ` over all M matches. A point whose projection has a denominator ≈ 0 is never an inlier.
* **Best hypothesis:** more inliers. On a tie, smaller median inlier error.
* **Adaptive limit (`-adaptive 1`):** after every improvement, with `w = |I_best| / M`, `T = min(T, ⌈log(1−p) / log(1−w⁴)⌉)`, computed with `log1p` so it stays accurate for small w. w = 0 keeps the limit, w = 1 stops at once. `-T` is the upper bound in both modes.
* **Refit:** DLT on all m inliers of the best hypothesis (new normalisation from those points), then the final inliers and their median error are evaluated again over **all** M matches. If the refit is not a valid homography, or it has fewer than 4 inliers, the best minimal-sample hypothesis and its inliers are kept instead of failing the candidate.
* **Failure:** fewer than 4 matches, no valid hypothesis in T trials, or fewer than 4 inliers: the candidate gets 0 inliers and median error `NA`.

### 8.4 Reranking

* Order: more inliers first, on a tie the smaller median error, then the original retrieval rank. Failed candidates count as 0 inliers and lose every median-error tie. The ranking is deterministic.
* Only the C candidates are reordered, an image outside Top-C can never enter the final top 10. The "before" Recall@C is therefore the upper bound of the "after" metrics.
* **Baseline: rerank by matches.** The same candidates ordered only by the number of ratio-test matches. It is computed in the same run (no extra matching) and shown on stderr and in the CSV, to show how much the geometric check adds over counting matches.
* MIRFlickr distractors can also get a few inliers (repeated texture, random agreement). They are not filtered by a minimum inlier count. At realistic values of τ they have far fewer inliers than a true pair, so they fall below the relevant images.

### 8.5 Evaluation

* Only relevant pairs get a corner error, because only they have a ground truth. The query corners are taken from the stored image size of I1.
* Failures (not in Top-C, RANSAC failed, invalid H) are counted in the denominator of both rates and never as 0 px, so the mean corner error is not hidden by failures and the rates are comparable between methods.
* The per-category summary (illumination `i_*`, viewpoint `v_*`) uses the same code on the subset of queries.

### 8.6 Other decisions

* `./search` and `./verify` share one `make_search` (`search_index`), so the Top-C of `./verify` comes from exactly the same index code as the Top-10 of `./search`.
* `-kclusters` is required for IVF in `./verify` because the Part 1 default (⌈√n⌉) was not the tuned value and would silently give a different index.
* Features are extracted before the timed loop, so the verification time measures matching + RANSAC and not disk I/O or SIFT.

## 9. Experiments

The full study is in the report (`report/report2.pdf`). This section summarises how it was run.

### 9.1 Protocol

1. Retrieval parameters (K = 256, S = 500 and the five method settings) are those chosen in the first part and are not re-tuned.
2. **Tuning on validation**, D = 25000 (24,985 valid images), seed 1, one parameter group at a time, the others fixed: ρ (Exact, C = 50, τ = 3), then τ, then T / adaptive, then C for all five methods.
3. **Selection rule:** mAP@10 after reranking and homography accuracy (accurate @ 5 px and mean corner error) are judged together, since the task evaluates both the ranking and the homographies. A small loss in mAP (about one rank position in one query) is accepted for clearly better homographies. Among settings that are equal on both, the one with the lower verification time is chosen.
4. **Test:** the chosen values once on the test set for D = 1000, 5000, 10000, 25000, and C ∈ {20, 50, 100} at D = 25000. Nothing was changed after the test results were seen.

Machine: Intel Core i7-14700HX, 16 GB RAM, Ubuntu 24.04, g++ 13.3 (`-O2`, `-march=native` for matching), OpenCV 4.6. Matching and RANSAC on one thread. Times vary with machine load between phases, so they were compared only within one phase.

### 9.2 Chosen values

| Parameter | Value | Validation evidence (Exact, C = 50, D = 24,985) |
|---|---|---|
| ρ | 0.7 | mAP@10 0.833 (ρ = 0.6: 0.844 but mean corner error 31.6 px, ρ = 0.9: 0.785) |
| τ | 10 px | mAP tied for τ = 1 … 12 (0.830-0.836), accurate @ 5 px rises to 0.704 at τ = 10 and drops at 12 |
| T, adaptive | 2000, 1 | T ≤ 500 leaves large corner errors (13-45 px), adaptive gives identical results with T = 2000 and 5000, so it always stops before 2000 |
| C | 50 | 20 → 50: +0.028 mAP for Exact, 50 → 100: +0.009 for 60 % more verification time |
| p | 0.99 | fixed |

### 9.3 Validation, C phase (after mAP@10, D = 24,985)

| Method | before | C = 20 | C = 50 | C = 100 |
|---|---|---|---|---|
| Exact | 0.746 | 0.803 | 0.831 | 0.840 |
| LSH | 0.607 | 0.632 | 0.665 | 0.664 |
| Hypercube | 0.561 | 0.591 | 0.609 | 0.617 |
| IVFFlat | 0.732 | 0.781 | 0.796 | 0.814 |
| IVFPQ | 0.735 | 0.763 | 0.791 | 0.806 |

Verification time per query (Exact): 1.8 s / 3.2 s / 5.1 s for C = 20 / 50 / 100.

### 9.4 Test set

mAP@10 before → after reranking, C = 50:

| D | Exact | LSH | Hypercube | IVFFlat | IVFPQ |
|---|---|---|---|---|---|
| 1,000 | 0.758 → 0.900 | 0.580 → 0.644 | 0.733 → 0.835 | 0.758 → 0.887 | 0.758 → 0.887 |
| 5,000 | 0.725 → 0.840 | 0.568 → 0.635 | 0.705 → 0.800 | 0.717 → 0.828 | 0.714 → 0.817 |
| 10,000 | 0.720 → 0.819 | 0.568 → 0.635 | 0.651 → 0.713 | 0.723 → 0.819 | 0.715 → 0.819 |
| 24,985 | 0.698 → 0.800 | 0.563 → 0.617 | 0.503 → 0.531 | 0.698 → 0.800 | 0.698 → 0.800 |

D = 24,985, C = 50, per method:

| Method | relevant pairs in Top-C | valid | accurate 1 / 3 / 5 px | candidate ms | verification ms |
|---|---|---|---|---|---|
| Exact | 93 / 115 | 0.809 | 0.478 / 0.704 / 0.730 | 3.42 | 3,982 |
| LSH | 71 / 115 | 0.617 | 0.400 / 0.557 / 0.583 | 0.41 | 3,571 |
| Hypercube | 63 / 115 | 0.539 | 0.313 / 0.461 / 0.478 | 1.44 | 3,157 |
| IVFFlat | 93 / 115 | 0.809 | 0.478 / 0.704 / 0.730 | 0.99 | 3,833 |
| IVFPQ | 93 / 115 | 0.809 | 0.478 / 0.704 / 0.730 | 0.88 | 3,811 |

C trade-off on test, D = 24,985 (after mAP@10, Exact verification time):

| C | Exact | LSH | Hypercube | IVFFlat | IVFPQ | Exact verification ms |
|---|---|---|---|---|---|---|
| 20 | 0.795 | 0.617 | 0.535 | 0.795 | 0.795 | 2,301 |
| 50 | 0.800 | 0.617 | 0.531 | 0.800 | 0.800 | 3,982 |
| 100 | 0.817 | 0.626 | 0.548 | 0.817 | 0.817 | 6,226 |

Main observations:

* **Verification raises mAP@10 by about 0.10-0.14 for Exact, IVFFlat and IVFPQ at every D** (0.698 → 0.800 at D = 24,985, 0.758 → 0.900 at D = 1000), on test as on validation (+0.085).
* **The after-reranking mAP is bounded by retrieval.** When a relevant image is in Top-C it is almost always moved into the top 10 (after mAP ≈ valid rate). Every illumination pair in Top-C gets a valid homography. At C = 100 (Exact, D = 24,985), all 18 relevant pairs missing from the results are retrieval misses (both categories), and only one relevant pair in Top-100 fails RANSAC (`v_there/5`, 7 matches). LSH and Hypercube gain little because their Top-C rarely contains the relevant images. Hypercube also loses recall as D grows (fixed `M`, as in Part 1).
* **After verification the approximate methods equal Exact.** At D ≥ 10,000 IVFFlat and IVFPQ have the same relevant pairs in Top-50 as Exact and give identical after-reranking metrics. Their retrieval is 3.5-4× faster, but verification takes about 1,000× longer than retrieval, so the total time per query differs by only ~4 %.
* **Verification time per query falls as D grows** (Exact, C = 50: 5.7 s at D = 1000, 4.0 s at D = 24,985). At small D more of the 50 candidates are HPatches images, which are large and have many keypoints. MIRFlickr images are small. Viewpoint queries cost about 5× more than illumination queries for the same reason.
* **Reranking by matches is almost as good as by inliers for retrieval** (test, D = 24,985, C = 50: 0.800 both, all test runs: inliers higher by at most 0.011, validation C phase: inliers higher by at most 0.026, LSH C = 100, and by at most 0.006 for Exact). The distractors are unrelated scenes and already get few ratio-test matches. RANSAC's contribution is mostly the homography itself.
* **Illumination vs viewpoint.** Illumination pairs are almost always exact (mean corner error 0.5-1.2 px, accurate @ 5 px equals the valid rate at D ≥ 10,000 and is one pair lower at D = 1000 and 5000), viewpoint pairs are harder (accurate @ 5 px 0.67 vs 0.80 at D = 24,985).
* **The mean corner error is dominated by one sequence.** For Exact, IVFFlat, IVFPQ and Hypercube it varies from 9 to 70 px between runs (LSH: 1.8-2.2 px), while the accurate rates barely move. With a diagnostic build that prints every relevant pair (Exact, test, D = 24,985, C = 100): of the 96 valid pairs, 94 have at least 18 inliers (all but three at least 59), and two, `v_there/3` and `v_there/4`, have only 6 inliers out of 12-13 matches and corner errors of 659 and 3,231 px. They count as valid (≥ 4 inliers, invertible H) but are wrong homographies fitted to a handful of matches. Without `v_there` the mean is 2.2 px, the median over all valid pairs is 0.76 px. Runs differ in mean corner error mainly by whether these pairs enter Top-C. A minimum inlier count for a "valid" estimate would remove them, but it was not tuned on validation and is not applied.
* **C:** on test, 50 → 100 adds +0.017 (more than on validation, +0.009) for 56 % more verification time, C = 20 → 50 adds only +0.005. The choice C = 50 was made on validation and kept.

## 10. Use of AI tools

AI (Claude) was used to review the code against the assignment, to speed up matching and to write the experiment scripts.

### 10.1 Review and changes made with AI

* **Code review against the assignment.** The verification pipeline (matching, DLT, RANSAC, refit, reranking, corner error, output format, argument checks) was reviewed against the assignment text. No correctness bugs were found.
* **Matching was the bottleneck.** Profiling showed that almost all verification time is matching (~13k × 13k descriptors per pair for large HPatches images). Compiling `matching.cpp` with `-march=native` made it 2.3-2.5× faster. The output files of a full validation run were identical with and without the flag (section 8.2 explains why the result cannot change).
* **Make variable override.** The first version added `-march=native` with a target-specific `MODE +=`. `make test` passes `MODE` on the command line, which overrides target-specific appends, so the flag is silently dropped in the test build. Kept as is, since the tests do not need the flag, section 2 says it applies to the optimised build only.
* **Experiment scripts.** `tune_verify.sh` and `experiments_verify.sh` were written with AI, following `tune.sh` / `experiments.sh` of Part 1. A bug in the first version (`sed` back-reference `\10` is `\1` followed by `0`) was found on the first run and fixed by extracting that field with a separate `sed`.

* **Unstable mean corner error on test.** The mean corner error changed from 9 to 70 px between test runs (Exact, IVF, Hypercube) with similar accurate rates. A temporary copy of `verify_main.cpp` (not part of the repository) printed matches, inliers and corner error of every relevant pair, and showed that two `v_there` pairs with 6 inliers cause it (section 9.4).

### 10.2 How the AI output was checked

* `make test` (23 programs, AddressSanitizer + UBSan) after every change, all pass. The build has no warnings.
* The output file of a full validation run was compared byte for byte (apart from times) before and after the `-march=native` change.
* The CSV rows of `tune_verify.sh` were compared with the stderr summary of the same runs.
* The "before" metrics of `./verify` equal those of `./search` with the same parameters (Exact, validation, D = 24,985: mAP@10 0.7457).

## 11. Notes

* `ValidHomographyRate` is bounded by Recall@C of the search method, a low rate for LSH / Hypercube is a retrieval failure, not a RANSAC failure. The stderr line "in Top-C" shows how many of the 115 relevant pairs reached verification.
* `build/`, `cache/` (including `cache/features/`), `results/runs/`, `results/runs_verify/`, the binaries and the datasets are not part of the repository (`.gitignore`). The result CSVs in `results/` are kept, because the report's numbers come from them.
