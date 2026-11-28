#pragma once
// Results of ./verify and the file it writes:
//
//   <METHOD NAME>
//   Query: <sequence_id>
//   Candidates: <int>
//   Before-Rank-1: <image_id>   ...   Before-Rank-10: <image_id>
//   After-Rank-1: <image_id>
//   After-Inliers-1: <int>
//   After-MedianError-1: <double|NA>
//   ...                                (k = 1..10)
//   Before-Recall@5 / Before-Recall@10 / Before-AP@10: <double>
//   After-Recall@5 / After-Recall@10 / After-AP@10: <double>
//   ...                                (one block per query)
//   MeanBeforeRecall@5 / MeanBeforeRecall@10 / MeanBeforeMAP@10: <double>
//   MeanAfterRecall@5 / MeanAfterRecall@10 / MeanAfterMAP@10: <double>
//   AverageCandidateTimeMs / AverageVerificationTimeMs / AverageTotalTimeMs: <double>
//   ValidHomographyRate / AccurateHomographyRate5px: <double>
//   MeanCornerErrorPx: <double|NA>
//
// A position past the last candidate (fewer than 10) is written as rank kMissingRank,
// 0 inliers and median NA. A failed verification has median NA
#include <cstddef>
#include <ostream>
#include <string>
#include <vector>

#include "dataset.hpp"
#include "homography_eval.hpp"
#include "metrics.hpp"
#include "rerank.hpp"
#include "types.hpp"

namespace image_search {

inline constexpr const char* kNA = "NA";

struct VerifyQueryResult {
    std::string sequence;                    // "v_bird"
    Category category = Category::Illumination;
    std::vector<ImageIndex> before;          // retrieval ranking: the C candidates (fewer if the method returned fewer)
    std::vector<CandidateResult> after;      // the same candidates reranked by inliers
    QueryMetrics before_metrics;             // evaluate_query(before, relevant)
    QueryMetrics matches_metrics;            // baseline: reranked by accepted matches
    QueryMetrics after_metrics;              // evaluate_query(rows_of(after), relevant)
    std::vector<PairEvaluation> pairs;       // the five relevant pairs (evaluate_relevant_pairs)
    double candidate_ms = 0;                 // retrieval of the C candidates
    double verification_ms = 0;              // SIFT matching + RANSAC + reranking
};

struct VerifySummary {
    std::size_t queries = 0;
    Summary before, matches, after;          // mean metrics; avg_query_ms is not used
    HomographySummary homography;            // over the pairs of every query
    double avg_candidate_ms = 0, avg_verification_ms = 0, avg_total_ms = 0;
    std::size_t fewer_than_c = 0;            // queries with fewer than C candidates
};

// Works on any subset of queries (overall, illumination, viewpoint)
VerifySummary summarize_verify(const std::vector<VerifyQueryResult>& results, std::size_t C);

// "NA" for NaN, otherwise fixed with kOutputPrecision digits
std::string format_or_na(double x);

// Writes the whole file and returns its summary. Nothing is written if a row in before/after
// is not < db.size() (std::out_of_range) or after does not have one entry per candidate
// (std::invalid_argument)
VerifySummary write_verify_output(std::ostream& out, const std::string& method,
                                  const std::vector<VerifyQueryResult>& results,
                                  const std::vector<ImageRef>& db, std::size_t C);

// Same, to a file (write_file_atomically: a failure keeps the previous file)
VerifySummary write_verify_output_file(const std::string& path, const std::string& method,
                                       const std::vector<VerifyQueryResult>& results,
                                       const std::vector<ImageRef>& db, std::size_t C);

}  // namespace image_search