#include "verify_output.hpp"
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include "output.hpp"

namespace image_search {

namespace {

const std::string& id_of(ImageIndex row, const std::vector<ImageRef>& db, const std::string& sequence) {
    if(row >= db.size())
        throw std::out_of_range("write_verify_output: row " + std::to_string(row) + " for query '" +
                                sequence + "' is outside the database (size " +
                                std::to_string(db.size()) + ")");
    return db[row].id;
}

std::string format_output(const std::string& method, const std::vector<VerifyQueryResult>& results,
                          const std::vector<ImageRef>& db, const VerifySummary& s) {
    std::ostringstream buf;
    buf << std::fixed << std::setprecision(kOutputPrecision);
    buf << method << '\n';

    for(const VerifyQueryResult& r : results) {
        if(r.after.size() != r.before.size())
            throw std::invalid_argument("write_verify_output: query '" + r.sequence + "' has " +
                                        std::to_string(r.before.size()) + " candidates but " +
                                        std::to_string(r.after.size()) + " verified");
        buf << "Query: " << r.sequence << '\n'
            << "Candidates: " << r.before.size() << '\n';

        for(std::size_t i = 0; i < kOutputRanks; ++i) {
            buf << "Before-Rank-" << (i + 1) << ": "
                << (i < r.before.size() ? id_of(r.before[i], db, r.sequence) : std::string(kMissingRank)) << '\n';
        }
        for(std::size_t i = 0; i < kOutputRanks; ++i) {
            const std::size_t k = i + 1;
            if(i < r.after.size()) {
                const CandidateResult& c = r.after[i];
                buf << "After-Rank-" << k << ": " << id_of(c.row, db, r.sequence) << '\n'
                    << "After-Inliers-" << k << ": " << (c.success ? c.inliers : 0) << '\n'
                    << "After-MedianError-" << k << ": " << (c.success ? format_or_na(c.median_error) : kNA) << '\n';
            } else {
                buf << "After-Rank-" << k << ": " << kMissingRank << '\n'
                    << "After-Inliers-" << k << ": 0\n"
                    << "After-MedianError-" << k << ": " << kNA << '\n';
            }
        }

        buf << "Before-Recall@5: " << r.before_metrics.recall5 << '\n'
            << "Before-Recall@10: " << r.before_metrics.recall10 << '\n'
            << "Before-AP@10: " << r.before_metrics.ap10 << '\n'
            << "After-Recall@5: " << r.after_metrics.recall5 << '\n'
            << "After-Recall@10: " << r.after_metrics.recall10 << '\n'
            << "After-AP@10: " << r.after_metrics.ap10 << '\n';
    }

    buf << "MeanBeforeRecall@5: " << s.before.mean_recall5 << '\n'
        << "MeanBeforeRecall@10: " << s.before.mean_recall10 << '\n'
        << "MeanBeforeMAP@10: " << s.before.map10 << '\n'
        << "MeanAfterRecall@5: " << s.after.mean_recall5 << '\n'
        << "MeanAfterRecall@10: " << s.after.mean_recall10 << '\n'
        << "MeanAfterMAP@10: " << s.after.map10 << '\n'
        << "AverageCandidateTimeMs: " << s.avg_candidate_ms << '\n'
        << "AverageVerificationTimeMs: " << s.avg_verification_ms << '\n'
        << "AverageTotalTimeMs: " << s.avg_total_ms << '\n'
        << "ValidHomographyRate: " << s.homography.rate(s.homography.valid) << '\n'
        << "AccurateHomographyRate5px: " << s.homography.rate(s.homography.accurate5) << '\n'
        << "MeanCornerErrorPx: " << format_or_na(s.homography.mean_corner_error) << '\n';
    return buf.str();
}

}  // namespace

std::string format_or_na(double x) {
    if(std::isnan(x)) return kNA;
    std::ostringstream o;
    o << std::fixed << std::setprecision(kOutputPrecision) << x;
    return o.str();
}

VerifySummary summarize_verify(const std::vector<VerifyQueryResult>& results, std::size_t C) {
    VerifySummary s;
    s.queries = results.size();

    std::vector<QueryMetrics> before, matches, after;
    std::vector<PairEvaluation> pairs;
    double candidate = 0, verification = 0;
    for(const VerifyQueryResult& r : results) {
        before.push_back(r.before_metrics);
        matches.push_back(r.matches_metrics);
        after.push_back(r.after_metrics);
        pairs.insert(pairs.end(), r.pairs.begin(), r.pairs.end());
        candidate += r.candidate_ms;
        verification += r.verification_ms;
        if(r.before.size() < C) ++s.fewer_than_c;
    }
    s.before = summarize(before, {});
    s.matches = summarize(matches, {});
    s.after = summarize(after, {});
    s.homography = summarize_homographies(pairs);
    if(!results.empty()) {
        const double n = static_cast<double>(results.size());
        s.avg_candidate_ms = candidate / n;
        s.avg_verification_ms = verification / n;
        s.avg_total_ms = (candidate + verification) / n;
    }
    return s;
}

VerifySummary write_verify_output(std::ostream& out, const std::string& method,
                                  const std::vector<VerifyQueryResult>& results,
                                  const std::vector<ImageRef>& db, std::size_t C) {
    const VerifySummary s = summarize_verify(results, C);
    out << format_output(method, results, db, s);
    return s;
}

VerifySummary write_verify_output_file(const std::string& path, const std::string& method,
                                       const std::vector<VerifyQueryResult>& results,
                                       const std::vector<ImageRef>& db, std::size_t C) {
    const VerifySummary s = summarize_verify(results, C);
    write_file_atomically(path, format_output(method, results, db, s));
    return s;
}

}  // namespace image_search