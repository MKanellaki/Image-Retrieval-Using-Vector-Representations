#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

#include "verify_output.hpp"
using namespace image_search;
namespace fs = std::filesystem;

namespace {
bool close(double a, double b, double eps = 1e-9) { return std::abs(a - b) < eps; }

CandidateResult cand(ImageIndex row, std::size_t rank, bool success, std::size_t inliers, double median) {
    CandidateResult c;
    c.row = row;
    c.original_rank = rank;
    c.matches = inliers + 3;
    c.success = success;
    c.inliers = success ? inliers : 0;
    c.median_error = success ? median : std::nan("");
    return c;
}

QueryMetrics metrics(double r5, double r10, double ap) {
    QueryMetrics m;
    m.recall5 = r5;
    m.recall10 = r10;
    m.ap10 = ap;
    return m;
}

PairEvaluation pair(ImageIndex row, bool in_top_c, bool valid, double err) {
    PairEvaluation e;
    e.row = row;
    e.in_top_c = in_top_c;
    e.valid = valid;
    e.corner_error = valid ? err : std::nan("");
    return e;
}

std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> v;
    std::istringstream in(text);
    for (std::string l; std::getline(in, l);) v.push_back(l);
    return v;
}

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
}

// db: 0 "v_a/2", 1 "im7.jpg", 2 "v_a/3", ..., 11 "im16.jpg"
std::vector<ImageRef> small_db() {
    std::vector<ImageRef> db = {{"v_a/2", ""}, {"im7.jpg", ""}, {"v_a/3", ""}};
    for (int k = 8; k <= 16; ++k) db.push_back({"im" + std::to_string(k) + ".jpg", ""});
    return db;
}

// Query 1: 12 candidates (rows 11..0), verified; query 2: only 2 candidates
std::vector<VerifyQueryResult> two_queries() {
    VerifyQueryResult a;
    a.sequence = "v_a";
    a.category = Category::Viewpoint;
    for (ImageIndex r = 12; r-- > 0;) a.before.push_back(r);
    a.after.push_back(cand(0, 11, true, 120, 0.5));
    a.after.push_back(cand(2, 9, true, 40, 1.25));
    for (ImageIndex r = 11; r >= 3; --r) a.after.push_back(cand(r, 11 - r, r % 2 == 0, 6, 2.0));
    a.after.push_back(cand(1, 10, false, 0, 0));
    a.before_metrics = metrics(0.0, 0.2, 0.02);
    a.matches_metrics = metrics(0.2, 0.4, 0.1);
    a.after_metrics = metrics(0.4, 0.4, 0.4);
    a.pairs = {pair(0, true, true, 1.0), pair(2, true, true, 7.0), pair(20, false, false, 0),
               pair(21, false, false, 0), pair(22, false, false, 0)};
    a.candidate_ms = 2.0;
    a.verification_ms = 100.0;

    VerifyQueryResult b;
    b.sequence = "i_b";
    b.category = Category::Illumination;
    b.before = {5, 4};
    b.after = {cand(4, 1, true, 8, 3.0), cand(5, 0, false, 0, 0)};
    b.before_metrics = metrics(0.2, 0.2, 0.2);
    b.matches_metrics = metrics(0.2, 0.2, 0.1);
    b.after_metrics = metrics(0.0, 0.0, 0.0);
    b.pairs = {pair(30, false, false, 0), pair(31, false, false, 0), pair(32, false, false, 0),
               pair(33, false, false, 0), pair(34, false, false, 0)};
    b.candidate_ms = 4.0;
    b.verification_ms = 50.0;
    return {a, b};
}
}  // namespace

int main() {
    const auto db = small_db();
    const auto results = two_queries();

    { // NA formatting
        assert(format_or_na(std::nan("")) == "NA");
        assert(format_or_na(1.5) == "1.500000");
        assert(format_or_na(0.0) == "0.000000");
    }
    { // summary: means, times, homography over all pairs, queries with fewer than C
        const VerifySummary s = summarize_verify(results, 10);
        assert(s.queries == 2 && s.fewer_than_c == 1);
        assert(close(s.before.mean_recall10, 0.2) && close(s.before.map10, 0.11));
        assert(close(s.matches.mean_recall5, 0.2) && close(s.matches.map10, 0.1));
        assert(close(s.after.mean_recall5, 0.2) && close(s.after.map10, 0.2));
        assert(close(s.avg_candidate_ms, 3.0) && close(s.avg_verification_ms, 75.0) && close(s.avg_total_ms, 78.0));
        assert(s.homography.pairs == 10 && s.homography.valid == 2 && s.homography.accurate5 == 1);
        assert(close(s.homography.mean_corner_error, 4.0));
        assert(summarize_verify(results, 12).fewer_than_c == 1);    // exactly C is not fewer
        assert(summarize_verify(results, 13).fewer_than_c == 2);
        assert(summarize_verify(results, 2).fewer_than_c == 0);
        const VerifySummary e = summarize_verify({}, 50);
        assert(e.queries == 0 && e.avg_total_ms == 0 && std::isnan(e.homography.mean_corner_error));
    }
    { // the whole file, line by line
        std::ostringstream out;
        write_verify_output(out, "IVFFlat", results, db, 10);
        const auto L = lines_of(out.str());
        // 1 method + per query (2 + 10 + 30 + 6) + 12 summary lines
        assert(L.size() == 1 + 2 * 48 + 12);
        assert(L[0] == "IVFFlat");
        assert(L[1] == "Query: v_a" && L[2] == "Candidates: 12");
        assert(L[3] == "Before-Rank-1: im16.jpg" && L[4] == "Before-Rank-2: im15.jpg");
        assert(L[12] == "Before-Rank-10: v_a/3");                        // only the first 10 of 12
        assert(L[13] == "After-Rank-1: v_a/2" && L[14] == "After-Inliers-1: 120" && L[15] == "After-MedianError-1: 0.500000");
        assert(L[16] == "After-Rank-2: v_a/3" && L[17] == "After-Inliers-2: 40" && L[18] == "After-MedianError-2: 1.250000");
        assert(L[19] == "After-Rank-3: im16.jpg" && L[20] == "After-Inliers-3: 0" && L[21] == "After-MedianError-3: NA");   // row 11 failed
        assert(L[22] == "After-Rank-4: im15.jpg" && L[23] == "After-Inliers-4: 6" && L[24] == "After-MedianError-4: 2.000000");
        assert(L[40] == "After-Rank-10: im9.jpg");
        assert(L[43] == "Before-Recall@5: 0.000000" && L[44] == "Before-Recall@10: 0.200000" && L[45] == "Before-AP@10: 0.020000");
        assert(L[46] == "After-Recall@5: 0.400000" && L[47] == "After-Recall@10: 0.400000" && L[48] == "After-AP@10: 0.400000");

        // the second query has only 2 candidates: missing positions
        assert(L[49] == "Query: i_b" && L[50] == "Candidates: 2");
        assert(L[51] == "Before-Rank-1: im10.jpg" && L[52] == "Before-Rank-2: im9.jpg" && L[53] == "Before-Rank-3: -");
        assert(L[60] == "Before-Rank-10: -");
        assert(L[61] == "After-Rank-1: im9.jpg" && L[62] == "After-Inliers-1: 8" && L[63] == "After-MedianError-1: 3.000000");
        assert(L[64] == "After-Rank-2: im10.jpg" && L[65] == "After-Inliers-2: 0" && L[66] == "After-MedianError-2: NA");
        assert(L[67] == "After-Rank-3: -" && L[68] == "After-Inliers-3: 0" && L[69] == "After-MedianError-3: NA");
        assert(L[88] == "After-Rank-10: -" && L[90] == "After-MedianError-10: NA");

        const std::vector<std::string> tail(L.end() - 12, L.end());
        const std::vector<std::string> expect = {
            "MeanBeforeRecall@5: 0.100000",   "MeanBeforeRecall@10: 0.200000", "MeanBeforeMAP@10: 0.110000",
            "MeanAfterRecall@5: 0.200000",    "MeanAfterRecall@10: 0.200000",  "MeanAfterMAP@10: 0.200000",
            "AverageCandidateTimeMs: 3.000000", "AverageVerificationTimeMs: 75.000000",
            "AverageTotalTimeMs: 78.000000",  "ValidHomographyRate: 0.200000",
            "AccurateHomographyRate5px: 0.100000", "MeanCornerErrorPx: 4.000000",
        };
        assert(tail == expect);
    }
    { // a failure never shows inliers or a median, even if the fields were left set
        auto r = two_queries();
        r[1].after[1].inliers = 77;
        r[1].after[1].median_error = 0.25;
        std::ostringstream out;
        write_verify_output(out, "X", r, db, 10);
        const auto L = lines_of(out.str());
        assert(L[65] == "After-Inliers-2: 0" && L[66] == "After-MedianError-2: NA");
    }
    { // no valid homography at all: MeanCornerErrorPx NA, rates 0
        auto r = two_queries();
        for (auto& q : r) for (auto& p : q.pairs) p = pair(p.row, false, false, 0);
        std::ostringstream out;
        write_verify_output(out, "X", r, db, 10);
        const auto L = lines_of(out.str());
        assert(L.back() == "MeanCornerErrorPx: NA");
        assert(L[L.size() - 3] == "ValidHomographyRate: 0.000000");
    }
    { // a bad row writes nothing
        auto r = two_queries();
        r[1].after[0].row = 99;
        std::ostringstream out;
        bool threw = false;
        try { write_verify_output(out, "X", r, db, 10); } catch (const std::out_of_range&) { threw = true; }
        assert(threw && out.str().empty());
        r = two_queries();
        r[0].before[3] = 12;
        threw = false;
        try { write_verify_output(out, "X", r, db, 10); } catch (const std::out_of_range&) { threw = true; }
        assert(threw && out.str().empty());
    }
    { // after must hold every candidate exactly once in count
        auto r = two_queries();
        r[0].after.pop_back();
        std::ostringstream out;
        bool threw = false;
        try { write_verify_output(out, "X", r, db, 10); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw && out.str().empty());
    }
    { // the file has the same text, and a failed write keeps the old file
        const fs::path dir = fs::temp_directory_path() / ("verify_output_test_" + std::to_string(::getpid()));
        fs::remove_all(dir);
        fs::create_directories(dir);
        const fs::path p = dir / "results.txt";
        std::ostringstream out;
        write_verify_output(out, "LSH", results, db, 10);
        const VerifySummary s = write_verify_output_file(p.string(), "LSH", results, db, 10);
        assert(slurp(p) == out.str() && s.queries == 2);
        assert(!fs::exists(dir / "results.txt.tmp"));

        auto bad = two_queries();
        bad[0].after[0].row = 1000;
        bool threw = false;
        try { write_verify_output_file(p.string(), "LSH", bad, db, 10); } catch (const std::out_of_range&) { threw = true; }
        assert(threw && slurp(p) == out.str());
        fs::remove_all(dir);
    }
    { // empty run: only the method and the summary
        std::ostringstream out;
        write_verify_output(out, "Exact Search", {}, db, 50);
        const auto L = lines_of(out.str());
        assert(L.size() == 13 && L[0] == "Exact Search" && L[1] == "MeanBeforeRecall@5: 0.000000");
    }
    return 0;
}