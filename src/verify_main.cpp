// ./verify: the retrieval of ./search for C candidates, then geometric verification
// (SIFT matching + RANSAC) of every candidate and reranking by inliers
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "args.hpp"
#include "bow_pipeline.hpp"
#include "dataset.hpp"
#include "feature_store.hpp"
#include "features.hpp"
#include "homography_eval.hpp"
#include "metrics.hpp"
#include "rerank.hpp"
#include "search_index.hpp"
#include "verify_output.hpp"

using namespace image_search;
namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;

constexpr unsigned kThreads = 4;                       // same as ./search (memory)
const std::string kFeatureDir = "cache/features";      // the feature store

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// "v_bird/1" -> "v_bird"
std::string sequence_of(const std::string& id) {
    const auto slash = id.find('/');
    if(slash == std::string::npos || slash == 0)
        throw std::runtime_error("query id '" + id + "' is not <sequence>/<n>");
    return id.substr(0, slash);
}

Category category_of(const std::string& sequence) {
    if(sequence.rfind("i_", 0) == 0) return Category::Illumination;
    if(sequence.rfind("v_", 0) == 0) return Category::Viewpoint;
    throw std::runtime_error("sequence '" + sequence + "' must start with 'i_' or 'v_'");
}

// The image file of an id, with the layout of dataset.cpp:
// "v_bird/2" -> <hp>/v_bird/2.ppm, "im123.jpg" -> <mir>/im123.jpg
ImageRef with_path(const std::string& id, const Args& args) {
    if(id.find('/') != std::string::npos)
        return {id, (fs::path(args.hp_dir) / (id + ".ppm")).string()};
    return {id, (fs::path(args.mir_dir) / id).string()};
}

void print_summary(const char* label, const VerifySummary& s) {
    std::fprintf(stderr,
                 "[verify]   %-13s %3zu queries  before R@5 %.4f R@10 %.4f mAP@10 %.4f | "
                 "matches R@5 %.4f R@10 %.4f mAP@10 %.4f | after R@5 %.4f R@10 %.4f mAP@10 %.4f\n",
                 label, s.queries, s.before.mean_recall5, s.before.mean_recall10, s.before.map10,
                 s.matches.mean_recall5, s.matches.mean_recall10, s.matches.map10,
                 s.after.mean_recall5, s.after.mean_recall10, s.after.map10);
    const HomographySummary& h = s.homography;
    std::fprintf(stderr,
                 "[verify]   %-13s pairs %zu  in Top-C %zu  valid %.4f  accurate 1px %.4f 3px %.4f 5px %.4f  "
                 "mean corner error %s px  | candidate %.2f ms  verification %.2f ms  total %.2f ms  (<C: %zu)\n",
                 label, h.pairs, h.in_top_c, h.rate(h.valid), h.rate(h.accurate1), h.rate(h.accurate3),
                 h.rate(h.accurate5), format_or_na(h.mean_corner_error).c_str(), s.avg_candidate_ms,
                 s.avg_verification_ms, s.avg_total_ms, s.fewer_than_c);
}

VerifySummary summarize_category(const std::vector<VerifyQueryResult>& results, Category which, std::size_t C) {
    std::vector<VerifyQueryResult> subset;
    for(const auto& r : results)
        if(r.category == which) subset.push_back(r);
    return summarize_verify(subset, C);
}

int run(const Args& args) {
    const VerifyOptions& v = args.verify;
    const std::size_t C = v.C;

    // 1. Image vectors, database and index: the same steps and logs as ./search
    BowConfig config;
    config.threads = kThreads;
    config.hp_dir = args.hp_dir;
    config.mir_dir = args.mir_dir;
    config.split_file = args.split_file;
    config.K = args.K;
    config.S = args.S;
    config.seed = args.seed;
    const BowData data = load_or_build_bow_data(config, sift_extractor_factory());

    std::size_t D = args.D;
    const std::size_t available = data.mirflickr.ids.size();
    if(D > available) {
        std::fprintf(stderr,
                     "[verify] warning: -D %zu requested but only %zu valid MIRFlickr images exist "
                     "(%zu skipped for having no SIFT descriptors); using D = %zu\n",
                     D, available, data.mir_skipped, available);
        D = available;
    }
    std::vector<ImageRef> refs;
    Matrix db = make_database(data, args.query_set, D, &refs);
    shuffle_database(db, &refs, args.seed);
    const EncodedImages& queries = queries_for(data, args.query_set);
    if(queries.vectors.cols() != db.cols())
        throw std::runtime_error("query vectors and database vectors have different dimensions");
    std::fprintf(stderr, "[verify] database: %zu rows (%zu HPatches + %zu MIRFlickr), %zu queries, C = %zu\n",
                 db.rows(), db.rows() - D, D, queries.ids.size(), C);

    const auto build_start = Clock::now();
    const SearchFn search = make_search(args, db);
    std::fprintf(stderr, "[verify] %s index built in %.1f ms\n", method_name(args.method), ms_since(build_start));

    // 2. Top-C of every query; only the query() call is timed
    const std::size_t nq = queries.ids.size();
    std::vector<VerifyQueryResult> results(nq);
    for(std::size_t i = 0; i < nq; ++i) {
        const auto t0 = Clock::now();
        results[i].before = search(queries.vectors.row(i), C);
        results[i].candidate_ms = ms_since(t0);
        results[i].sequence = sequence_of(queries.ids[i]);
        results[i].category = category_of(results[i].sequence);
    }

    // 3. Features of the queries and of every candidate (resumable store, not timed)
    std::vector<ImageRef> needed;
    for(const std::string& id : queries.ids) needed.push_back(with_path(id, args));
    std::set<ImageIndex> rows;
    for(const auto& r : results) rows.insert(r.before.begin(), r.before.end());
    for(ImageIndex row : rows) needed.push_back(with_path(refs[row].id, args));
    const auto store_start = Clock::now();
    const std::size_t extracted = build_feature_store(needed, kFeatureDir, sift_feature_factory(), kThreads);
    std::fprintf(stderr, "[verify] features: %zu images needed, %zu extracted now (%.1f s), store %s\n",
                 needed.size(), extracted, ms_since(store_start) / 1000.0, kFeatureDir.c_str());

    const auto ground_truth = load_ground_truth(args.hp_dir, refs);

    // 4. Verification, one query at a time
    for(std::size_t i = 0; i < nq; ++i) {
        VerifyQueryResult& r = results[i];
        const ImageFeatures query = load_features(feature_path(kFeatureDir, queries.ids[i]));
        std::vector<ImageFeatures> candidates;
        candidates.reserve(r.before.size());
        for(ImageIndex row : r.before) candidates.push_back(load_features(feature_path(kFeatureDir, refs[row].id)));

        const auto t0 = Clock::now();
        std::vector<CandidateResult> verified;
        verified.reserve(r.before.size());
        for(std::size_t k = 0; k < r.before.size(); ++k) {
            const RansacParams params{.tau = v.tau, .T_max = v.T, .p = v.p, .adaptive = v.adaptive,
                                      .seed = pair_seed(args.seed, i, r.before[k])};
            CandidateResult c = verify_candidate(query, candidates[k], v.rho, params);
            c.row = r.before[k];
            c.original_rank = k;
            verified.push_back(std::move(c));
        }
        r.after = rerank_by_inliers(verified);
        r.verification_ms = ms_since(t0);

        const auto relevant = relevant_rows(refs, r.sequence);
        r.before_metrics = evaluate_query(r.before, relevant);
        r.after_metrics = evaluate_query(rows_of(r.after), relevant);
        r.matches_metrics = evaluate_query(rows_of(rerank_by_matches(verified)), relevant);
        r.pairs = evaluate_relevant_pairs(verified, relevant, ground_truth, query.width, query.height);

        std::fprintf(stderr, "[verify] query %2zu/%zu %-16s %3zu candidates  AP@10 %.3f -> %.3f  %.0f ms\n",
                     i + 1, nq, r.sequence.c_str(), r.before.size(), r.before_metrics.ap10,
                     r.after_metrics.ap10, r.verification_ms);
    }

    // 5. Output file and the breakdown for the report
    const VerifySummary all = write_verify_output_file(args.output, method_name(args.method), results, refs, C);
    std::fprintf(stderr, "[verify] wrote %s (set = %s, D = %zu, C = %zu, rho = %g, tau = %g, T = %d, p = %g, adaptive = %d)\n",
                 args.output.c_str(), args.query_set == Split::Validation ? "validation" : "test", D, C,
                 v.rho, v.tau, v.T, v.p, v.adaptive ? 1 : 0);
    print_summary("all", all);
    print_summary("illumination", summarize_category(results, Category::Illumination, C));
    print_summary("viewpoint", summarize_category(results, Category::Viewpoint, C));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string program = argc > 0 ? argv[0] : "verify";

    Args args;
    try {
        args = parse_args(argc, argv, Program::Verify);
    } catch (const ArgsError& e) {
        std::cerr << program << ": " << e.what() << "\n\n" << usage(program, Program::Verify);
        return 2;
    }
    if (args.help) {
        std::cout << usage(program, Program::Verify);
        return 0;
    }

    try {
        return run(args);
    } catch (const ArgsError& e) {          // e.g. -kclusters larger than the database
        std::cerr << program << ": " << e.what() << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << program << ": error: " << e.what() << '\n';
        return 1;
    }
}