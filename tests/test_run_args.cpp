#include <cassert>
#include <sstream>
#include <string>
#include <vector>
#include "args.hpp"
using namespace image_search;

namespace {
std::vector<std::string> words(const std::string& s) {
    std::vector<std::string> v;
    std::istringstream in(s);
    for (std::string w; in >> w;) v.push_back(w);
    return v;
}

const std::string kBase = "-cache cache -split split.txt -set validation -out runs/x ";
const std::string kRetrieval = kBase + "-repr dino -D 1000 ";
const std::string kFixed = kBase + "-mode fixed ";

RunArgs P(const std::string& s) { return parse_run_args(words(s)); }
RunArgs R(const std::string& s) { return P(kRetrieval + s); }

// throws ArgsError whose message contains `part`
template <class F>
bool fails(F&& f, const std::string& part) {
    try { f(); } catch (const ArgsError& e) { return std::string(e.what()).find(part) != std::string::npos; }
    return false;
}
bool bad(const std::string& s, const std::string& part) { return fails([&] { P(s); }, part); }
bool bad_r(const std::string& s, const std::string& part) { return bad(kRetrieval + s, part); }
}  // namespace

int main() {
    { // the retrieval example of the spec, every value read
        const RunArgs a = P("-cache cache -split split.txt -set validation -mode retrieval -repr dino -D 10000 "
                            "-ivfflat -kclusters 16 -nprobe 5 -C 50 -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 "
                            "-seed 1 -device auto -out runs/dino-val");
        assert(a.cache_dir == "cache" && a.split_file == "split.txt" && a.out_dir == "runs/dino-val");
        assert(a.query_set == Split::Validation && a.mode == RunMode::Retrieval && a.repr == Repr::Dino);
        assert(a.D == 10000 && a.method == Method::IVFFlat && *a.ivfflat.kclusters == 16 && a.ivfflat.nprobe == 5);
        assert(a.verify.C == 50 && a.verify.rho == 0.8 && a.verify.tau == 3.0 && a.verify.T == 2000);
        assert(a.verify.p == 0.99 && a.verify.adaptive && a.seed == 1 && a.device == Device::Auto);
    }
    { // the fixed example of the spec
        const RunArgs a = P("-cache cache -split split.txt -set validation -mode fixed -rho 0.8 -tau 3 -T 2000 "
                            "-p 0.99 -adaptive 1 -seed 1 -device auto -out runs/fixed-val");
        assert(a.mode == RunMode::Fixed && a.out_dir == "runs/fixed-val");
    }
    { // defaults
        const RunArgs a = R("-exact");
        assert(a.mode == RunMode::Retrieval && a.device == Device::Auto && a.seed == 1 && a.verify.C == 50);
        assert(a.verify.rho == 0.8 && a.verify.tau == 3.0 && a.verify.T == 2000 && a.verify.p == 0.99 && a.verify.adaptive);
    }
    { // values other than the defaults, any order
        const RunArgs a = P("-lsh -w 0.5 -device cuda -L 7 -set test -k 6 -C 100 -adaptive 0 -out o -repr bovw -seed 42 "
                            "-D 25000 -rho 0.7 -tau 1.5 -T 500 -p 0.95 -split s -cache c");
        assert(a.method == Method::LSH && a.lsh.k == 6 && a.lsh.L == 7 && a.lsh.w == 0.5);
        assert(a.query_set == Split::Test && a.repr == Repr::BoVW && a.D == 25000 && a.device == Device::Cuda);
        assert(a.verify.C == 100 && a.verify.rho == 0.7 && a.verify.tau == 1.5 && a.verify.T == 500);
        assert(a.verify.p == 0.95 && !a.verify.adaptive);
        assert(a.seed == 42 && a.lsh.seed == 42 && a.hypercube.seed == 42);
    }
    { // hypercube takes -k, ivfpq takes -m
        const RunArgs h = R("-hypercube -k 14 -w 0.5 -probes 20 -M 700");
        assert(h.hypercube.k == 14 && h.hypercube.w == 0.5 && h.hypercube.probes == 20 && h.hypercube.M == 700);
        const RunArgs q = R("-ivfpq -kclusters 32 -nprobe 4 -m 48 -nbits 6");
        assert(*q.ivfpq.kclusters == 32 && q.ivfpq.nprobe == 4 && q.ivfpq.M == 48 && q.ivfpq.nbits == 6);
        assert(bad_r("-hypercube -kproj 14 -w 0.5 -probes 20 -M 700", "unknown option '-kproj'"));
        assert(bad_r("-ivfpq -kclusters 32 -nprobe 4 -M 48 -nbits 6", "-M is not an option of -ivfpq"));
        assert(bad_r("-hypercube -k 25 -w 0.5 -probes 20 -M 700", "-k"));
    }
    { // every option of the chosen method is required: drop each one in turn
        const std::vector<std::vector<std::string>> methods = {
            {"-lsh", "-k 4", "-L 5", "-w 0.05"},
            {"-hypercube", "-k 10", "-w 0.05", "-probes 10", "-M 500"},
            {"-ivfflat", "-kclusters 16", "-nprobe 5"},
            {"-ivfpq", "-kclusters 16", "-nprobe 5", "-m 16", "-nbits 8"},
        };
        for (const auto& m : methods) {
            for (std::size_t drop = 0; drop < m.size(); ++drop) {     // 0 drops nothing
                std::string s = m[0];
                for (std::size_t i = 1; i < m.size(); ++i)
                    if (i != drop) s += " " + m[i];
                if (drop == 0) { R(s); continue; }
                const std::string flag = m[drop].substr(0, m[drop].find(' '));
                assert(bad_r(s, "missing required option " + flag + " for " + m[0]));
            }
        }
    }
    { // 1 <= nprobe <= kclusters
        assert(R("-ivfflat -kclusters 5 -nprobe 5").ivfflat.nprobe == 5);
        assert(bad_r("-ivfflat -kclusters 5 -nprobe 6", "-nprobe 6 is larger than -kclusters 5"));
        assert(bad_r("-ivfpq -kclusters 5 -nprobe 6 -m 16 -nbits 8", "-nprobe 6 is larger than -kclusters 5"));
        assert(bad_r("-ivfflat -kclusters 5 -nprobe 0", "-nprobe"));
        assert(bad_r("-ivfflat -kclusters 0 -nprobe 1", "-kclusters"));
    }
    { // -m against the dimension of the loaded vectors
        const std::string pq = "-ivfpq -kclusters 16 -nprobe 5 -nbits 8 -m ";
        check_vector_dimension(R(pq + "48"), 384);
        check_vector_dimension(R(pq + "16"), 384);
        check_vector_dimension(R(pq + "16"), 256);
        assert(fails([&] { check_vector_dimension(R(pq + "48"), 256); }, "-m 48 does not divide"));
        assert(fails([&] { check_vector_dimension(R(pq + "10"), 384); }, "dino vectors (384)"));
        assert(fails([&] { check_vector_dimension(R(pq + "768"), 384); }, "-m 768"));
        check_vector_dimension(R("-exact"), 7);
        check_vector_dimension(P(kFixed), 7);
    }
    { // required options
        assert(bad("-exact -repr dino -D 5", "-cache, -split, -set, -out"));
        assert(bad(kBase + "-repr dino -exact", "missing required option -D for -mode retrieval"));
        assert(bad(kBase + "-D 1000 -exact", "missing required option -repr for -mode retrieval"));
        assert(bad_r("", "no search method"));
        assert(bad_r("-exact -lsh", "more than one method"));
    }
    { // options of prepare are not options of run
        for (const char* s : {"-hp hp", "-mir mir", "-vocab 256", "-S 500", "-batch-size 32", "-o f"})
            assert(bad_r(std::string("-exact ") + s, "unknown option"));
    }
    { // -mode fixed rejects everything that belongs to retrieval
        P(kFixed);
        for (const char* s : {"-exact", "-repr dino", "-D 1000", "-C 50", "-nprobe 5"})
            assert(bad(kFixed + s, "only valid with -mode retrieval"));
    }
    { // bad values
        assert(bad(kBase + "-mode foo", "-mode"));
        assert(bad(kBase + "-repr sift -D 5 -exact", "-repr"));
        assert(bad_r("-exact -device gpu", "-device"));
        assert(bad("-cache c -split s -set train -out o -mode fixed", "-set"));
        assert(bad(kBase + "-repr dino -D 25001 -exact", "-D"));
        for (const char* s : {"-C 9", "-C -5", "-rho 0", "-rho 1", "-rho x", "-tau 0", "-tau nan", "-T 0", "-p 1", "-p 0",
                              "-adaptive 2", "-seed -1"})
            assert(bad_r(std::string("-exact ") + s, words(s)[0] + ":"));
        assert(bad_r("-exact -C 50 -C 60", "given twice"));
        assert(bad_r("-exact -C -rho 0.8", "-C: missing value"));
        assert(bad_r("-exact -nprobe 3", "not an option of -exact"));
        assert(fails([] { parse_run_args({"-cache", "", "-split", "s", "-set", "test", "-out", "o", "-mode", "fixed"}); },
                     "-cache: value is empty"));
    }
    { // help and names
        assert(P("-help").help && P("-C 3 -h").help);
        assert(run_usage("./verify").find("./verify run -cache") != std::string::npos);
        assert(std::string(device_name(Device::Cuda)) == "cuda" && std::string(repr_name(Repr::BoVW)) == "bovw");
        assert(std::string(mode_name(RunMode::Fixed)) == "fixed");
    }
    { // boundary values, and ./search still rejects the options of ./verify run
        assert(R("-exact -C 10").verify.C == 10 && R("-exact -T 1").verify.T == 1);
        assert(bad_r("-exact -C 2.5", "-C:"));
        assert(bad_r("-exact -adaptive true", "-adaptive:"));
        assert(bad_r("-exact -rho", "-rho: missing value"));
        const std::string search = "-hp hp -mir mir -split s -vocab 256 -D 1000 -set test -o f -exact ";
        parse_args(words(search));
        for (const char* s : {"-C 50", "-rho 0.8", "-tau 3", "-T 2000", "-p 0.99", "-adaptive 1", "-cache c", "-repr dino"})
            assert(fails([&] { parse_args(words(search + s)); }, "unknown option"));
    }
    return 0;
}