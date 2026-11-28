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

const std::string kBase = "-hp hp -mir mir -split split.txt -vocab 256 -D 1000 -set validation -o out.txt ";

Args V(const std::string& s) { return parse_args(words(kBase + s), Program::Verify); }
Args S(const std::string& s) { return parse_args(words(kBase + s), Program::Search); }

// throws ArgsError whose message contains `part`
template <class F>
bool fails(F&& f, const std::string& part = "") {
    try { f(); } catch (const ArgsError& e) { return std::string(e.what()).find(part) != std::string::npos; }
    return false;
}
bool bad_verify(const std::string& s, const std::string& part = "") { return fails([&] { V(s); }, part); }
}  // namespace

int main() {
    { // defaults of the spec
        const Args a = V("-exact");
        assert(a.program == Program::Verify);
        assert(a.verify.C == 50 && a.verify.rho == 0.8 && a.verify.tau == 3.0);
        assert(a.verify.T == 2000 && a.verify.p == 0.99 && a.verify.adaptive);
        assert(S("-exact").program == Program::Search);
        assert(parse_args(words(kBase + "-exact")).program == Program::Search);   // default
    }
    { // the spec's example command, every value read
        const Args a = parse_args(words(
            "-hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D 10000 "
            "-set validation -ivfflat -kclusters 16 -nprobe 5 -C 50 -rho 0.8 -tau 3 "
            "-T 2000 -p 0.99 -adaptive 1 -seed 1 -o results.txt"), Program::Verify);
        assert(a.method == Method::IVFFlat && a.ivfflat.kclusters && *a.ivfflat.kclusters == 16);
        assert(a.ivfflat.nprobe == 5 && a.D == 10000 && a.output == "results.txt");
        assert(a.verify.C == 50 && a.verify.rho == 0.8 && a.verify.tau == 3.0);
        assert(a.verify.T == 2000 && a.verify.p == 0.99 && a.verify.adaptive && a.seed == 1);
    }
    { // other values, any order, with every method
        const Args a = V("-C 100 -adaptive 0 -lsh -rho 0.7 -k 6 -tau 1.5 -p 0.95 -T 500");
        assert(a.method == Method::LSH && a.lsh.k == 6);
        assert(a.verify.C == 100 && a.verify.rho == 0.7 && a.verify.tau == 1.5);
        assert(a.verify.T == 500 && a.verify.p == 0.95 && !a.verify.adaptive);
        assert(V("-C 10 -hypercube -M 2000").verify.C == 10);
        assert(V("-ivfpq -kclusters 100 -M 32 -C 20").ivfpq.M == 32);
        assert(V("-T 1 -exact").verify.T == 1);
    }
    { // -kclusters is required for IVF in verify, still optional in search
        assert(bad_verify("-ivfflat", "-kclusters is required for -ivfflat"));
        assert(bad_verify("-ivfpq -nprobe 3", "-kclusters is required for -ivfpq"));
        assert(bad_verify("-ivfflat -kclusters 0", "-kclusters"));
        assert(!S("-ivfflat").ivfflat.kclusters);
        assert(!S("-ivfpq").ivfpq.kclusters);
        assert(*V("-ivfflat -kclusters 1").ivfflat.kclusters == 1);
    }
    { // bad values
        assert(bad_verify("-exact -C 9", "-C"));
        assert(bad_verify("-exact -C 0", "-C"));
        assert(bad_verify("-exact -C -5", "-C"));
        assert(bad_verify("-exact -C 2.5", "-C"));
        assert(bad_verify("-exact -rho 1", "-rho"));
        assert(bad_verify("-exact -rho 0", "-rho"));
        assert(bad_verify("-exact -rho 1.2", "-rho"));
        assert(bad_verify("-exact -rho x", "-rho"));
        assert(bad_verify("-exact -tau 0", "-tau"));
        assert(bad_verify("-exact -tau nan", "-tau"));
        assert(bad_verify("-exact -T 0", "-T"));
        assert(bad_verify("-exact -p 1", "-p"));
        assert(bad_verify("-exact -p 0", "-p"));
        assert(bad_verify("-exact -adaptive 2", "-adaptive"));
        assert(bad_verify("-exact -adaptive true", "-adaptive"));
        assert(bad_verify("-exact -C 50 -C 60", "given twice"));
        assert(bad_verify("-exact -rho", "-rho: missing value"));
        assert(bad_verify("-exact -C -rho 0.8", "-C: missing value"));
    }
    { // search does not know the verify options
        for (const char* opt : {"-C 50", "-rho 0.8", "-tau 3", "-T 2000", "-p 0.99", "-adaptive 1"})
            assert(fails([&] { S(std::string("-exact ") + opt); }, "unknown option"));
        // and its behaviour is unchanged: a value that looks like a verify option is a value
        assert(S("-exact").output == "out.txt");
    }
    { // shared and method checks still apply in verify
        assert(bad_verify("", "no search method"));
        assert(bad_verify("-exact -nprobe 3", "not an option of -exact"));
        assert(fails([&] { parse_args(words("-exact -C 50"), Program::Verify); }, "missing required"));
    }
    { // help and usage
        assert(parse_args(words("-C 3 -help"), Program::Verify).help);
        const std::string uv = usage("verify", Program::Verify), us = usage("search");
        assert(uv.find("-C 50") != std::string::npos && uv.find("-adaptive 1") != std::string::npos);
        assert(uv.find("-kclusters <int>") != std::string::npos);
        assert(us.find("-C 50") == std::string::npos && us.find("ceil(sqrt(n))") != std::string::npos);
    }
    return 0;
}