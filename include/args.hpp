#pragma once
// Command-line parsing for ./search and ./verify run
//
//   ./search -hp <dir> -mir <dir> -split <file> -vocab <K> -D <int>
//            -set <validation|test> -o <file> [-S <int>] [-seed <int>]
//            -exact
//          | -lsh       [-k <int>] [-L <int>] [-w <double>]
//          | -hypercube [-kproj <int>] [-w <double>] [-M <int>] [-probes <int>]
//          | -ivfflat   [-kclusters <int>] [-nprobe <int>]
//          | -ivfpq     [-kclusters <int>] [-nprobe <int>] [-M <int>] [-nbits <int>]
//
//   ./verify run -cache <dir> -split <file> -set <validation|test> -out <dir>
//            [-mode <retrieval|fixed>] [-rho <double>] [-tau <double>] [-T <int>] [-p <double>]
//            [-adaptive <0|1>] [-seed <int>] [-device <auto|cpu|cuda>]
//      and, only with -mode retrieval (the default):
//            -repr <bovw|dino> -D <int> [-C <int>]
//            -exact
//          | -lsh       -k <int> -L <int> -w <double>
//          | -hypercube -k <int> -w <double> -probes <int> -M <int>
//          | -ivfflat   -kclusters <int> -nprobe <int>
//          | -ivfpq     -kclusters <int> -nprobe <int> -m <int> -nbits <int>
//
// Options may come in any order
// Every method option must belong to the method that was given
// Each option may be given at most once
// Anything wrong throws ArgsError with a one-line message.
//
// The method options have defaults in ./search and are all required in ./verify run
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "hypercube.hpp"
#include "lsh.hpp"
#include "types.hpp"

namespace image_search {

class ArgsError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class Method { Exact, LSH, Hypercube, IVFFlat, IVFPQ };

struct IVFFlatOptions {
    std::optional<std::size_t> kclusters;   // unset -> ceil(sqrt(n)), see resolve_kclusters
    std::size_t nprobe = 5;
};

struct IVFPQOptions {
    std::optional<std::size_t> kclusters;   // unset -> ceil(sqrt(n)), see resolve_kclusters
    std::size_t nprobe = 5;
    std::size_t M = 16;                     // sub-vectors (-M in ./search, -m in ./verify run)
    std::size_t nbits = 8;                  // 2^nbits centroids per sub-space
};

// The search method and its options, common to both programs
// Only the chosen method's options are read from the command line, the others keep these
// values. They are the defaults of ./search; parse_run_args always overwrites the chosen ones.
struct IndexOptions {
    Method method = Method::Exact;
    LSHParams lsh;                          // k = 4, L = 5, w = 0.05
    HypercubeParams hypercube{.k = 10, .M = 500, .probes = 10, .w = 0.05};
    IVFFlatOptions ivfflat;
    IVFPQOptions ivfpq;
    std::uint32_t seed = 1;                 // -seed (also copied into lsh.seed and hypercube.seed)
};

// ---------------------------------------------------------------- ./search

struct Args : IndexOptions {
    std::string hp_dir;                     // -hp
    std::string mir_dir;                    // -mir
    std::string split_file;                 // -split
    std::size_t K = 0;                      // -vocab
    std::size_t S = 500;                    // -S
    std::size_t D = 0;                      // -D
    Split query_set = Split::Validation;    // -set
    std::string output;                     // -o

    bool help = false;                      // -h / -help / --help was given; nothing else is checked
};

// `argv[0]` is the program name and is skipped.
Args parse_args(int argc, const char* const* argv);

// The tokens after the program name.
Args parse_args(const std::vector<std::string>& tokens);

std::string usage(const std::string& program);

// ---------------------------------------------------------------- ./verify run

enum class RunMode { Retrieval, Fixed };
enum class Repr { BoVW, Dino };
enum class Device { Auto, Cpu, Cuda };

// Matching and verification options (spec defaults)
struct VerifyOptions {
    std::size_t C = 50;                     // -C: candidates verified per query, at least 10
    double rho = 0.8;                       // -rho: Lowe ratio, in (0, 1)
    double tau = 3.0;                       // -tau: inlier threshold in pixels, > 0
    int T = 2000;                           // -T: maximum RANSAC trials, at least 1
    double p = 0.99;                        // -p: desired probability, in (0, 1)
    bool adaptive = true;                   // -adaptive 0|1
};

struct RunArgs : IndexOptions {
    std::string cache_dir;                  // -cache
    std::string split_file;                 // -split
    std::string out_dir;                    // -out
    Split query_set = Split::Validation;    // -set
    RunMode mode = RunMode::Retrieval;      // -mode
    Device device = Device::Auto;           // -device, for LightGlue
    VerifyOptions verify;

    // Meaningful only when mode == Retrieval, like the inherited method and verify.C
    Repr repr = Repr::BoVW;                 // -repr
    std::size_t D = 0;                      // -D

    bool help = false;                      // -h / -help / --help was given; nothing else is checked
};

// The tokens after "./verify run".
RunArgs parse_run_args(const std::vector<std::string>& tokens);

std::string run_usage(const std::string& program);

// The check of -m that needs the loaded vectors: call it once their dimension is known
// (V for bovw.f32, 384 for dino.f32) and before building the index
// Throws ArgsError if the method is IVFPQ and -m does not divide dim
void check_vector_dimension(const RunArgs& args, std::size_t dim);

// ---------------------------------------------------------------- names and helpers

// The name written as the first line of the output file of ./search
const char* method_name(Method m);

const char* mode_name(RunMode m);       // "retrieval", "fixed"
const char* repr_name(Repr r);          // "bovw", "dino"
const char* device_name(Device d);      // "auto", "cpu", "cuda": the value neural.py expects

// The number of IVF clusters for a database of n vectors: the requested value, or ceil(sqrt(n)) when none was given
// Throws ArgsError if the request exceeds n
std::size_t resolve_kclusters(const std::optional<std::size_t>& requested, std::size_t n);

}  // namespace image_search