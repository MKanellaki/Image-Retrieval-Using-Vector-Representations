#include "args.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <map>
#include <system_error>

namespace image_search {

namespace {

constexpr std::size_t kMirFlickrSize = 25000;   // MIRFlickr-25K
constexpr unsigned kMaxKproj = 24;              // the hypercube allocates 2^k buckets
constexpr unsigned kMaxNbits = 16;              // PQ trains 2^nbits centroids per sub-space

using Names = std::vector<std::string>;
using MethodOptions = std::map<std::string, std::vector<Method>>;   // option -> methods that accept it

const std::map<std::string, Method>& method_flags() {
    static const std::map<std::string, Method> m = {
        {"-exact", Method::Exact},     {"-lsh", Method::LSH},
        {"-hypercube", Method::Hypercube},
        {"-ivfflat", Method::IVFFlat}, {"-ivfpq", Method::IVFPQ},
    };
    return m;
}

const char* method_flag(Method m) {
    switch(m) {
        case Method::Exact: return "-exact";
        case Method::LSH: return "-lsh";
        case Method::Hypercube: return "-hypercube";
        case Method::IVFFlat: return "-ivfflat";
        case Method::IVFPQ: return "-ivfpq";
    }
    return "?";
}

// ./search
const Names kSearchShared = {"-hp", "-mir", "-split", "-vocab", "-S", "-D", "-set", "-o", "-seed"};
const Names kSearchRequired = {"-hp", "-mir", "-split", "-vocab", "-D", "-set", "-o"};
const MethodOptions kSearchMethodOptions = {
    {"-k", {Method::LSH}},
    {"-L", {Method::LSH}},
    {"-w", {Method::LSH, Method::Hypercube}},
    {"-kproj", {Method::Hypercube}},
    {"-M", {Method::Hypercube, Method::IVFPQ}},
    {"-probes", {Method::Hypercube}},
    {"-kclusters", {Method::IVFFlat, Method::IVFPQ}},
    {"-nprobe", {Method::IVFFlat, Method::IVFPQ}},
    {"-nbits", {Method::IVFPQ}},
};

// ./verify run
const Names kRunShared = {"-cache", "-split", "-set", "-out", "-mode", "-rho", "-tau",
                          "-T", "-p", "-adaptive", "-seed", "-device"};
const Names kRunRequired = {"-cache", "-split", "-set", "-out"};
const Names kRetrievalOptions = {"-repr", "-D", "-C"};      // only with -mode retrieval
const Names kRetrievalRequired = {"-repr", "-D"};
const MethodOptions kRunMethodOptions = {                   // all required by their method
    {"-k", {Method::LSH, Method::Hypercube}},
    {"-L", {Method::LSH}},
    {"-w", {Method::LSH, Method::Hypercube}},
    {"-probes", {Method::Hypercube}},
    {"-M", {Method::Hypercube}},
    {"-kclusters", {Method::IVFFlat, Method::IVFPQ}},
    {"-nprobe", {Method::IVFFlat, Method::IVFPQ}},
    {"-m", {Method::IVFPQ}},
    {"-nbits", {Method::IVFPQ}},
};

bool contains(const Names& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

bool is_help(const std::string& s) {
    return s == "-h" || s == "-help" || s == "--help";
}

std::string join(const Names& v) {
    std::string out;
    for(const auto& s : v) {
        out += (out.empty() ? "" : ", ") + s;
    }
    return out;
}

// The command line split into the method flag and (option, value) pairs; no value is checked yet
struct RawOptions {
    bool help = false;                              // the rest is incomplete when this is set
    std::optional<Method> method;
    std::map<std::string, std::string> values;

    // nullptr when the option was not given
    const std::string* get(const std::string& flag) const {
        const auto it = values.find(flag);
        return it == values.end() ? nullptr : &it->second;
    }
};

// `value_options` are the options the program knows, each followed by one value
RawOptions split_tokens(const std::vector<std::string>& tokens, const Names& value_options) {
    RawOptions raw;
    for(std::size_t i = 0; i < tokens.size(); ++i) {
        const std::string& t = tokens[i];
        if(is_help(t)) {
            raw.help = true;
            return raw;
        }
        if(const auto it = method_flags().find(t); it != method_flags().end()) {
            if(raw.method && *raw.method == it->second) throw ArgsError(t + " given twice");
            if(raw.method) {
                throw ArgsError(std::string("more than one method given: ") + method_flag(*raw.method) + " and " + t);
            }
            raw.method = it->second;
            continue;
        }
        if(contains(value_options, t)) {
            if(i + 1 >= tokens.size()) throw ArgsError(t + ": missing value");
            const std::string& v = tokens[i + 1];
            if(contains(value_options, v) || method_flags().count(v) || is_help(v)) {
                throw ArgsError(t + ": missing value (next is the option " + v + ")");
            }
            if(raw.values.count(t)) throw ArgsError(t + " given twice");
            raw.values[t] = v;
            ++i;
            continue;
        }
        if(!t.empty() && t[0] == '-') throw ArgsError("unknown option '" + t + "'");
        throw ArgsError("unexpected argument '" + t + "'");
    }
    return raw;
}

Names with_method_options(Names names, const MethodOptions& options) {
    for(const auto& [flag, owners] : options) names.push_back(flag);
    return names;
}

// `context` is appended to the message, e.g. " for -lsh"
void require_options(const RawOptions& raw, const Names& required, const std::string& context = "") {
    Names missing;
    for(const auto& r : required) {
        if(!raw.get(r)) missing.push_back(r);
    }
    if(!missing.empty()) {
        throw ArgsError((missing.size() == 1 ? "missing required option " : "missing required options ") + join(missing) + context);
    }
}

Method require_method(const RawOptions& raw) {
    if(!raw.method) throw ArgsError("no search method given; use one of -exact, -lsh, -hypercube, -ivfflat, -ivfpq");
    return *raw.method;
}

// Every method option that was given must belong to `method`
void check_method_options(const RawOptions& raw, Method method, const MethodOptions& options) {
    for(const auto& [flag, value] : raw.values) {
        const auto it = options.find(flag);
        if(it == options.end()) continue;           // not a method option
        const auto& owners = it->second;
        if(std::find(owners.begin(), owners.end(), method) != owners.end()) continue;
        Names names;
        for(Method m : owners) names.emplace_back(method_flag(m));
        throw ArgsError(flag + " is not an option of " + method_flag(method) + " (it belongs to " + join(names) + ")");
    }
}

// A non-negative decimal integer in [lo, hi]. No sign, spaces or trailing characters.
std::uint64_t parse_uint(const std::string& flag, const std::string& value, std::uint64_t lo, std::uint64_t hi) {
    std::uint64_t x = 0;
    const char* first = value.data();
    const char* last = first + value.size();
    const auto [end, ec] = std::from_chars(first, last, x);
    const bool digits_only = !value.empty() && std::isdigit(static_cast<unsigned char>(value[0]));
    if(ec == std::errc::result_out_of_range && digits_only && end == last){
        throw ArgsError(flag + ": value " + value + " is too large (at most " + std::to_string(hi) + ")");
    }
    if(ec != std::errc() || end != last || !digits_only) {
        const std::string want = lo == 0 ? "a non-negative integer" : "a positive integer";
        throw ArgsError(flag + ": expected " + want + ", got '" + value + "'");
    }
    if(x < lo) throw ArgsError(flag + ": must be at least " + std::to_string(lo) + ", got " + value);
    if(x > hi) throw ArgsError(flag + ": must be at most " + std::to_string(hi) + ", got " + value);
    return x;
}

int parse_int(const std::string& flag, const std::string& value, int lo, int hi = INT_MAX) {
    return static_cast<int>(parse_uint(flag, value, static_cast<std::uint64_t>(lo), static_cast<std::uint64_t>(hi)));
}

std::size_t parse_size(const std::string& flag, const std::string& value, std::size_t lo, std::size_t hi = SIZE_MAX) {
    return static_cast<std::size_t>(parse_uint(flag, value, lo, hi));
}

std::uint32_t parse_seed(const std::string& value) {
    return static_cast<std::uint32_t>(parse_uint("-seed", value, 0, UINT32_MAX));
}

// A finite double > 0.
double parse_positive_double(const std::string& flag, const std::string& value) {
    const bool starts_ok = !value.empty() && !std::isspace(static_cast<unsigned char>(value[0]));
    char* end = nullptr;
    errno = 0;
    const double x = starts_ok ? std::strtod(value.c_str(), &end) : 0.0;
    if(!starts_ok || end != value.c_str() + value.size() || errno == ERANGE || !std::isfinite(x)){
        throw ArgsError(flag + ": expected a number, got '" + value + "'");
    }
    if(!(x > 0.0)) throw ArgsError(flag + ": must be greater than 0, got " + value);
    return x;
}

// A finite double strictly between 0 and 1
double parse_open_unit(const std::string& flag, const std::string& value) {
    const double x = parse_positive_double(flag, value);
    if(!(x < 1.0)) throw ArgsError(flag + ": must be less than 1, got " + value);
    return x;
}

bool parse_bool01(const std::string& flag, const std::string& value) {
    if(value == "0") return false;
    if(value == "1") return true;
    throw ArgsError(flag + ": expected 0 or 1, got '" + value + "'");
}

// A required option holding a path
std::string parse_path(const RawOptions& raw, const std::string& flag) {
    const std::string& value = *raw.get(flag);
    if(value.empty()) throw ArgsError(flag + ": value is empty");
    return value;
}

Split parse_set(const std::string& value) {
    if (value == "validation") return Split::Validation;
    if (value == "test") return Split::Test;
    throw ArgsError("-set: expected 'validation' or 'test', got '" + value + "'");
}

RunMode parse_mode(const std::string& value) {
    if(value == "retrieval") return RunMode::Retrieval;
    if(value == "fixed") return RunMode::Fixed;
    throw ArgsError("-mode: expected 'retrieval' or 'fixed', got '" + value + "'");
}

Repr parse_repr(const std::string& value) {
    if(value == "bovw") return Repr::BoVW;
    if(value == "dino") return Repr::Dino;
    throw ArgsError("-repr: expected 'bovw' or 'dino', got '" + value + "'");
}

Device parse_device(const std::string& value) {
    if(value == "auto") return Device::Auto;
    if(value == "cpu") return Device::Cpu;
    if(value == "cuda") return Device::Cuda;
    throw ArgsError("-device: expected 'auto', 'cpu' or 'cuda', got '" + value + "'");
}

void check_nprobe(std::size_t nprobe, std::size_t kclusters) {
    if(nprobe > kclusters) {
        throw ArgsError("-nprobe " + std::to_string(nprobe) + " is larger than -kclusters " + std::to_string(kclusters));
    }
}

// The part of ./verify run that exists only with -mode retrieval
void parse_retrieval_options(const RawOptions& raw, RunArgs& args) {
    require_options(raw, kRetrievalRequired, " for -mode retrieval");
    args.method = require_method(raw);
    check_method_options(raw, args.method, kRunMethodOptions);

    Names required;
    for(const auto& [flag, owners] : kRunMethodOptions) {
        if(std::find(owners.begin(), owners.end(), args.method) != owners.end()) required.push_back(flag);
    }
    require_options(raw, required, std::string(" for ") + method_flag(args.method));

    args.repr = parse_repr(*raw.get("-repr"));
    args.D = parse_size("-D", *raw.get("-D"), 0, kMirFlickrSize);
    if(const auto* v = raw.get("-C")) args.verify.C = parse_size("-C", *v, 10);

    // Every option read below is present: require_options has just checked it
    switch(args.method) {
        case Method::Exact:
            break;
        case Method::LSH:
            args.lsh.k = parse_int("-k", *raw.get("-k"), 1);
            args.lsh.L = parse_int("-L", *raw.get("-L"), 1);
            args.lsh.w = parse_positive_double("-w", *raw.get("-w"));
            break;
        case Method::Hypercube:
            args.hypercube.k = parse_int("-k", *raw.get("-k"), 1, kMaxKproj);
            args.hypercube.w = parse_positive_double("-w", *raw.get("-w"));
            args.hypercube.probes = parse_int("-probes", *raw.get("-probes"), 1);
            args.hypercube.M = parse_int("-M", *raw.get("-M"), 1);
            break;
        case Method::IVFFlat:
            args.ivfflat.kclusters = parse_size("-kclusters", *raw.get("-kclusters"), 1);
            args.ivfflat.nprobe = parse_size("-nprobe", *raw.get("-nprobe"), 1);
            check_nprobe(args.ivfflat.nprobe, *args.ivfflat.kclusters);
            break;
        case Method::IVFPQ:
            args.ivfpq.kclusters = parse_size("-kclusters", *raw.get("-kclusters"), 1);
            args.ivfpq.nprobe = parse_size("-nprobe", *raw.get("-nprobe"), 1);
            args.ivfpq.M = parse_size("-m", *raw.get("-m"), 1);
            args.ivfpq.nbits = parse_size("-nbits", *raw.get("-nbits"), 1, kMaxNbits);
            check_nprobe(args.ivfpq.nprobe, *args.ivfpq.kclusters);
            break;
    }
}

// -mode fixed has no retrieval, so an option of it is a mistake and not something to ignore
void reject_retrieval_options(const RawOptions& raw) {
    Names given;
    if(raw.method) given.emplace_back(method_flag(*raw.method));
    for(const auto& [flag, value] : raw.values) {
        if(contains(kRetrievalOptions, flag) || kRunMethodOptions.count(flag)) given.push_back(flag);
    }
    if(!given.empty()) throw ArgsError("only valid with -mode retrieval: " + join(given));
}

}  // namespace

const char* method_name(Method m) {
    switch (m) {
        case Method::Exact: return "Exact Search";
        case Method::LSH: return "LSH";
        case Method::Hypercube: return "Hypercube";
        case Method::IVFFlat: return "IVFFlat";
        case Method::IVFPQ: return "IVFPQ";
    }
    return "?";
}

const char* mode_name(RunMode m) {
    switch(m) {
        case RunMode::Retrieval: return "retrieval";
        case RunMode::Fixed: return "fixed";
    }
    return "?";
}

const char* repr_name(Repr r) {
    switch(r) {
        case Repr::BoVW: return "bovw";
        case Repr::Dino: return "dino";
    }
    return "?";
}

const char* device_name(Device d) {
    switch(d) {
        case Device::Auto: return "auto";
        case Device::Cpu: return "cpu";
        case Device::Cuda: return "cuda";
    }
    return "?";
}

std::string usage(const std::string& program) {
    return "usage: " + program +
           " -hp <dir> -mir <dir> -split <file> -vocab <K> -D <int>\n"
           "       -set <validation|test> -o <file> [-S <int>] [-seed <int>] <method>\n"
           "\n"
           "shared defaults: -S 500, -seed 1 (the others are required)\n"
           "\n"
           "methods (exactly one):\n"
           "  -exact\n"
           "  -lsh        [-k 4] [-L 5] [-w 0.05]\n"
           "  -hypercube  [-kproj 10] [-w 0.05] [-M 500] [-probes 10]\n"
           "  -ivfflat    [-kclusters ceil(sqrt(n))] [-nprobe 5]\n"
           "  -ivfpq      [-kclusters ceil(sqrt(n))] [-nprobe 5] [-M 16] [-nbits 8]\n";
}

std::string run_usage(const std::string& program) {
    return "usage: " + program +
           " run -cache <dir> -split <file> -set <validation|test> -out <dir>\n"
           "       [-mode retrieval|fixed] [-rho 0.8] [-tau 3] [-T 2000] [-p 0.99] [-adaptive 1]\n"
           "       [-seed 1] [-device auto|cpu|cuda]\n"
           "       with -mode retrieval (default): -repr <bovw|dino> -D <int> [-C 50] <method>\n"
           "\n"
           "methods (exactly one, all of its options are required):\n"
           "  -exact\n"
           "  -lsh        -k <int> -L <int> -w <double>\n"
           "  -hypercube  -k <int> -w <double> -probes <int> -M <int>\n"
           "  -ivfflat    -kclusters <int> -nprobe <int>\n"
           "  -ivfpq      -kclusters <int> -nprobe <int> -m <int> -nbits <int>\n"
           "\n"
           "-C candidates (>= 10), -rho Lowe ratio in (0,1), -tau inlier threshold in pixels,\n"
           "-T maximum RANSAC trials, -p desired probability in (0,1), -adaptive 0|1 adaptive\n"
           "trial limit, nprobe <= kclusters, -m must divide the vector dimension\n";
}

Args parse_args(int argc, const char* const* argv) {
    std::vector<std::string> tokens;
    for(int i = 1; i < argc; ++i) {
        tokens.emplace_back(argv[i]);
    }
    return parse_args(tokens);
}

Args parse_args(const std::vector<std::string>& tokens) {
    Args args;
    const RawOptions raw = split_tokens(tokens, with_method_options(kSearchShared, kSearchMethodOptions));
    if(raw.help) {
        args.help = true;
        return args;
    }

    // A method, the required shared options, and only that method's options
    args.method = require_method(raw);
    require_options(raw, kSearchRequired);
    check_method_options(raw, args.method, kSearchMethodOptions);

    // Values
    args.hp_dir = parse_path(raw, "-hp");
    args.mir_dir = parse_path(raw, "-mir");
    args.split_file = parse_path(raw, "-split");
    args.output = parse_path(raw, "-o");
    args.K = parse_size("-vocab", *raw.get("-vocab"), 1);
    args.D = parse_size("-D", *raw.get("-D"), 0, kMirFlickrSize);
    args.query_set = parse_set(*raw.get("-set"));
    if(const auto* v = raw.get("-S")) args.S = parse_size("-S", *v, 1);
    if(const auto* v = raw.get("-seed")) args.seed = parse_seed(*v);

    switch (args.method) {
        case Method::Exact:
            break;
        case Method::LSH:
            if (const auto* v = raw.get("-k")) args.lsh.k = parse_int("-k", *v, 1);
            if (const auto* v = raw.get("-L")) args.lsh.L = parse_int("-L", *v, 1);
            if (const auto* v = raw.get("-w")) args.lsh.w = parse_positive_double("-w", *v);
            break;
        case Method::Hypercube:
            if (const auto* v = raw.get("-kproj")) args.hypercube.k = parse_int("-kproj", *v, 1, kMaxKproj);
            if (const auto* v = raw.get("-w")) args.hypercube.w = parse_positive_double("-w", *v);
            if (const auto* v = raw.get("-M")) args.hypercube.M = parse_int("-M", *v, 1);
            if (const auto* v = raw.get("-probes")) args.hypercube.probes = parse_int("-probes", *v, 1);
            break;
        case Method::IVFFlat:
            if (const auto* v = raw.get("-kclusters")) args.ivfflat.kclusters = parse_size("-kclusters", *v, 1);
            if (const auto* v = raw.get("-nprobe")) args.ivfflat.nprobe = parse_size("-nprobe", *v, 1);
            break;
        case Method::IVFPQ:
            if (const auto* v = raw.get("-kclusters")) args.ivfpq.kclusters = parse_size("-kclusters", *v, 1);
            if (const auto* v = raw.get("-nprobe")) args.ivfpq.nprobe = parse_size("-nprobe", *v, 1);
            if (const auto* v = raw.get("-M")) args.ivfpq.M = parse_size("-M", *v, 1);
            if (const auto* v = raw.get("-nbits")) args.ivfpq.nbits = parse_size("-nbits", *v, 1, kMaxNbits);
            if (args.K % args.ivfpq.M != 0)
                throw ArgsError("-ivfpq: -vocab " + std::to_string(args.K) + " is not divisible by -M " +
                                std::to_string(args.ivfpq.M));
            break;
    }

    args.lsh.seed = args.seed;
    args.hypercube.seed = args.seed;
    return args;
}

RunArgs parse_run_args(const std::vector<std::string>& tokens) {
    RunArgs args;
    Names known = with_method_options(kRunShared, kRunMethodOptions);
    known.insert(known.end(), kRetrievalOptions.begin(), kRetrievalOptions.end());
    const RawOptions raw = split_tokens(tokens, known);
    if(raw.help) {
        args.help = true;
        return args;
    }

    require_options(raw, kRunRequired);
    args.cache_dir = parse_path(raw, "-cache");
    args.split_file = parse_path(raw, "-split");
    args.out_dir = parse_path(raw, "-out");
    args.query_set = parse_set(*raw.get("-set"));

    if(const auto* v = raw.get("-mode")) args.mode = parse_mode(*v);
    if(const auto* v = raw.get("-rho")) args.verify.rho = parse_open_unit("-rho", *v);
    if(const auto* v = raw.get("-tau")) args.verify.tau = parse_positive_double("-tau", *v);
    if(const auto* v = raw.get("-T")) args.verify.T = parse_int("-T", *v, 1);
    if(const auto* v = raw.get("-p")) args.verify.p = parse_open_unit("-p", *v);
    if(const auto* v = raw.get("-adaptive")) args.verify.adaptive = parse_bool01("-adaptive", *v);
    if(const auto* v = raw.get("-seed")) args.seed = parse_seed(*v);
    if(const auto* v = raw.get("-device")) args.device = parse_device(*v);

    if(args.mode == RunMode::Retrieval) {
        parse_retrieval_options(raw, args);
    } else {
        reject_retrieval_options(raw);
    }

    args.lsh.seed = args.seed;
    args.hypercube.seed = args.seed;
    return args;
}

void check_vector_dimension(const RunArgs& args, std::size_t dim) {
    if(args.mode != RunMode::Retrieval || args.method != Method::IVFPQ) return;
    if(dim % args.ivfpq.M != 0) {
        throw ArgsError("-m " + std::to_string(args.ivfpq.M) + " does not divide the dimension of the " +
                        repr_name(args.repr) + " vectors (" + std::to_string(dim) + ")");
    }
}

std::size_t resolve_kclusters(const std::optional<std::size_t>& requested, std::size_t n) {
    if(n == 0) throw ArgsError("-kclusters: the database is empty");
    if(requested) {
        if(*requested > n) {
            throw ArgsError("-kclusters " + std::to_string(*requested) + " is larger than the database (n = " + std::to_string(n) + ")");
        }
        return *requested;
    }
    // ceil(sqrt(n)) in integers: the smallest c with c * c >= n
    std::size_t c = static_cast<std::size_t>(std::sqrt(static_cast<double>(n)));
    while (c * c < n) ++c;
    while (c > 1 && (c - 1) * (c - 1) >= n) --c;
    return c;
}

}  // namespace image_search