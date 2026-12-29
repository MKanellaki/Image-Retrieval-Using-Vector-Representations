#include "run.hpp"

#include <cstdio>
#include <iostream>
#include <stdexcept>

#include "args.hpp"

namespace image_search {

namespace {

// The configuration of the experiment, on stderr
void log_args(const RunArgs& args) {
    const VerifyOptions& v = args.verify;
    std::fprintf(stderr, "[run] mode = %s, set = %s, cache = %s, out = %s\n", mode_name(args.mode),
                 args.query_set == Split::Validation ? "validation" : "test", args.cache_dir.c_str(),
                 args.out_dir.c_str());
    if(args.mode == RunMode::Retrieval) {
        std::fprintf(stderr, "[run] repr = %s, method = %s, D = %zu, C = %zu\n", repr_name(args.repr),
                     method_name(args.method), args.D, v.C);
    }
    std::fprintf(stderr, "[run] rho = %g, tau = %g, T = %d, p = %g, adaptive = %d, seed = %lu, device = %s\n",
                 v.rho, v.tau, v.T, v.p, v.adaptive ? 1 : 0, static_cast<unsigned long>(args.seed),
                 device_name(args.device));
}

}  // namespace

int run_command(const std::string& program, const std::vector<std::string>& tokens) {
    RunArgs args;
    try {
        args = parse_run_args(tokens);
    } catch (const ArgsError& e) {
        std::cerr << program << " run: " << e.what() << "\n\n" << run_usage(program);
        return 2;
    }
    if(args.help) {
        std::cout << run_usage(program);
        return 0;
    }
    log_args(args);

    // Step 2 goes here: load the cache, then check_vector_dimension(args, vectors.cols())
    throw std::runtime_error("run: loading the cache is not implemented yet");
}

}  // namespace image_search