#pragma once
// ./verify run: retrieval or fixed pairs, both matchers, geometric verification, output files
#include <string>
#include <vector>

namespace image_search {

// `program` is argv[0], for the messages; `tokens` are the arguments after "run"
// Returns the exit status: 0, or 2 for a bad command line. Any later failure throws.
int run_command(const std::string& program, const std::vector<std::string>& tokens);

}  // namespace image_search