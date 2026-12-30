// ./verify: dispatches to its two commands
//   prepare  extracts the features of every image into the cache (prepare.cpp)
//   run      one experiment on the cached features (run.cpp)
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "args.hpp"
#include "run.hpp"

using namespace image_search;

namespace {

int dispatch(const std::string& program, const std::string& command, const std::vector<std::string>& tokens) {
    if(command == "run") return run_command(program, tokens);
    if(command == "prepare") throw std::runtime_error("prepare is not implemented yet");   // -> prepare_command(program, tokens)
    throw ArgsError("unknown command '" + command + "', expected 'prepare' or 'run'");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string program = argc > 0 ? argv[0] : "verify";
    const std::string help = "usage: " + program + " <prepare|run> [options]\n"
                             "       " + program + " <prepare|run> -help\n";
    if(argc < 2) {
        std::cerr << program << ": no command given\n\n" << help;
        return 2;
    }
    const std::string command = argv[1];
    if(command == "-h" || command == "-help" || command == "--help") {
        std::cout << help;
        return 0;
    }

    try {
        return dispatch(program, command, std::vector<std::string>(argv + 2, argv + argc));
    } catch (const ArgsError& e) {          // e.g. -m does not divide the vector dimension
        std::cerr << program << ": " << e.what() << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << program << ": error: " << e.what() << '\n';
        return 1;
    }
}