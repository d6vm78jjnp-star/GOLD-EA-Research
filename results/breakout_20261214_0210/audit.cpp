#define BREAKOUT_AUDIT
#include "study.cpp"

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto prices = read(argv[1]);
  std::string directory = argv[2];
  std::ifstream input(directory + "/selected.csv");
  std::string line;
  std::getline(input, line);
  std::ofstream result(directory + "/prefix_audit.csv");
  result << "label,prefix,signals,match\n";
  while (std::getline(input, line)) {
    auto comma = line.find(',');
    auto label = line.substr(0, comma);
    Rule rule{};
    if (std::sscanf(line.substr(comma + 1).c_str(),
                    "%d,%d,%d,%d,%d,%lf,%lf,%lf", &rule.tf, &rule.family,
                    &rule.lookback, &rule.filter, &rule.hold, &rule.compression,
                    &rule.stop, &rule.reward) != 8)
      throw std::runtime_error("Invalid selected configuration");
    auto full = generate(prices, aggregate(prices, rule.tf),
                         aggregate(prices, 60), rule);
    for (int count : {25000, 350000, 1100000, 1850000}) {
      std::vector<Bar> prefix(prices.begin(), prices.begin() + count);
      auto actual = generate(prefix, aggregate(prefix, rule.tf),
                             aggregate(prefix, 60), rule);
      std::vector<Signal> expected;
      for (const auto &signal : full)
        if (signal.minute < count)
          expected.push_back(signal);
      assert(actual.size() == expected.size());
      for (size_t i = 0; i < actual.size(); i++) {
        assert(actual[i].minute == expected[i].minute);
        assert(actual[i].side == expected[i].side);
        assert(actual[i].atr == expected[i].atr);
      }
      result << label << "," << count << "," << actual.size() << ",true\n";
    }
  }
  std::cout << "16 signal-prefix comparisons passed\n";
}
