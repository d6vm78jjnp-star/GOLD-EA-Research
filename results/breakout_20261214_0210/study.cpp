#define main unusedResearchMain
#include "simulator.hpp"
#undef main

struct Rule {
  int tf, family, lookback, filter, hold;
  double compression, stop, reward;
};
struct Ranked {
  Rule rule;
  double minimumPF = -1, totalNet = -1;
  int count = 0;
};
std::vector<Signal> generate(const std::vector<Bar> &prices,
                             const std::vector<Candle> &bars,
                             const std::vector<Candle> &hour,
                             const Rule &rule) {
  std::vector<double> ranges(bars.size() + 1);
  for (size_t i = 0; i < bars.size(); i++) {
    double prior = i ? bars[i - 1].close : bars[i].open;
    ranges[i + 1] = ranges[i] + std::max({bars[i].high - bars[i].low,
                                          std::abs(bars[i].high - prior),
                                          std::abs(bars[i].low - prior)});
  }
  std::vector<Signal> signals;
  int hourly = 0, pending = 0, pendingAt = 0;
  double level = 0;
  for (int i = 60; i + 1 < (int)bars.size(); i++) {
    const auto &bar = bars[i];
    const auto &next = bars[i + 1];
    Time asOf = bar.time + rule.tf * 60;
    while (hourly + 1 < (int)hour.size() &&
           hour[hourly + 1].time + 3600 <= asOf)
      hourly++;
    if (next.time != asOf || prices[next.first].time != asOf ||
        bar.last - bar.first + 1 < std::max(1, rule.tf * 8 / 10) ||
        bar.atr <= 0 ||
        bars[i - rule.lookback].time !=
            bar.time - rule.lookback * rule.tf * 60) {
      pending = 0;
      continue;
    }
    bool up = true, down = true;
    if (rule.filter) {
      if (hourly < 30 || hour[hourly].time + 3600 > asOf ||
          asOf - hour[hourly].time >= 7200) {
        pending = 0;
        continue;
      }
      up = hour[hourly].close > hour[hourly].ema &&
           hour[hourly].ema > hour[hourly - 3].ema;
      down = hour[hourly].close < hour[hourly].ema &&
             hour[hourly].ema < hour[hourly - 3].ema;
    }
    if (pending && i - pendingAt > 6)
      pending = 0;
    if (rule.family == 1 && pending) {
      bool buy = pending == 1;
      bool failed =
          buy ? bar.close < level - bar.atr : bar.close > level + bar.atr;
      bool retest =
          buy ? (up && bar.low <= level + .15 * bar.atr &&
                 bar.close > level + .1 * bar.atr && bar.close > bar.open)
              : (down && bar.high >= level - .15 * bar.atr &&
                 bar.close < level - .1 * bar.atr && bar.close < bar.open);
      if (failed)
        pending = 0;
      else if (retest) {
        signals.push_back({next.first, pending, bar.atr});
        pending = 0;
      }
      continue;
    }
    double recent = (ranges[i] - ranges[i - 5]) / 5;
    double typical = (ranges[i] - ranges[i - 50]) / 50;
    if (typical <= 0 || recent / typical > rule.compression)
      continue;
    double highest = -1e100, lowest = 1e100;
    for (int j = i - rule.lookback; j < i; j++) {
      highest = std::max(highest, bars[j].high);
      lowest = std::min(lowest, bars[j].low);
    }
    int side = 0;
    if (rule.family == 2) {
      if (up && bar.low < lowest - .1 * bar.atr &&
          bar.close > lowest + .1 * bar.atr && bar.close > bar.open)
        side = 1;
      if (down && bar.high > highest + .1 * bar.atr &&
          bar.close < highest - .1 * bar.atr && bar.close < bar.open)
        side = -1;
    } else {
      if (std::abs(bar.close - bar.open) < .5 * bar.atr)
        continue;
      if (up && bar.close > highest + .1 * bar.atr)
        side = 1;
      if (down && bar.close < lowest - .1 * bar.atr)
        side = -1;
    }
    if (!side)
      continue;
    if (rule.family == 1) {
      pending = side;
      level = side == 1 ? highest : lowest;
      pendingAt = i;
    } else
      signals.push_back({next.first, side, bar.atr});
  }
  return signals;
}
std::vector<Trade> simulate(const std::vector<Bar> &p,
                            const std::vector<Signal> &signals, const Rule &r,
                            int cost, int end) {
  Config c{r.tf, r.family, r.lookback, r.filter, 0, r.hold, r.stop, r.reward};
  return replay(p, signals, c, cost, 0, end);
}
Stats measure(const std::vector<Trade> &trades, int begin, int end) {
  Stats s;
  double balance = Initial, peak = Initial;
  for (const auto &t : trades) {
    if (t.entry < begin || t.entry >= end)
      continue;
    s.trades++;
    s.wins += t.pnl > 0;
    s.positive += std::max(0.0, t.pnl);
    s.negative += std::max(0.0, -t.pnl);
    s.net += t.pnl;
    s.mae = std::max(s.mae, t.worst);
    s.dd = std::max(s.dd, peak - (balance - t.worst));
    balance += t.pnl;
    peak = std::max(peak, balance);
    s.dd = std::max(s.dd, peak - balance);
  }
  return s;
}
void describe(std::ostream &file, const Rule &r) {
  file << r.tf << "," << r.family << "," << r.lookback << "," << r.filter << ","
       << r.hold << "," << r.compression << "," << r.stop << "," << r.reward;
}
void numbers(std::ostream &f, const Stats &s) {
  f << "," << s.trades << "," << s.wins << "," << s.pf() << "," << s.net << ","
    << s.mae << "," << s.dd;
}
#ifndef BREAKOUT_AUDIT
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto prices = read(argv[1]);
  std::string dir = argv[2];
  auto hourly = aggregate(prices, 60);
  int split = indexAt(prices, 1704067200), attempts = 0;
  std::array<int, 5> edges = {0, indexAt(prices, 1609459200),
                              indexAt(prices, 1640995200),
                              indexAt(prices, 1672531200), split};
  std::ofstream training(dir + "/training.csv");
  training << "tf,family,lookback,filter,hold,compression,stop,reward,trades,"
              "wins,pf,net_jpy,mae_jpy,dd_jpy,min_year_pf\n"
           << std::setprecision(12);
  std::map<std::string, Ranked> chosen;
  for (int tf : {1, 5, 15}) {
    auto bars = aggregate(prices, tf);
    for (int family : {0, 1, 2})
      for (int lookback : {8, 16})
        for (int filter : {0, 1})
          for (double compression : {.65, .85}) {
            Rule seed{tf, family, lookback, filter, 0, compression, 0, 0};
            auto signals = generate(prices, bars, hourly, seed);
            for (int hold : {12, 36})
              for (double stop : {1.5, 3.0})
                for (double reward : {1.0, 2.0, 3.0}) {
                  Rule r{tf,   family,      lookback, filter,
                         hold, compression, stop,     reward};
                  auto trades = simulate(prices, signals, r, 2, split);
                  auto all = measure(trades, 0, split);
                  double minimum = 1e100;
                  for (int n = 0; n < 4; n++) {
                    auto year = measure(trades, edges[n], edges[n + 1]);
                    minimum = std::min(minimum, year.pf());
                  }
                  describe(training, r);
                  numbers(training, all);
                  training << "," << minimum << "\n";
                  attempts++;
                  std::vector<std::string> labels;
                  if (all.trades >= 1000)
                    labels.push_back("family" + std::to_string(family));
                  if (all.trades >= 4225)
                    labels.push_back("frequency");
                  for (const auto &label : labels) {
                    auto &best = chosen[label];
                    if (std::tie(minimum, all.net) >
                        std::tie(best.minimumPF, best.totalNet)) {
                      best = {r, minimum, all.net, all.trades};
                    }
                  }
                }
          }
    std::cerr << "Finished training " << tf << "\n";
  }
  training.close();
  if (chosen.empty())
    throw std::runtime_error("No candidate reached the sample floor");
  std::ofstream selected(dir + "/selected.csv"),
      evaluation(dir + "/evaluation.csv"), logs(dir + "/trades.csv");
  selected << "label,tf,family,lookback,filter,hold,compression,stop,reward,"
              "training_count,training_min_year_pf\n";
  evaluation << "label,cost,period,trades,wins,pf,net_jpy,mae_jpy,dd_jpy\n"
             << std::setprecision(12);
  logs << "label,cost,entry,exit,side,entry_price,exit_price,pnl_jpy,worst_jpy,"
          "reason\n"
       << std::setprecision(14);
  for (const auto &[label, best] : chosen) {
    auto r = best.rule;
    selected << label << ",";
    describe(selected, r);
    selected << "," << best.count << "," << best.minimumPF << "\n";
    auto signals = generate(prices, aggregate(prices, r.tf), hourly, r);
    std::ofstream signalFile(dir + "/signals_" + label + ".csv");
    signalFile << "minute,side,atr\n" << std::setprecision(17);
    for (const auto &s : signals)
      signalFile << s.minute << "," << s.side << "," << s.atr << "\n";
    for (int cost : {2, 0, 1}) {
      auto trades = simulate(prices, signals, r, cost, prices.size());
      for (const auto &t : trades)
        logs << label << "," << cost << "," << prices[t.entry].time << ","
             << prices[t.exit].time << "," << t.side << "," << t.entryPrice
             << "," << t.exitPrice << "," << t.pnl << "," << t.worst << ","
             << t.reason << "\n";
      for (auto [name, a, b] : std::vector<std::tuple<std::string, int, int>>{
               {"all", 0, (int)prices.size()},
               {"train", 0, split},
               {"evaluation", split, (int)prices.size()}}) {
        evaluation << label << "," << cost << "," << name;
        numbers(evaluation, measure(trades, a, b));
        evaluation << "\n";
      }
      for (int year = 2020; year <= 2026; year++) {
        std::tm date{};
        date.tm_year = year - 1900;
        date.tm_mday = 1;
        int a = indexAt(prices, timegm(&date));
        date.tm_year++;
        int b = indexAt(prices, timegm(&date));
        evaluation << label << "," << cost << "," << year;
        numbers(evaluation, measure(trades, a, b));
        evaluation << "\n";
      }
    }
  }
  std::cerr << attempts << " training configurations; " << chosen.size()
            << " frozen choices\n";
}
#endif
