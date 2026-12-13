#define main unusedMain
#include "simulator.hpp"
#undef main
#include <sstream>
struct Setup {
  int gridMode;
  double gridValue, multiplier, takeRatio;
};
struct Position {
  int bar;
  double price, units;
  double carry = 0;
};
struct Result {
  double cash = Initial, gain = 0, loss = 0, cycleGain = 0, cycleLoss = 0,
         maxNegative = 0, dd = 0, peak = Initial, maxUnits = 0,
         minMargin = 1e100;
  int orders = 0, cycles = 0, wins = 0, maxCount = 0, capStops = 0,
      marginStops = 0, rejections = 0, forced = 0;
  Time maxHold = 0;
  std::map<int, std::array<double, 3>> yearly;
  double pf() const { return loss > 0 ? gain / loss : 0; }
  double cyclePf() const { return cycleLoss > 0 ? cycleGain / cycleLoss : 0; }
};
int yearOf(Time time) {
  std::time_t t = time;
  return std::gmtime(&t)->tm_year + 1900;
}
std::vector<Signal> loadSignals(const char *path) {
  std::ifstream f(path);
  std::string line;
  std::getline(f, line);
  std::vector<Signal> out;
  while (std::getline(f, line)) {
    Signal s;
    if (sscanf(line.c_str(), "%d,%d,%lf", &s.minute, &s.side, &s.atr) != 3)
      throw std::runtime_error("signal");
    out.push_back(s);
  }
  return out;
}
struct Engine {
  const std::vector<Bar> &p;
  Setup c;
  int cost;
  double leverageCeiling, carryRate;
  Time previousTime = 0;
  Result r;
  std::vector<Position> active;
  std::ofstream *log;
  int side = 0, cycleStart = 0;
  double grid = 0, targetWidth = 0, lastEntry = 0, slip = 0;
  Engine(const std::vector<Bar> &b, Setup s, int mode, double leverage,
         std::ofstream *output = nullptr, double carry = 0)
      : p(b), c(s), cost(mode), leverageCeiling(leverage), carryRate(carry),
        log(output) {
    slip = mode == 1 ? .15 : 0;
  }
  double units() const {
    double v = 0;
    for (auto &o : active)
      v += o.units;
    return v;
  }
  double pnl(double price) const {
    double v = 0;
    for (auto &o : active)
      v += side * (price - side * slip - o.price) * o.units * Yen - o.carry;
    return v;
  }
  double negative(double price) const {
    double v = 0;
    for (auto &o : active)
      v += std::max(0.0,
                    -side * (price - side * slip - o.price) * o.units * Yen +
                        o.carry);
    return v;
  }
  double leverage(double equity) const {
    double usd = equity / Yen;
    double tier = usd > 200000  ? 100
                  : usd > 80000 ? 200
                  : usd > 40000 ? 500
                                : 1000;
    return std::min(leverageCeiling, tier);
  }
  double margin(double price) const {
    double equity = r.cash + pnl(price);
    return units() * price * Yen / leverage(equity);
  }
  void mark(double price) {
    if (active.empty())
      return;
    double net = pnl(price), equity = r.cash + net, m = margin(price);
    r.maxNegative = std::max(r.maxNegative, negative(price));
    r.dd = std::max(r.dd, r.peak - equity);
    r.peak = std::max(r.peak, equity);
    if (m > 0)
      r.minMargin = std::min(r.minMargin, equity / m * 100);
  }
  bool bad(double price) const {
    return !active.empty() && (negative(price) >= 500000 ||
                               r.cash + pnl(price) <= .2 * margin(price));
  }
  void close(int i, double price, int reason) {
    double cycle = 0;
    int year = yearOf(p[i].time);
    for (auto &o : active) {
      double exit = price - side * slip;
      double profit =
          std::round((side * (exit - o.price) * o.units * Yen - o.carry) *
                     1000) /
          1000;
      cycle += profit;
      r.gain += std::max(0.0, profit);
      r.loss += std::max(0.0, -profit);
      r.wins += profit > 0;
      r.yearly[year][0] += std::max(0.0, profit);
      r.yearly[year][1] += std::max(0.0, -profit);
      r.yearly[year][2]++;
      if (log)
        *log << p[o.bar].time << "," << p[i].time << "," << side << ","
             << o.units * .01 << "," << o.price << "," << exit << "," << profit
             << "," << o.carry << "," << reason << "\n";
    }
    r.cash += cycle;
    r.cycles++;
    r.cycleGain += std::max(cycle, 0.0);
    r.cycleLoss += std::max(-cycle, 0.0);
    r.maxHold = std::max(r.maxHold, p[i].time - p[cycleStart].time);
    r.peak = std::max(r.peak, r.cash);
    r.dd = std::max(r.dd, r.peak - r.cash);
    if (reason == 1)
      r.capStops++;
    if (reason == 2)
      r.marginStops++;
    if (reason == 3)
      r.forced++;
    active.clear();
    side = 0;
  }
  bool enter(int i, double quote) {
    const auto &b = p[i];
    double spread = cost == 2 ? .3 : b.ask - b.open;
    if (spread < 0 || spread > std::min(1.0, grid * .25))
      return false;
    double quantity = std::floor(std::pow(c.multiplier, active.size()) + .5);
    double exitQuote = side == 1 ? b.open : (cost == 2 ? b.open + .3 : b.ask);
    double entry = quote + side * slip, equity = r.cash + pnl(exitQuote);
    if (!std::isfinite(quantity) || quantity < 1 || equity <= 0) {
      r.rejections++;
      return false;
    }
    double addedLoss = (spread + 2 * slip) * quantity * Yen;
    double required = quantity * entry * Yen / leverage(equity - addedLoss);
    if (equity - addedLoss < margin(exitQuote) + required ||
        negative(exitQuote) + addedLoss >= 500000) {
      r.rejections++;
      return false;
    }
    active.push_back({i, entry, quantity});
    r.orders++;
    lastEntry = entry;
    r.maxUnits = std::max(r.maxUnits, units());
    r.maxCount = std::max(r.maxCount, (int)active.size());
    mark(exitQuote);
    return true;
  }
  void run(const std::vector<Signal> &signals, int end) {
    size_t k = 0;
    for (int i = 0; i < end; i++) {
      while (k < signals.size() && signals[k].minute < i)
        k++;
      const auto &b = p[i];
      if (previousTime > 0 && !active.empty()) {
        double elapsed = (b.time - previousTime) / 86400.0;
        for (auto &position : active)
          position.carry += elapsed * carryRate * position.units * Yen;
      }
      previousTime = b.time;
      double buyOpen = b.open, sellOpen = cost == 2 ? b.open + .3 : b.ask;
      if (!active.empty()) {
        double opening = side == 1 ? buyOpen : sellOpen;
        mark(opening);
        if (bad(opening)) {
          int reason = negative(opening) >= 500000 ? 1 : 2;
          close(i, opening, reason);
          continue;
        }
        if (pnl(opening) >= targetWidth * units() * Yen) {
          close(i, opening, 0);
          continue;
        }
        // A fresh observed quote triggers at most one addition in each minute.
        if (side * (opening - lastEntry) <= -grid)
          enter(i, side == 1 ? sellOpen : buyOpen);
      } else if (k < signals.size() && signals[k].minute == i) {
        side = signals[k].side;
        cycleStart = i;
        grid = c.gridMode == 0 ? c.gridValue
                               : std::max(1.0, signals[k].atr * c.gridValue);
        targetWidth = grid * c.takeRatio;
        if (!enter(i, side == 1 ? sellOpen : buyOpen)) {
          side = 0;
          continue;
        }
      }
      if (active.empty())
        continue;
      double opening = side == 1 ? buyOpen : sellOpen;
      double adverse =
          side == 1 ? b.low : (cost == 2 ? b.high + .3 : b.askHigh);
      double favorable =
          side == 1 ? b.high : (cost == 2 ? b.low + .3 : b.askLow);
      if (bad(adverse)) {
        // Conservative intrabar order: adverse excursion before favorable
        // excursion.
        double safe = opening, failed = adverse;
        for (int it = 0; it < 70; it++) {
          double mid = (safe + failed) / 2;
          if (bad(mid))
            failed = mid;
          else
            safe = mid;
        }
        mark(failed);
        int reason = negative(failed) >= 500000 - 1e-5 ? 1 : 2;
        close(i, failed, reason);
        continue;
      }
      mark(adverse);
      if (pnl(favorable) >= targetWidth * units() * Yen) {
        double total = units(), average = 0, carry = 0;
        for (auto &o : active) {
          average += o.price * o.units;
          carry += o.carry;
        }
        double price = average / total +
                       side * (targetWidth + slip + carry / (total * Yen));
        close(i, price, 0);
      } else
        mark(side == 1 ? b.close : (cost == 2 ? b.close + .3 : b.askClose));
    }
    if (!active.empty()) {
      int i = end - 1;
      double price = side == 1 ? p[i].close
                               : (cost == 2 ? p[i].close + .3 : p[i].askClose);
      mark(price);
      close(i, price, 3);
    }
  }
};
void setup(std::ostream &f, const Setup &c) {
  f << c.gridMode << "," << c.gridValue << "," << c.multiplier << ","
    << c.takeRatio;
}
void stats(std::ostream &f, const Result &r) {
  f << "," << r.orders << "," << r.cycles << "," << r.pf() << "," << r.cyclePf()
    << "," << r.cash - Initial << "," << r.maxNegative << "," << r.dd << ","
    << r.maxCount << "," << r.maxUnits * .01 << ","
    << (r.minMargin == 1e100 ? 0 : r.minMargin) << "," << r.capStops << ","
    << r.marginStops << "," << r.rejections << "," << r.forced << ","
    << r.maxHold / 3600.;
}
#ifndef AVERAGING_AUDIT
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  auto prices = read(argv[1]);
  auto signals = loadSignals(argv[2]);
  std::string out = argv[3];
  int cut = indexAt(prices, 1704067200);
  std::ofstream train(out + "/training.csv");
  train << std::setprecision(12);
  std::string fields =
      "orders,cycles,order_pf,basket_pf,net_jpy,max_negative_jpy,dd_jpy,max_"
      "positions,max_total_lots,min_margin_pct,cap_stops,margin_stopouts,"
      "rejections,forced_end,max_hold_hours";
  train << "grid_mode,grid_value,multiplier,take_ratio," << fields << "\n";
  std::map<double, std::pair<double, Setup>> chosen;
  for (int mode : {0, 1})
    for (double grid : {mode == 0 ? 5.0 : 3.0, mode == 0 ? 10.0 : 6.0})
      for (double mult : {1.0, 1.3, 1.5, 2.0})
        for (double take : {.25, .5, 1.0}) {
          Setup c{mode, grid, mult, take};
          Engine e(prices, c, 2, 1000);
          e.run(signals, cut);
          setup(train, c);
          stats(train, e.r);
          train << "\n";
          double score = e.r.pf();
          if (e.r.maxNegative > 500000.01 || e.r.marginStops > 0)
            score = -1;
          if (!chosen.count(mult) || score > chosen[mult].first)
            chosen[mult] = {score, c};
        }
  train.close();
  std::ofstream evaluation(out + "/evaluation.csv"), years(out + "/yearly.csv"),
      selected(out + "/selected.csv");
  evaluation << "grid_mode,grid_value,multiplier,take_ratio,cost,leverage,"
                "carry_per_oz_day,"
             << fields << "\n"
             << std::setprecision(12);
  years << "multiplier,cost,leverage,carry_per_oz_day,year,orders,pf,net_jpy\n"
        << std::setprecision(12);
  selected << "grid_mode,grid_value,multiplier,take_ratio,train_score\n";
  for (const auto &[mult, record] : chosen) {
    const auto &c = record.second;
    setup(selected, c);
    selected << "," << record.first << "\n";
    for (int cost : {2, 0, 1})
      for (double lev : {1000.0, 500.0})
        for (double carry : {0.0, .5, 1.0}) {
          std::string name = out + "/trades_m" + std::to_string(mult) + "_c" +
                             std::to_string(cost) + "_l" +
                             std::to_string((int)lev) + "_s" +
                             std::to_string(carry) + ".csv";
          std::ofstream log(name);
          log << "entry,exit,side,lots,entry_price,exit_price,pnl_jpy,carry_"
                 "jpy,reason\n"
              << std::setprecision(14);
          Engine e(prices, c, cost, lev, &log, carry);
          e.run(signals, prices.size());
          setup(evaluation, c);
          evaluation << "," << cost << "," << lev << "," << carry;
          stats(evaluation, e.r);
          evaluation << "\n";
          for (const auto &[year, v] : e.r.yearly)
            years << mult << "," << cost << "," << lev << "," << carry << ","
                  << year << "," << v[2] << "," << (v[1] > 0 ? v[0] / v[1] : 0)
                  << "," << v[0] - v[1] << "\n";
        }
  }
  std::cerr
      << "48 training variants and 72 frozen full-period scenarios finished\n";
}

#endif
