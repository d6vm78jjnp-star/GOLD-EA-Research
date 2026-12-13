#define AVERAGING_AUDIT
#include "study.cpp"
Bar quote(Time time, double price, double low, double high) {
  return {time,       price,     high,     low,       price,
          price + .3, high + .3, low + .3, price + .3};
}
int main() {
  Setup c{0, 5, 2, .25};
  std::vector<Signal> signal{{0, 1, 1}};
  {
    std::vector<Bar> bars{quote(1700000000, 100, 100, 100),
                          quote(1700000060, 95, 95, 100)};
    Engine engine(bars, c, 2, 1000);
    engine.run(signal, bars.size());
    assert(engine.r.orders == 2);
    assert(engine.r.maxCount == 2);
    assert(std::abs(engine.r.cash - Initial - 562.5) < .01);
  }
  {
    std::vector<Bar> bars{quote(1700000000, 100, 100, 100),
                          quote(1700000060, 100, 90, 100)};
    Engine engine(bars, c, 2, 1000);
    engine.run(signal, bars.size());
    assert(engine.r.orders == 1);
  }
  {
    std::vector<Bar> bars{quote(1700000000, 10000, 1, 10000),
                          quote(1700000060, 10000, 10000, 10000)};
    Engine engine(bars, c, 2, 1000);
    engine.run(signal, bars.size());
    assert(engine.r.capStops == 1);
    assert(engine.r.marginStops == 0);
    assert(std::abs(engine.r.maxNegative - 500000) < .01);
    assert(std::abs(engine.r.cash - 500000) < .01);
  }
  {
    std::vector<Bar> bars{quote(1700000000, 100, 100, 100),
                          quote(1700086400, 100, 100, 100)};
    Engine engine(bars, c, 2, 1000, nullptr, .5);
    engine.run(signal, bars.size());
    assert(engine.r.orders == 1);
    assert(std::abs(engine.r.cash - Initial + 120) < .01);
  }
  std::cout << "Four deterministic event tests passed: averaging fill, no "
               "low-based future entry, risk threshold, carrying cost.\n";
}
