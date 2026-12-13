#define COMPLETION_AUDIT
#include "study.cpp"
int main(int argc,char** argv){
 if(argc!=3)return 2;
 auto prices=read(argv[1]);auto h=aggregate(prices,60);
 Choice c{};
 std::ifstream input(std::string(argv[2])+"/selected.csv");
 std::string line;std::getline(input,line);std::getline(input,line);
 if(std::sscanf(line.c_str(),"%d,%d,%d,%d,%lf,%lf,%d",
    &c.tf,&c.family,&c.period,&c.filter,&c.stop,&c.reward,&c.hold)!=7)
    throw std::runtime_error("Invalid frozen configuration");
 auto signals=makeSignals(prices,aggregate(prices,c.tf),h,c);
 for(int cut:{25000,350000,1100000,1850000}) {
  std::vector<Bar> prefix(prices.begin(),prices.begin()+cut);
  auto small=makeSignals(prefix,aggregate(prefix,c.tf),aggregate(prefix,60),c);
  std::vector<Signal> expected;
  for(const auto& s:signals)if(s.minute<cut)expected.push_back(s);
  assert(small.size()==expected.size());
  for(size_t n=0;n<small.size();++n){
   assert(small[n].minute==expected[n].minute);
   assert(small[n].side==expected[n].side);
   assert(small[n].atr==expected[n].atr);
  }
  std::cerr<<"Prefix "<<cut<<": "<<small.size()<<" signals match\n";
 }
 std::ofstream f(std::string(argv[2])+"/signals.csv");
 f<<"minute,side,atr\n"<<std::setprecision(17);
 for(const auto& s:signals)f<<s.minute<<","<<s.side<<","<<s.atr<<"\n";
}
