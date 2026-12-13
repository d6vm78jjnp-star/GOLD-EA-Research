#define main earlierMain
#include "simulator.hpp"
#undef main
#include <deque>
struct Choice { int tf,family,period,filter,hold; double stop,reward; };
struct Record { Choice choice; Stats train; };
std::vector<Signal> makeSignals(const std::vector<Bar>& p,const std::vector<Candle>& c,
                                const std::vector<Candle>& hour,const Choice& choice) {
    std::vector<Signal> out; int h=0;
    for(int i=220;i+1<(int)c.size();++i) {
        const auto& b=c[i]; const auto& n=c[i+1];
        const Time asOf=b.time+choice.tf*60;
        while(h+1<(int)hour.size() && hour[h+1].time+3600<=asOf) ++h;
        if(n.time!=asOf || p[n.first].time!=asOf || b.last-b.first+1<std::max(1,choice.tf*8/10) ||
           b.atr<=0 || h<30 || hour[h].time+3600>asOf ||
           asOf-hour[h].time>=7200) continue;
        double gain=0,loss=0,sum=0,sum2=0;
        for(int j=i-choice.period+1;j<=i;++j) {
            double d=c[j].close-c[j-1].close;
            gain+=std::max(d,0.0);loss+=std::max(-d,0.0);
        }
        double rsi=gain+loss>0?100*gain/(gain+loss):50;
        for(int j=i-19;j<=i;++j){sum+=c[j].close;sum2+=c[j].close*c[j].close;}
        double average=sum/20,sd=std::sqrt(std::max(0.0,sum2/20-average*average));
        int side=0;
        if(choice.family==0) {
            if(rsi<20)side=1;
            if(rsi>80)side=-1;
        }
        if(choice.family==1 && sd>0) {
            const double k=choice.period==2?1.5:choice.period==5?2.0:2.5;
            if(b.close<average-k*sd)side=1;
            if(b.close>average+k*sd)side=-1;
        }
        if(choice.family==2) {
            double move=(b.close-c[i-choice.period].close)/b.atr;
            double range=b.high-b.low;
            if(range>0 && move<-1.5 && b.close>b.low+.6*range)side=1;
            if(range>0 && move>1.5 && b.close<b.low+.4*range)side=-1;
        }
        if(choice.filter) {
            const auto& trend=hour[h];
            if(side==1 && !(trend.close>trend.ema && trend.ema>hour[h-3].ema))side=0;
            if(side==-1 && !(trend.close<trend.ema && trend.ema<hour[h-3].ema))side=0;
        }
        if(side)out.push_back({n.first,side,b.atr});
    }
    return out;
}
std::vector<Trade> simulate(const std::vector<Bar>& p,const std::vector<Signal>& signals,
                           const Choice& c,int cost,int begin,int end) {
    Config cfg{c.tf,c.family,c.period,c.filter,0,c.hold,c.stop,c.reward};
    return replay(p,signals,cfg,cost,begin,end);
}
Stats stat(const std::vector<Trade>& trades,int begin,int end) {
    Stats s; double balance=Initial,peak=Initial;
    for(const auto& t:trades) {
        if(t.entry<begin || t.entry>=end)continue;
        s.trades++;s.wins+=t.pnl>0;
        s.positive+=std::max(0.0,t.pnl);s.negative+=std::max(0.0,-t.pnl);
        s.net+=t.pnl;s.mae=std::max(s.mae,t.worst);
        s.dd=std::max(s.dd,peak-(balance-t.worst));
        balance+=t.pnl;peak=std::max(peak,balance);s.dd=std::max(s.dd,peak-balance);
    }
    return s;
}
void config(std::ostream& f,const Choice& c) {
 f<<c.tf<<","<<c.family<<","<<c.period<<","<<c.filter<<","<<c.stop<<","<<c.reward<<","<<c.hold;
}
void metrics(std::ostream& f,const Stats& s) {
 f<<","<<s.trades<<","<<s.wins<<","<<s.pf()<<","<<s.net<<","<<s.mae<<","<<s.dd;
}
#ifndef COMPLETION_AUDIT
int main(int argc,char** argv) {
 if(argc<3)return 2;
 auto p=read(argv[1]);std::string out=argv[2];
 auto hour=aggregate(p,60);
 int split=indexAt(p,1704067200); // fixed 2024-01-01 UTC
 std::ofstream scan(out+"/training.csv");
 scan<<"tf,family,period,filter,stop,reward,hold,trades,wins,pf,net_jpy,mae_jpy,dd_jpy\n";
 scan<<std::setprecision(10);
 Record best{}; double score=-1;int attempts=0;
 for(int tf:{1,5,15}) {
  auto candles=aggregate(p,tf);
  for(int family=0;family<3;family++)for(int period:{2,5,14})for(int filter:{0,1}) {
   Choice seed{tf,family,period,filter,0,0,0};
   auto signals=makeSignals(p,candles,hour,seed);
   for(double stop:{3.0,6.0})for(double reward:{.5,1.0,2.0})for(int hold:{10,30,60}) {
    Choice c{tf,family,period,filter,hold,stop,reward};
    auto trades=simulate(p,signals,c,2,0,split);
    Stats s=stat(trades,0,split);
    config(scan,c);metrics(scan,s);scan<<"\n";attempts++;
    // A fixed minimum sample stops a handful of lucky trades winning selection.
    if(s.trades>=4225 && s.mae<=100000 && s.pf()>score) {score=s.pf();best={c,s};}
   }
  }
  std::cerr<<"Finished training timeframe "<<tf<<"\n";
 }
 if(score<0)throw std::runtime_error("No training candidate with sufficient observations");
 std::ofstream selected(out+"/selected.csv");
 selected<<"tf,family,period,filter,stop,reward,hold\n";config(selected,best.choice);selected<<"\n";
 scan.close();selected.close();
 auto c=best.choice;
 auto candles=aggregate(p,c.tf);
 auto signals=makeSignals(p,candles,hour,c);
 std::ofstream result(out+"/evaluation.csv"),detail(out+"/trades.csv");
 result<<"cost,period,trades,wins,pf,net_jpy,mae_jpy,dd_jpy\n";
 detail<<"cost,entry,exit,side,entry_price,exit_price,pnl_jpy,worst_jpy,reason\n";
 result<<std::setprecision(10);detail<<std::setprecision(12);
 for(int cost:{2,0,1}) {
  auto trades=simulate(p,signals,c,cost,0,p.size());
  for(const auto& t:trades)detail<<cost<<","<<p[t.entry].time<<","<<p[t.exit].time<<","<<t.side<<","<<t.entryPrice<<","<<t.exitPrice<<","<<t.pnl<<","<<t.worst<<","<<t.reason<<"\n";
  for(auto [name,a,b]:std::vector<std::tuple<std::string,int,int>>{
     {"all",0,(int)p.size()},{"train",0,split},{"evaluation",split,(int)p.size()}}) {
   result<<cost<<","<<name;metrics(result,stat(trades,a,b));result<<"\n";
  }
  for(int year=2020;year<=2026;year++){
   std::tm dt{};dt.tm_year=year-1900;dt.tm_mday=1;
   int a=indexAt(p,timegm(&dt));dt.tm_year++;int b=indexAt(p,timegm(&dt));
   result<<cost<<","<<year;metrics(result,stat(trades,a,b));result<<"\n";
  }
 }
 std::cerr<<"Selected from "<<attempts<<" training variants; training PF "<<score<<"\n";
}

#endif
