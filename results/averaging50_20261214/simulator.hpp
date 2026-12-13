#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <stdexcept>
#include <tuple>
#include <vector>

using Time = long long;
constexpr double Yen = 150.0, Initial = 1000000.0;
struct Bar {Time time; double open, high, low, close, ask, askHigh, askLow, askClose;};
struct Candle {Time time; int first, last; double open,high,low,close,ema,atr,eff;};
struct Signal {int minute, side; double atr;};
struct Config {int tf, family, lookback, regime, direction, maxBars; double stop, reward;};
struct Trade {int entry, exit, side; double pnl, worst, entryPrice, exitPrice; int reason;};
struct Stats {
    int trades=0,wins=0,positiveMonths=0,months=0,forced=0;
    double positive=0, negative=0, net=0, mae=0, dd=0;
    double pf() const {return negative>0 ? positive/negative : 0.0;}
};
const char* families[]={"breakout","pullback","sweep","adaptive"};
const char* sides[]={"both","buy","sell"};
const char* costs[]={"bidask","stress030","fixed030"};

std::string format(Time t) {
    std::time_t c=t; char b[30];
    std::strftime(b,sizeof(b),"%Y-%m-%dT%H:%M:%SZ",std::gmtime(&c));
    return b;
}
std::vector<Bar> read(const char* file) {
    std::vector<Bar> out;
    std::ifstream in(file);
    std::string line;
    while(std::getline(in,line)) {
        Bar b;
        if(std::sscanf(line.c_str(),"%lld,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf",
             &b.time,&b.open,&b.high,&b.low,&b.close,&b.ask,&b.askHigh,&b.askLow,&b.askClose)!=9)
            throw std::runtime_error("Invalid market record");
        if(!out.empty() && b.time<=out.back().time) throw std::runtime_error("Market time is not strictly increasing");
        out.push_back(b);
    }
    if(out.size()<1000) throw std::runtime_error("Market history missing");
    return out;
}

std::vector<Candle> aggregate(const std::vector<Bar>& m, int tf) {
    std::vector<Candle> out;
    Time span=60*tf;
    for(int i=0;i<static_cast<int>(m.size());++i) {
        const auto& b=m[i];
        Time t=b.time/span*span;
        if(out.empty() || out.back().time!=t) {
            out.push_back(Candle{t,i,i,b.open,b.high,b.low,b.close,0,0,0});
        } else {
            auto& c=out.back(); c.last=i; c.high=std::max(c.high,b.high);
            c.low=std::min(c.low,b.low); c.close=b.close;
        }
    }
    std::vector<double> path(out.size()+1), tr(out.size()+1);
    for(size_t i=0;i<out.size();++i) {
        auto& b=out[i];
        double last=i?out[i-1].close:b.open;
        b.ema=i?out[i-1].ema+(b.close-out[i-1].ema)*2.0/21.0:b.close;
        tr[i+1]=tr[i]+std::max({b.high-b.low,std::abs(b.high-last),std::abs(b.low-last)});
        path[i+1]=path[i]+std::abs(b.close-last);
        if(i>=13) b.atr=(tr[i+1]-tr[i-13])/14.0;
        if(i>=20) {
            double travel=path[i+1]-path[i-19];
            b.eff=travel>0 ? std::abs(b.close-out[i-20].close)/travel:0;
        }
    }
    return out;
}

std::vector<Signal> selectSignals(const std::vector<Bar>& m,const std::vector<Candle>& candles,
                                  int tf,int family,int lookback,int regime,int direction) {
    std::vector<Signal> out;
    double trendER=regime?0.35:0.22, rangeER=regime?0.20:0.30;
    for(int i=std::max(50,lookback);i+1<static_cast<int>(candles.size());++i) {
        const auto& b=candles[i];
        const auto& prev=candles[i-1];
        const auto& next=candles[i+1];
        // Avoid stale signals crossing closures and heavily incomplete signal bars.
        if(next.time!=b.time+tf*60 || m[next.first].time>next.time+120 ||
           b.last-b.first+1<std::max(1,tf*8/10) || b.atr<=0)
            continue;
        double hi=-std::numeric_limits<double>::infinity(),lo=-hi;
        for(int j=i-lookback;j<i;++j) {
            hi=std::max(hi,candles[j].high); lo=std::min(lo,candles[j].low);
        }
        bool up=b.close>b.ema && b.ema>candles[i-5].ema && b.eff>=trendER;
        bool down=b.close<b.ema && b.ema<candles[i-5].ema && b.eff>=trendER;
        bool range=b.eff<=rangeER;
        int side=0;
        if(family==0 || family==3) {
            if(up && b.close>hi) side=1;
            if(down && b.close<lo) side=-1;
        }
        if(family==1) {
            if(up && prev.close<=prev.ema) side=1;
            if(down && prev.close>=prev.ema) side=-1;
        }
        if((family==2 || family==3) && !side && range && hi-lo>=1.25*b.atr) {
            if(b.low<lo && b.close>lo && b.close<=lo+0.45*(hi-lo) && b.close>b.open) side=1;
            if(b.high>hi && b.close<hi && b.close>=hi-0.45*(hi-lo) && b.close<b.open) side=-1;
        }
        if(!side || (direction==1 && side<0) || (direction==2 && side>0)) continue;
        assert(b.last<next.first);
        out.push_back({next.first,side,b.atr});
    }
    return out;
}

int indexAt(const std::vector<Bar>& m, Time ts) {
    return static_cast<int>(std::lower_bound(m.begin(),m.end(),ts,
                      [](const Bar& b,Time t){return b.time<t;})-m.begin());
}

std::vector<Trade> replay(const std::vector<Bar>& m,const std::vector<Signal>& signals,
                           const Config& c,int cost,int begin,int end) {
    std::vector<Trade> out;
    double equity=Initial;
    int freeAt=begin;
    double slip=cost==1?0.15:0;
    auto it=std::lower_bound(signals.begin(),signals.end(),begin,
                            [](const Signal& a,int i){return a.minute<i;});
    for(;it!=signals.end() && it->minute<end;++it) {
        const auto& s=*it;
        int t=s.minute,side=s.side;
        if(t<freeAt || t>=end-1) continue;
        const Bar& q=m[t];
        double spread=cost==2?0.30:q.ask-q.open;
        double d=s.atr*c.stop;
        // Only trade when the modeled entry spread is at most a quarter of the intended stop.
        if(spread<0 || spread>0.25*d || equity<q.ask*Yen/1000+100*Yen || d*Yen>100000)
            continue;
        double entry=(side==1?q.open+spread:q.open)+side*slip;
        double sl=entry-side*d, tp=entry+side*d*c.reward;
        Time maxUntil=q.time+static_cast<Time>(c.maxBars)*c.tf*60;
        double worst=0, exit=0;
        int u=t;
        int reason=4;
        for(;u<end;++u) {
            const Bar& b=m[u];
            bool buy=side==1;
            double askOpen=cost==2?b.open+0.30:b.ask;
            double fluid=buy?b.open:askOpen;
            double adverse=buy?b.low:(cost==2?b.high+0.30:b.askHigh);
            double favorable=buy?b.high:(cost==2?b.low+0.30:b.askLow);
            if(side*(fluid-sl)<=0) {exit=fluid;reason=1;break;}
            if(side*(fluid-tp)>=0) {exit=tp;reason=2;break;}
            if(b.time>=maxUntil) {exit=fluid;reason=3;break;}
            if(side*(adverse-sl)<=0) {exit=sl;reason=1;break;}
            worst=std::max(worst,-side*(adverse-entry)*Yen+slip*Yen);
            if(side*(favorable-tp)>=0) {exit=tp;reason=2;break;}
            if(u==end-1) {
                exit=buy?b.close:(cost==2?b.close+0.30:b.askClose);
                break;
            }
        }
        exit-=side*slip;
        double pnl=std::round(side*(exit-entry)*Yen*1000)/1000;
        worst=std::max(worst,-pnl);
        equity+=pnl;
        out.push_back({t,u,side,pnl,worst,entry,exit,reason});
        freeAt=u+1;
    }
    return out;
}

Stats summarize(const std::vector<Bar>& m,const std::vector<Trade>& trades,const std::vector<int>& month,
                int begin,int end) {
    Stats s;
    double peak=Initial, equity=Initial;
    std::map<int,double> months;
    for(const auto& t:trades) {
        if(t.entry<begin || t.entry>=end) continue;
        ++s.trades;
        if(t.pnl>0) {++s.wins;s.positive+=t.pnl;} else s.negative-=t.pnl;
        s.mae=std::max(s.mae,t.worst);
        s.dd=std::max(s.dd,peak-(equity-t.worst));
        equity+=t.pnl;
        s.dd=std::max(s.dd,peak-equity);
        peak=std::max(peak,equity);
        months[month[t.entry]]+=t.pnl;
        s.forced+=t.reason==4;
    }
    s.net=s.positive-s.negative;
    s.months=month[end-1]-month[begin]+1;
    for(const auto& [key,pnl]:months) s.positiveMonths+=pnl>0;
    return s;
}
void measures(std::ostream& out,const Stats& s) {
    out<<s.trades<<','<<s.wins<<','<<s.pf()<<','<<s.net<<','<<s.mae<<','<<s.dd<<','<<s.positiveMonths<<','<<s.months<<','<<s.forced;
}
void describe(std::ostream& out,const Config& c) {
    out<<c.tf<<','<<families[c.family]<<','<<c.lookback<<','<<c.regime<<','<<sides[c.direction]<<','<<c.stop<<','<<c.reward<<','<<c.maxBars;
}
struct Candidate {Config c; double lowestTrainPF, trainPF; int trainCount; bool allPositive;};
struct Span {const char* name; int begin,end;};

int main(int argc,char** argv) {
    if(argc!=3) return 2;
    const auto m=read(argv[1]);
    const std::string dir=argv[2];
    std::vector<int> months; months.reserve(m.size());
    int mm=0; Time nextMonth=0; std::tm cal{};
    for(const auto& bar:m) {
        if(months.empty() || bar.time>=nextMonth) {
            time_t t=bar.time;
            cal=*std::gmtime(&t);
            mm=(cal.tm_year+1900)*12+cal.tm_mon;
            ++cal.tm_mon; cal.tm_mday=1; cal.tm_hour=cal.tm_min=cal.tm_sec=0;
            nextMonth=timegm(&cal);
        }
        months.push_back(mm);
    }
    std::array<int,8> edge={0,indexAt(m,1609459200),indexAt(m,1640995200),indexAt(m,1672531200),
                    indexAt(m,1704067200),indexAt(m,1735689600),indexAt(m,1767225600),static_cast<int>(m.size())};
    std::ofstream train(dir+"/training.csv"), final(dir+"/fixed_candidates.csv"), logs(dir+"/trades.csv");
    train<<std::fixed<<std::setprecision(5); final<<std::fixed<<std::setprecision(5);
    logs<<std::fixed<<std::setprecision(3);
    train<<"tf,family,lookback,strict,direction,stop_atr,reward,max_bars,train_n,train_pf,min_calendar_pf,all_calendar_positive,train_pnl_jpy\n";
    final<<"candidate,period,cost,tf,family,lookback,strict,direction,stop_atr,reward,max_bars,trades,wins,pf,pnl_jpy,max_floating_jpy,equity_dd_jpy,green_months,total_months,end_closes\n";
    logs<<"candidate,period,cost,entry_utc,exit_utc,side,entry,exit,pnl_jpy,mae_jpy,reason\n";
    std::map<int,std::vector<Candle>> byTf;
    std::vector<Candidate> pool;
    for(int tf:{1,5,15,60,240}) {
        auto& candles=byTf[tf]; candles=aggregate(m,tf);
        for(int family:{0,1,2,3}) for(int w:{10,20,40}) for(int er:{0,1}) for(int side:{0,1,2}) {
            if(family==1 && w!=20) continue;
            auto signals=selectSignals(m,candles,tf,family,w,er,side);
            for(double stop:{1.0,1.5}) for(double reward:{1.5,2.5}) for(int maxBars:{6,18}) {
                Config c{tf,family,w,er,side,maxBars,stop,reward};
                auto history=replay(m,signals,c,0,0,edge[4]);
                auto all=summarize(m,history,months,0,edge[4]);
                double minPF=std::numeric_limits<double>::infinity();
                bool liquid=true, positive=true;
                for(int i=0;i<4;++i) {
                    auto bucket=summarize(m,history,months,edge[i],edge[i+1]);
                    minPF=std::min(minPF,bucket.pf());
                    if(bucket.trades<(i==0?8:25)) liquid=false;
                    if(bucket.net<=0) positive=false;
                }
                describe(train,c);
                train<<','<<all.trades<<','<<all.pf()<<','<<minPF<<','<<positive<<','<<all.net<<'\n';
                if(liquid) pool.push_back({c,minPF,all.pf(),all.trades,positive});
            }
        }
        std::cerr<<"Training complete "<<tf<<"m"<<std::endl;
    }
    auto rank=[](const Candidate& a,const Candidate& b) {
        return std::tuple{a.lowestTrainPF,a.trainPF,a.trainCount}>std::tuple{b.lowestTrainPF,b.trainPF,b.trainCount};
    };
    std::stable_sort(pool.begin(),pool.end(),rank);
    std::map<std::string,Candidate> locked;
    for(int family:{0,1,2,3}) {
        auto i=std::find_if(pool.begin(),pool.end(),[&](const Candidate& a){return a.c.family==family;});
        if(i!=pool.end()) locked.emplace(families[family],*i);
    }
    auto fast=std::find_if(pool.begin(),pool.end(),[](const Candidate& a){return a.c.tf<=5 && a.trainCount>=2000;});
    if(fast!=pool.end()) locked.emplace("fast",*fast);
    std::vector<Span> spans={{"train",0,edge[4]},{"2024",edge[4],edge[5]},{"holdout",edge[5],edge[7]},
                {"2025",edge[5],edge[6]},{"2026",edge[6],edge[7]},{"all",0,edge[7]}};
    for(const auto& [label,choice]:locked) {
        const auto& c=choice.c;
        auto signals=selectSignals(m,byTf[c.tf],c.tf,c.family,c.lookback,c.regime,c.direction);
        for(const auto& p:spans) for(int cost:{0,1,2}) {
            auto history=replay(m,signals,c,cost,p.begin,p.end);
            auto stats=summarize(m,history,months,p.begin,p.end);
            final<<label<<','<<p.name<<','<<costs[cost]<<',';
            describe(final,c); final<<','; measures(final,stats); final<<'\n';
            if(std::string(p.name)!="all" && std::string(p.name)!="holdout") continue;
            for(const auto& t:history) logs<<label<<','<<p.name<<','<<costs[cost]<<','<<format(m[t.entry].time)<<','<<format(m[t.exit].time)<<','<<t.side<<','<<t.entryPrice<<','<<t.exitPrice<<','<<t.pnl<<','<<t.worst<<','<<t.reason<<'\n';
        }
    }
    return 0;
}
