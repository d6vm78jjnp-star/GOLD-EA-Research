from pathlib import Path
import json,shutil
import pandas as pd

root=Path(__file__).resolve().parent
single=pd.read_csv(root/'evaluation.csv')
names={'family0':'収縮後ブレイク','family1':'ブレイク後の押し戻り','family2':'収縮後のダマシ逆張り','frequency':'取引頻度を優先したブレイク'}
rows=[]
all_grid=[]
for label,name in names.items():
    r=single[(single.label==label)&(single.cost==2)&(single.period=='all')].iloc[0]
    after=single[(single.label==label)&(single.cost==2)&(single.period=='evaluation')].iloc[0]
    rows.append(f"| {name} | {int(r.trades):,} | {r.pf:.4f} | {after.pf:.4f} | {r.net_jpy:,.0f}円 |")
    g=pd.read_csv(root/f'grid_{label}/evaluation.csv')
    g.insert(0,'initial_rule',label)
    all_grid.append(g)
grid=pd.concat(all_grid,ignore_index=True)
grid.to_csv(root/'grid_summary.csv',index=False)
top=grid.loc[grid.order_pf.idxmax()].to_dict()
summary={
    'status':'not_accepted','single_entry_training_variants':864,
    'averaging_training_variants':192,'averaging_scenarios':len(grid),
    'highest_observed_grid_pf':top,
    'single_position_audit':json.loads((root/'audit.json').read_text()),
    'grid_audit_records':sum(json.loads((root/f'grid_{label}/audit.json').read_text())['order_records'] for label in names),
    'input_manifest':json.loads((root.parent/'ea_completion_work/data_manifest.json').read_text()),
}
(root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
report='''# GOLD・別系統手法の6年検証

2026年12月14日。正式採用候補なし。初回エントリーの異なる3系統を追加し、ナンピン・マーチン併用も比較しました。

## 単発売買

2020年10月〜2026年9月、2,159,062本のBid/Ask分足を使用しました。初期100万円、0.01標準ロット、USDJPY150円。下表は往復0.30ドル固定の仮定です。同時保有は1件です。

| 候補 | 6年取引数 | 通算PF | 後半PF | 通算損益 |
|---|---:|---:|---:|---:|
'''+ '\n'.join(rows)+'''

後半は2024年1月〜2026年9月です。各設定の選考には前半2020年10月〜2023年12月だけを使いました。候補は前半の最低年PF、同値なら前半純利益で選びました。前半1,000取引以上を各系統の診断枠とし、別に前半4,225取引以上の頻度枠を選びました。最低7,800取引という正式採用条件は維持しています。

この6年のデータは以前の研究でも参照しており、後半を真の未使用データと称することはできません。

## 新しいルール

- 収縮後ブレイクは、直前5本の平均TRと直前50本の平均TRの比が0.65または0.85以下の状態で、直前8本または16本の高値・安値を0.1ATR超えて終値が確定し、実体が0.5ATR以上なら次の分足始値で入ります。
- 押し戻りは、上記のブレイク成立後6本以内にブレイク水準へ戻り、同じ方向へ確定した足を見て入ります。形成中の足で押し目が完成したとは判定しません。1ATR以上の逆向き終値で待機を解除します。
- ダマシ逆張りは、収縮状態で直前高安を0.1ATR以上ヒゲで抜き、終値が水準の内側へ0.1ATR以上戻った足を見て逆方向へ入ります。

時間足1・5・15分、2種類の直前高安期間、H1方向フィルター有無、収縮比2通り、保有12・36本、SL1.5・3ATR、TP1・2・3Rの864設定です。H1フィルターは確定H1の終値とEMA20の傾きで判定します。ATR14はTRの単純平均です。収縮判定にはシグナル足より前の足を使います。

休場や大きな欠損をまたぐ候補を除外し、初回判定は確定足、約定は次の利用可能な分足始値です。同じ分足内でTPとSLに触れた場合はSL優先としました。スプレッドがSL幅の25%を超える場合は見送ります。

## ナンピン・マーチン併用

前半で固定した4つの初回候補に対し、各48通り、計192設定の追加幅・倍率・バスケット利確を前半で比較しました。各倍率の前半PF優先設定を固定し、3コスト×2レバレッジ上限×3保有コスト負荷で合計288シナリオを6年通算で評価しました。

この診断では追加系の選考から最低取引回数を外しましたが、正式採用条件の最低7,800件を緩和したものではありません。最大合計負の含み損の基準は50万円です。

観測した通算個別注文PFの最高は1.4234でした。収縮後ダマシ逆張りにATR6倍幅・倍率2・追加幅0.5倍のバスケット利確を組み合わせた設定で、固定0.30ドル・保有コスト負荷なし・最大レバレッジ1000倍の条件です。1,770件、純利益2,885,837.57円でした。これは288条件を観測した中の診断上の最高値です。後半を見て稼働用として採用した設定ではありません。

同じ設定で、1オンス1日あたり0.5ドルの保有コスト負荷を加えるとPF1.3129。1ドルの負荷ではPF0.6378でした。履歴Bid/AskのみではPF1.1887、さらに往復0.30ドルの不利約定を加えるとPF0.7507でした。履歴Bid/Ask条件の最大合計負の含み損は508,437.45円で、50万円を超えています。

したがってPF2、最低7,800件、純利益500万円、合計含み損50万円以内の同時達成には至っていません。

## コスト・約定の限界

固定0.30ドルは往復コストの検証仮定です。履歴Bid/Ask条件には別建て手数料・実スワップを加えていません。不利約定は入口・出口各0.15ドルです。

追加系の保有コストは、実際のXMスワップ履歴ではなく0・0.5・1米ドル/オンス/24時間の仮定です。経過時間で控除し、ブローカーの実際の曜日別付与を再現していません。

追加系は価格と負の含み損と証拠金を確認し、追加は1分あたり最大1件。建玉の固定上限は設けていません。維持率20%でバスケット全体を処分する近似です。実際の注文単位の強制決済と異なります。ゼロカットの負残高補填は含みません。

分足内は不利な方向の動きを先に扱います。ギャップで50万円の基準を越える場合があります。実ティックの順序と実約定を再現した結果ではありません。

## 監査

4つの初回候補で履歴切断を各4地点、計16通り実施し、シグナルの時刻・方向・ATRを照合しました。別のPython実装でも34,472個の初回シグナルを照合しました。

単発売買51,863件と、追加系775,973件の保存明細について、価格・ロット・保有コストから損益、PF、件数を再計算しました。追加系では個別注文PFとバスケットPFを区別しています。期末保有は清算し、損失を除外しません。

初回シグナルは独立実装で照合していますが、約定・追加エンジン全体を別実装で再現したものではありません。MT4コード・コンパイル・デモ約定・未使用データでの正式評価は未実施です。

## 再現

study.cpp、simulator.hppで初回候補を選考します。入力は既存の修正済みprices.csvです。

    g++ -std=c++17 -O3 study.cpp -o study
    ./study /path/to/prices.csv .
    g++ -std=c++17 -O3 audit.cpp -o audit
    ./audit /path/to/prices.csv .
    python verify.py

追加注文のシミュレーターはaveraging_engine.cppを使用します。追加条件は前回の50万円検証と同じです。

    g++ -std=c++17 -O3 averaging_engine.cpp -o averaging_engine
    mkdir -p grid_family0
    ./averaging_engine /path/to/prices.csv signals_family0.csv grid_family0
    python audit_grid.py grid_family0

family1、family2、frequencyも同様です。価格はこのフォルダには含めていません。ハッシュはsummary.jsonのinput_manifestを参照してください。

## 継続

今回の結果は正式採用条件に未達です。指標イベント、他銘柄との相関、独立した相場状態フィルターは今回の検証に含めていません。
'''
(root/'REPORT.md').write_text(report)
# One local include resolves both reuse paths without duplicating implementations.
engine=(root.parent/'averaging50_work/study.cpp').read_text()
(root/'averaging_engine.cpp').write_text(engine)
