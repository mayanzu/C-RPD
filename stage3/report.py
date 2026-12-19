"""Final cross-artifact verification and a self-contained local reading index."""
from stage3.tables import *
from crpd.provenance import Run,source_hashes
import html
import platform
import matplotlib
import re

LABELS={
    "fig1_architecture":"图 1　物理链路、校准与调度",
    "fig2_e1_e2_fair":"图 2　合成信道与阶跃误差",
    "fig3_dtaci_dynamics":"图 3　阶跃对齐与逐种子采样覆盖",
    "fig4_real_traces_e3_e4":"图 4　离散 DVFS 与上海轨迹",
    "fig5_e5_e6_scale_ablation":"图 5　规模扩展、计时与消融",
    "fig_s1_learning_curves":"图 S1　训练与选模窗轨迹",
    "fig_s2_segments":"图 S2　上行重叠时序示意",
    "fig_s3_matched_load":"图 S3　匹配负载扫描",
    "fig_s4_ocv":"图 S4　延迟 OCV 和缺测压力"}
NAMES={
    "work_pct":"Work (%)","battery_viol_pct":"BV (%)","deadline_viol_pct":"DV (%)",
    "full_pct":"完整任务 (%)","end_queued_pct":"期末积压 (%)","net_j_slot":"净效用 (J/槽)",
    "joint21_sum":"2% / 1%","joint11_sum":"双 1%","scheduled_steps":"尝试数",
    "policy":"控制器","clock":"干扰","condition":"情形","delay_b":"延迟","noise_uj":"噪声 (µJ)",
    "stress":"缺测","users":"用户","superframe_interval":"刷新间隔",
    "channel":"信道","drift_mode":"漂移","load":"负载","deadline_ms":"时限 (ms)",
    "comparison":"配对差","metric":"指标","delta":"差值","low":"95% 下限","high":"95% 上限",
    "holm":"Holm p","p":"原始 p","n":"种子数","a":"左臂","b":"右臂",
    "barrier_mean_ms":"屏障均值","barrier_p95_ms":"屏障 P95","barrier_p99_ms":"屏障 P99",
    "barrier_timeout_pct":"屏障超时 (%)","serial_p99_ms":"串行 P99","serial_timeout_pct":"串行超时 (%)"}
def table(df,cols):
    d=df[cols].copy()
    for col in ["joint21_sum","joint11_sum"]:
        if col in cols:
            d[col]=d[col].map(lambda x:f"{int(x)}/10")
    if "clock" in cols:
        d["clock"]=d.clock.replace(dict(sync="同步",segmented="分段"))
    if "metric" in cols:
        d["metric"]=d.metric.replace(NAMES)
    return '<div class="scroll">'+d.rename(columns=NAMES).to_html(index=False,na_rep="—",border=0,
        float_format=lambda v:f"{v:.4f}" if abs(v)<1 else f"{v:.3f}")+"</div>"

def index():
    primary=read(TABLES/"primary.csv")
    assert len(primary)==3
    body=["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C-RPD | 第三阶段留出实验</title><style>
body{background:#f4f7f9;font:15px/1.75 "Segoe UI","Microsoft YaHei",sans-serif;color:#19314a;margin:auto;max-width:1220px;padding:30px}
header{background:#132d48;padding:30px 34px;color:white;border-top:5px solid #269787}
h1,h2,h3{line-height:1.3;margin:14px 0}h1{font-size:30px}h2{font-size:22px}h3{font-size:17px}
header small{color:#8ed8cd;font-weight:bold;letter-spacing:2px}
section,details{background:white;border:1px solid #e0e7eb;padding:20px 24px;margin:18px 0}
summary{font-size:18px;cursor:pointer;font-weight:bold;color:#132d48}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:7px 10px;text-align:right;border-bottom:1px solid #dce4e8}
th{background:#ecf4f6;position:sticky;top:0}td:first-child,th:first-child{text-align:left}
tr:hover{background:#f1faf7}a{color:#006d67;text-decoration:none;margin-right:15px}
.scroll{overflow:auto;max-height:620px;margin-top:12px}em{font-style:normal;color:#006d67}
nav{padding:14px 0 0;font-weight:600}img{display:block;max-width:100%;width:810px;margin:16px auto}
figure{margin:30px 0;border-top:1px solid #dce4e8}p{margin:9px 0}
@media print{body{padding:0;background:white}.scroll{overflow:visible;max-height:none}table{font-size:8px}figure{break-inside:avoid}}
</style><header><small>C-RPD　 /　 STAGE 03　 /　 HOLDOUT</small><h1>终版留出实验与正式计时</h1>
10 个配对种子 · 2100000–2100009　 |　E1–E6　 |　双通道五步长等权校准</header>
<nav><a href="#main">主检验</a><a href="#experiments">实验表</a><a href="#illustrations">图件</a><a href="#downloads">数据</a>
<a href="FREEZE.md">配置冻结</a><a href="manifest.json">运行清单</a></nav>
<section id="main"><h2>预设主检验</h2>
<p>差值为左臂减右臂，单位为百分点。区间按种子配对重采样 10,000 次。双侧符号翻转枚举 1,024 种组合，假设配对差对称，三项共用 Holm 校正。仅 Work 增加或 BV、DV 下降支持预设方向。</p>""",
    table(primary,["comparison","metric","n","a","b","delta","low","high","p","holm"]),
    """<p>所有其他比较为探索性。相同真实轨迹上的十个种子仅反映给定轨迹条件下的仿真变异。终版评价与本轮开发事件分离，历史投稿使用过同源数据。</p></section>
<section id="experiments"><h2>实验与复核</h2><p>表内为种子等权均值，联合达标按每个种子实际尝试量计算。2% / 1% 表示 BV ≤ 2% 且 DV ≤ 1%。双 1% 表示两者均不超过 1%。无尝试时风险缺失。净效用按交付等价比特与基站能耗计算，E3 另列准确率代理。完整区间、原始分子与分母详见 CSV。</p></section>"""]
    groups=[("E1","E1　信道与单支调度",["channel"]),
            ("E2","E2　误差漂移",["drift_mode"]),
            ("matched_load","E2　匹配负载扫描",["load"]),
            ("E3","E3　Alibaba / EUA 离散推理",["deadline_ms"]),
            ("E4","E4　上海轨迹与安全 RL",["clock"]),
            ("E5","E5　规模扩展",["users","superframe_interval"]),
            ("E6","E6　机制消融",["condition","load"]),
            ("buffers","E6　延迟与永久缺测",["condition","delay_b","noise_uj","stress"])]
    for key,title,cols in groups:
        d=read(TABLES/(key+".csv"))
        if key=="E6":
            d=d[~d.condition.str.startswith("ocv-")]
        body.append(f'<details><summary>{title}</summary><a href="tables/{key}.csv">明细 CSV</a>')
        if key in ["E1","E2","E3","E4","E5","E6"]:
            body.append(f'<a href="tables/{key}.tex">LaTeX 表体</a>')
        if key=="E4":
            body.append("<p>同步为持续重叠压力测试，分段为依据实际上传事件重算干扰的敏感性复核。两个模型共用同一选定检查点。</p>")
        body.append(table(d,cols+["policy","work_pct",*RISK,"full_pct","end_queued_pct","net_j_slot","scheduled_steps",
             "joint21_sum","joint11_sum"])+"</details>")
    body.append("""<details open><summary>E5　正式单线程计时</summary><p>单位为 ms。每组预热 100 槽，计时 1,000 槽，先逐种子计算分位数，再跨种子平均。屏障路径逐帧相加 max A + 中央总时长 + max B。串行实测为决策加反馈。两个指标都不含通信及同步等待。超时按大于 10 ms 计。</p>""")
    body.append(table(read(TABLES/"timing.csv"),["users","superframe_interval","policy","barrier_mean_ms",
        "barrier_p95_ms","barrier_p99_ms","barrier_timeout_pct","serial_p99_ms","serial_timeout_pct"])+"</details>")
    a=read(TABLES/"timing_active_pooled.csv")
    a=a[a.superframe_interval==1].copy()
    a=a.rename(columns={"forward_slots":"前向帧数","fraction_pct":"前向占比 (%)","total_slots":"计时帧数"})
    body.append("<details open><summary>E5　前向帧诊断</summary><p>事后诊断。只在出现网络前向的槽内合并十个种子计算分位数。该子集既不等同于满载，也不代表所有已尝试任务。主表仍保留全槽口径。</p>")
    body.append(table(a,["users","policy","计时帧数","前向帧数","前向占比 (%)","barrier_p99_ms",
                      "serial_p99_ms","serial_timeout_pct"])+"</details>")
    body.append('<section id="illustrations"><h2>图件</h2>')
    for f,title in LABELS.items():
        body.append(f'<figure><h3>{title}</h3>'+''.join(
            f'<a href="figures/{f}.{ext}">{ext.upper()}</a>' for ext in ("pdf","svg","png"))+
            f'<img loading="lazy" src="figures/{f}.png" alt="{title}"></figure>')
    body.append('</section><section id="downloads"><h2>数据与审计</h2>')
    for path in [TABLES,OUT,E5]:
        body.append(f'<h3>{path.name}</h3>')
        for p in sorted(path.glob("*.csv")):
            body.append(f'<a href="{path.name}/{p.name}">{p.name}</a> ')
    body.append("</section></html>")
    (BASE/"index.html").write_text("\n".join(body),encoding="utf8")


def check_outputs():
    for f in LABELS:
        for ext in ("pdf","svg","png"):
            assert (FIGS/(f+"."+ext)).stat().st_size>2000
    assert len(list(FIGS.glob("*")))==len(LABELS)*3
    for ref in re.findall(r'(?:href|src)="([^"]+)"',(BASE/"index.html").read_text(encoding="utf8")):
        if not ref.startswith("#") and ref!="manifest.json":
            assert (BASE/ref).is_file(),ref
    expected=summarize()
    assert set(TABLES.glob("*.csv"))=={TABLES/(name+".csv") for name in expected}
    for k,v in expected.items():
        got=read(TABLES/(k+".csv"))
        pd.testing.assert_frame_equal(v.reset_index(drop=True),got,check_dtype=False,rtol=1e-10,atol=1e-10)
    for f in ("E1","E2","E3","E4","E5","E6"):
        tex=(TABLES/(f+".tex")).read_text(encoding="utf8")
        assert tex.count(r"\\")==len(expected[f])+1
    assert sha256(ROOT/"paper/main.tex")=="91a22211ea6449631138f2629e07fe5039cd0854641b225210cc823f242af244"


def seal():
    if (BASE/"manifest.json").exists():
        raise FileExistsError("Already sealed")
    index()
    check_outputs()
    assets={}
    for d in (TABLES,FIGS):
        for p in sorted(d.glob("*")):
            assets[p.relative_to(BASE).as_posix()]=describe(p)
    children={d.name:sha256(d/"manifest.json") for d in (E5,OUT)}
    config=dict(components=children,protocol=sha256(PROTOCOL),windows=windows(),
        primary=["E1-SL Work Opt - Opt-Binary","E2 step BV Opt - FixedShare","E2 step DV Opt - FixedShare"],
        paired_bootstrap=dict(seed=73193,resamples=10000,percentiles=[.025,.975],unit="seed"),
        testing="exact two-sided sign flips, Holm family of three, alpha .05",
        plots=dict(library="matplotlib",version=matplotlib.__version__,dpi=600),
        performance_config="performance/jobs.json.gz",timing_config="E5/manifest.json",
        estimand="Means of seed rates. Trace results conditional on the final event pool.")
    run=Run(BASE,"Stage3",SEEDS,config)
    run.data["assets"]=assets
    run.data["extra_sources"]={p.relative_to(ROOT).as_posix():sha256(p)
        for p in sorted((ROOT/"stage3").glob("*")) if p.suffix in (".py",".md")}
    run.data["paper_main_sha256"]=sha256(ROOT/"paper/main.tex")
    for name in ["FREEZE.md","index.html","tests.txt","README.md"]:
        run.data["outputs"][name]=describe(BASE/name)
    for p in sorted(BASE.glob("*.log")):
        run.data["outputs"][p.name]=describe(p)
    for key in ["primary","summary","timing"]:
        name=key+".csv"
        run.plan(name,assets["tables/"+name]["rows"])
        (BASE/name).write_bytes((TABLES/name).read_bytes())
    run.finish()
    verify_files(BASE)


if __name__=="__main__":
    init()
    if "--seal" in sys.argv:
        seal()
    else:
        if not (BASE/"manifest.json").exists():
            index()
        else:
            verify_files(BASE)
        check_outputs()
        print("PASS: tables independently regenerated, weights, coverage, referenced figures and paper hash")
