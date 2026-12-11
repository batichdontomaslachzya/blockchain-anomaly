"""Comparisons on frozen, matched cohorts, including saved score distributions."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from .render import setup, grid, heat, label, MODEL, FEATURE, COLORS, BLUE, TEAL, ORANGE, GRAY, INK

C = "results/comparison/"


def curves_and_confusion(p, real):
    ml = p.read("results/models/predictions.parquet")
    wl = p.read("results/graph_kernels/predictions.parquet")
    an = p.read("results/anomaly_detection/predictions.parquet")
    chosen = p.table("anomaly_validation_selection")
    saved = []
    reference = None
    for row in real.itertuples(index=False):
        if row.method == "supervised_ml":
            q = ml[(ml.domain=="real") & (ml.split=="test") & (ml.model==row.model) &
                   (ml.feature_set==row.features)].rename(columns={"probability":"score"})
        elif row.method == "wl":
            approach, rep, depth = row.features.split(":")
            q = wl[(wl.domain=="real") & (wl.split=="test") & (wl.model==row.model) &
                   (wl.approach==approach) & (wl.representation==rep) & (wl.depth==int(depth[2:]))]
        else:
            c = chosen[(chosen.domain=="real") & (chosen.model==row.model) &
                       (chosen.feature_set==row.features)]
            assert len(c)==1
            q = an[(an.domain=="real") & (an.split=="test") & (an.model==row.model) &
                   (an.feature_set==row.features) & (an.parameter==c.iloc[0].parameter)]
        q = q.sort_values("tx_id")
        key = list(zip(q.tx_id, q.label, strict=True))
        assert len(q)==row.objects and q.tx_id.is_unique and q.label.sum()==row.positives
        if reference is None: reference = key
        assert key == reference
        assert np.isclose(average_precision_score(q.label,q.score),row.average_precision,atol=1e-10)
        cm = confusion_matrix(q.label,q.prediction,labels=[0,1])
        tn,fp,fn,tp = cm.ravel()
        assert np.isclose(2*tp/(2*tp+fp+fn),row.f1,atol=1e-10)
        saved.append((row,q,cm))
    src = [C+"selected_comparison.csv","results/models/predictions.parquet",
           "results/graph_kernels/predictions.parquet","results/anomaly_detection/predictions.parquet",
           C+"anomaly_validation_selection.csv"]
    fig = setup("PR-кривые на реальном test", "1 431 транзакция, 116 положительных меток; конфигурации зафиксированы ранее.", (12,7.2))
    axs = fig.subplots(1,2,sharex=True,sharey=True)
    for ax, title, subset in [(axs[0],"Классические ML и WL",saved[:5]),(axs[1],"Детекторы, обученные на контролях",saved[5:])]:
        for i,(r,q,_) in enumerate(subset):
            prec,rec,_=precision_recall_curve(q.label,q.score)
            ax.step(rec,prec,where="post",linewidth=1.7,color=COLORS[i],label=f"{label(r)} · AP {r.average_precision:.3f}")
        ax.axhline(116/1431,ls="--",color=GRAY,lw=1,label="Доля положительных 0,081")
        ax.set(xlim=(0,1),ylim=(0,1.03),title=title,xlabel="Полнота (Recall)")
        grid(ax,"both"); ax.legend(loc="upper center",bbox_to_anchor=(.5,-.19),fontsize=8)
    axs[0].set_ylabel("Точность (Precision)")
    p.save(fig,"precision_recall","PR-кривые реального фишинга",src,
           "PR из исходных сохранённых score; AP независимо сверена с comparison.",
           "Неразмеченные proxy-контроли не являются проверенными отрицательными. Test ретроспективный; score не обязательно вероятность.")
    fig=setup("Матрицы ошибок на реальном test","Абсолютные числа в ячейках; цвет — доля внутри строки. Порог выбран на validation.",(11,10))
    axs=fig.subplots(3,3)
    for ax,(r,q,cm) in zip(axs.flat,saved,strict=True):
        frac=cm/cm.sum(axis=1,keepdims=True)
        ax.imshow(frac,cmap="Blues",vmin=0,vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f"{cm[i,j]:,}".replace(","," ")+"\n"+f"{frac[i,j]*100:.1f}%",ha="center",va="center",color="white" if frac[i,j]>.60 else INK,fontsize=11,fontweight="bold")
        ax.set_title(label(r),fontsize=10)
        ax.set_xticks([0,1],["Нет сигнала","Сигнал"],fontsize=8)
        ax.set_yticks([0,1],["Контроль","Метка +"],fontsize=8)
        ax.tick_params(length=0)
        for spine in ax.spines.values():spine.set_visible(False)
    p.save(fig,"confusion_matrices","Матрицы ошибок реального фишинга",src,
           "Все девять матриц на одинаковой выборке, строки — сохранённые метки, столбцы — прогноз; F1 независимо проверена.",
           "Ошибки относительно proxy-контролей и издательских меток; не доказанные FP/FN реальных атак.")


def charts(p):
    sel=p.table("selected_comparison")
    real=sel.query('domain=="real" and split=="test"').copy().reset_index(drop=True)
    assert len(real)==9 and real.objects.eq(1431).all() and real.positives.eq(116).all()
    fig=setup("Сравнение методов обнаружения фишинга","Реальный test, n=1 431, 116 положительных; выбор по validation внутри соответствующих подходов.",(10,6.1))
    ax=fig.add_subplot()
    y=np.arange(len(real));ax.barh(y-.18,real.average_precision,.32,color=BLUE,label="Average Precision (AP)")
    ax.barh(y+.18,real.f1,.32,color=TEAL,label="F1")
    for i,r in real.iterrows():
        ax.text(r.average_precision+.012,i-.18,f"{r.average_precision:.3f}",va="center",fontsize=9)
        ax.text(r.f1+.012,i+.18,f"{r.f1:.3f}",va="center",fontsize=9)
    ax.axvline(116/1431,ls="--",color=GRAY,lw=1,label="Доля положительных")
    ax.set(yticks=y,yticklabels=[label(r) for r in real.itertuples()],xlim=(0,1.12),xlabel="Значение метрики")
    ax.invert_yaxis();grid(ax);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.14),ncol=3,fontsize=9)
    p.save(fig,"method_comparison","Сравнение ML, WL и детекторов",[C+"selected_comparison.csv",C+"cohort_checks.csv"],
           "AP и F1 фиксированных validation-конфигураций на одной когорте.",
           "Test ретроспективный; Elliptic Envelope неприменим, а не имеет нулевой AP. Отрицательные метки — proxy-контроли.")
    curves_and_confusion(p,real)

    ml=p.table("ml_metrics").query('domain=="real" and split=="test"')
    order=["baseline","graph_only","combined","combined_without_redundancy","heterogeneous_graph","topology_only","missingness_diagnostic"]
    mat=ml.pivot(index="model",columns="feature_set",values="average_precision").reindex(columns=order)
    fig=setup("Классические ML: вклад представления","Реальный test, одинаковая когорта. Полная ретроспективная матрица, не новый выбор победителя.",(11,4.8))
    ax=fig.add_subplot()
    im=heat(ax,mat.values,[FEATURE[x] for x in mat.columns],[MODEL[x] for x in mat.index],title="Average Precision (AP)")
    fig.colorbar(im,ax=ax,shrink=.8,label="AP")
    p.save(fig,"ml_feature_sets","Классические ML и наборы признаков",[C+"ml_metrics.csv",C+"cohort_checks.csv"],
           "Полные метрики пяти моделей по семи представлениям, включая низкие диагностические результаты.",
           "Ретроспективные значения, выбор модели не выполнялся по test.")

    a=p.table("ablation").query('domain=="real" and split=="test"')
    cols=["baseline_structural","baseline_connectivity","baseline_heterogeneous","combined"]
    mat=a.pivot(index="model",columns="feature_set",values="delta_average_precision").reindex(columns=cols)
    fig=setup("Абляция графовых признаков","ΔAP = AP расширенного набора − AP базового набора; реальный test, n=1 431.",(10,4.5))
    ax=fig.add_subplot(); im=heat(ax,mat.values,[FEATURE[x] for x in mat.columns],[MODEL[x] for x in mat.index],center=True,title="Прирост или снижение AP")
    fig.colorbar(im,ax=ax,shrink=.8,label="ΔAP")
    p.save(fig,"graph_ablation","Абляция графовых признаков",[C+"ablation.csv",C+"cohort_checks.csv"],
           "Парные разности AP относительно собственного baseline каждой модели.",
           "Зависимость от набора и модели; отрицательные эффекты сохранены, статистическая значимость не утверждается.")

    f=p.table("signer_metrics"); d=p.table("signer_graph_deltas")
    fig=setup("Неизвестные подписанты и вклад графов","Test без подписантов train: n=1 293, 110 положительных; группы без контролей — AP не определена.",(12,5.5))
    axs=fig.subplots(1,2)
    order=["common_baseline","shared_dedup_graph","strict_baseline","strict_dedup_graph"]
    mat=f.query('cohort=="unseen_train_signers"').pivot(index="model",columns="feature_set",values="average_precision").reindex(columns=order)
    im=heat(axs[0],mat.values,["Общие\nбазовые","Общие граф.\nбез дублей","Строгие\nбазовые","Строгие граф.\nбез дублей"],[MODEL[x] for x in mat.index],title="AP на одной когорте")
    fig.colorbar(im,ax=axs[0],shrink=.7)
    dd=d.query('cohort=="unseen_train_signers" and baseline=="strict_baseline"')
    yy=np.arange(len(dd));axs[1].barh(yy-.17,dd.delta_ap,.32,color=BLUE,label="ΔAP");axs[1].barh(yy+.17,dd.delta_f1,.32,color=TEAL,label="ΔF1")
    axs[1].axvline(0,color=GRAY,lw=1);axs[1].set(yticks=yy,yticklabels=[MODEL[x] for x in dd.model],xlabel="Разность метрик",title="Строгий графовый набор − baseline");grid(axs[1]);axs[1].legend()
    p.save(fig,"unseen_signers","Неизвестные подписанты",[C+"signer_metrics.csv",C+"signer_graph_deltas.csv",C+"signer_cohorts.csv"],
           "Сравнение одинаковых объектов unseen_train_signers; отдельные отрицательные ΔF1.",
           "Неизвестные подписанты не равны неизвестным связанным группам. Доверительные интервалы групп не оценимы.")

    m=p.table("missing_observations").query('split=="test"').copy()
    m["kind"]=m["mode"].str.split("-").str[0];m["rate"]=m["mode"].str.split("-").str[-1].astype(int)
    fig=setup("Неполная наблюдаемость: условное качество и полнота","Синтетические AAT, ISA, STMT; диапазоны по сохранённым конфигурациям, не доверительные интервалы.",(12,5.6))
    axs=fig.subplots(1,2)
    for kind,col,txt in [("events",BLUE,"Удаление событий"),("fields",ORANGE,"Маскирование полей")]:
        sub=m[m.kind==kind]
        for ax,metric in zip(axs,["end_to_end_recall","delta_paired_average_precision"]):
            s=sub.groupby("rate")[metric].agg(["min","median","max"])
            x=s.index.to_numpy()
            ax.fill_between(x,s["min"].to_numpy(),s["max"].to_numpy(),color=col,alpha=.16)
            ax.plot(x,s["median"],"o-",color=col,label=txt)
    axs[0].set(title="Полнота всего конвейера",ylabel="End-to-end Recall",ylim=(0,1.05))
    axs[1].set(title="AP на одинаковых сохранившихся объектах",ylabel="Δ парной AP")
    axs[1].axhline(0,color=GRAY,lw=1)
    for ax in axs:ax.set(xlabel="Доля маскирования, %",xticks=[10,25,50]);grid(ax,"both");ax.legend(loc="best")
    p.save(fig,"missing_observations","Неполная наблюдаемость",[C+"missing_observations.csv",C+"mask_survivor_checks.csv"],
           "Медиана и полный диапазон конфигураций на каждом уровне маски; парная AP только по сохранившимся объектам.",
           "Не объединённая AP разных семейств и не интервалы неопределённости; маскирование real не проводилось.")

    synth=sel.query('domain.str.startswith("synthetic_") and split=="test"',engine="python").copy()
    synth["family"]=synth.domain.str.replace("synthetic_","",regex=False)
    synth["kind"]=synth.apply(lambda r: "ML (выбор)" if r.method=="supervised_ml" else label(r),axis=1)
    mat=synth.pivot(index="kind",columns="family",values="average_precision").reindex(columns=["AAT","ISA","STMT"])
    fig=setup("Синтетические сценарии: качество около случайного","Исторические метки: AAT n=400/200; ISA и STMT n=200/100. Случайный ориентир AP=0,5.",(9,6.6))
    ax=fig.add_subplot();im=heat(ax,mat.values-.5,mat.columns,mat.index,center=True,title="AP относительно доли положительных (ΔAP)",annotations=[[f"{v:.3f}" for v in row] for row in mat.values])
    fig.colorbar(im,ax=ax,shrink=.8,label="AP − 0,5")
    p.save(fig,"synthetic_comparison","Сравнение на исторических синтетических метках",[C+"selected_comparison.csv"],
           "Ячейки — AP, цвет — отклонение от 0,5; конфигурации выбирались отдельно внутри каждого семейства.",
           "Синтетические метки намерений не доказанные метки атак; различие задач не позволяет напрямую сравнивать качество между семействами.")
