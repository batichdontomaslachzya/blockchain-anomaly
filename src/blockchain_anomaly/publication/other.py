"""Visualize frozen sandwich, transfer and simulation studies."""
import numpy as np
from .render import setup, grid, heat, label, row_label, MODEL, FEATURE, METRIC, BLUE, TEAL, ORANGE, GRAY

C = "results/comparison/"


def charts(p):
    sel=p.table("selected_comparison")
    s=sel.query('domain=="sandwich" and split in ["test","held_out"]').copy()
    s["name"]=s.apply(label,axis=1)
    mat=s.pivot(index="name",columns="split",values="average_precision")
    fig=setup("Sandwich: синтетические кандидаты","Каждый split: 200 кандидатов, 100 положительных; разные split не объединяются.",(10,6))
    ax=fig.add_subplot();y=np.arange(len(mat))
    ax.barh(y-.18,mat["test"],.33,color=BLUE,label="Test");ax.barh(y+.18,mat["held_out"],.33,color=TEAL,label="Held-out")
    ax.axvline(.5,ls="--",color=GRAY,label="Доля положительных")
    for i,(_,r) in enumerate(mat.iterrows()):
        ax.text(r["test"]+.012,i-.18,f'{r["test"]:.3f}',va="center",fontsize=9)
        ax.text(r["held_out"]+.012,i+.18,f'{r["held_out"]:.3f}',va="center",fontsize=9)
    ax.set(yticks=y,yticklabels=mat.index,xlim=(0,1),xlabel="AP");ax.invert_yaxis();grid(ax);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=2)
    p.save(fig,"sandwich_synthetic","Sandwich: синтетические кандидаты",[C+"selected_comparison.csv",C+"cohort_checks.csv"],
           "ML, фиксированные правила и control-trained методы; обе оценки показаны раздельно.",
           "Отдельные синтетические выборки; не измерение специфичности реальных атак.")

    r=p.table("sandwich_real_episodes").merge(p.table("sandwich_real_matched"),on=["model","feature_set"],validate="one_to_one")
    r["name"]=[row_label(x) for x in r.itertuples()];r=r.sort_values(["feature_set","model"])
    fig=setup("Sandwich: реальные эпизоды и сопоставленные кандидаты","72 размеченных эпизода; точное покрытие 45, инклюзивное 55. Отдельно: 49 пар кандидатов.",(13,9))
    axs=fig.subplots(1,2,sharey=True);y=np.arange(len(r))
    axs[0].barh(y-.17,r.exact_detected,.32,color=BLUE,label="Точное обнаружение")
    axs[0].barh(y+.17,r.inclusive_detected,.32,color=TEAL,label="Инклюзивное")
    axs[0].axvline(45,ls=":",color=BLUE);axs[0].axvline(55,ls=":",color=TEAL)
    axs[1].barh(y-.17,r.positive_alerts,.32,color=BLUE,label="Положительные")
    axs[1].barh(y+.17,r.unlabeled_alerts,.32,color=ORANGE,label="Неразмеченные")
    axs[0].set(yticks=y,yticklabels=r.name,xlim=(0,75),title="Обнаруженные эпизоды",xlabel="Число эпизодов")
    axs[1].set(xlim=(0,52),title="Сигналы на 49 парах",xlabel="Число кандидатов")
    axs[0].invert_yaxis()
    for ax in axs:grid(ax);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),fontsize=9)
    p.save(fig,"sandwich_real","Sandwich: реальные эпизоды",[C+"sandwich_real_episodes.csv",C+"sandwich_real_matched.csv"],
           "Все 18 конфигураций; отдельные счётчики на эпизодах и на matched-кандидатах.",
           "Неразмеченные сигналы не являются доказанными ложными срабатываниями; истинная специфичность не установлена.")

    t=p.table("transfer_metrics").query('split=="test" and cohort=="all" and source!=target')
    fs=["common_baseline","common_graph","strict_baseline","strict_graph"]
    models=["logistic_regression","random_forest","catboost"]; families=["synthetic_AAT","synthetic_ISA","synthetic_STMT"]
    for direction in ("real_to_synthetic","synthetic_to_real"):
        is_real=direction=="real_to_synthetic"
        sub=t[(t.source=="real") if is_real else (t.target=="real")].copy()
        other="target" if is_real else "source"
        title="Перенос: реальные → синтетические данные" if is_real else "Перенос: синтетические → реальные данные"
        subtitle=("В каждой целевой семье доля положительных 0,5; сравниваются методы внутри этой семьи." if is_real else "Один реальный test: n=1 431, 116 положительных (0,081); показаны AP и доля сигналов.")
        fig=setup(title,subtitle,(13,5.2));axs=fig.subplots(1,3,sharey=True)
        for ax,model in zip(axs,models,strict=True):
            q=sub[sub.model==model]
            ap=q.pivot(index="feature_set",columns=other,values="average_precision").reindex(index=fs,columns=families)
            alert=q.pivot(index="feature_set",columns=other,values="alert_fraction").reindex(index=fs,columns=families)
            ann=[[f"{ap.iloc[i,j]:.3f}\n{100*alert.iloc[i,j]:.0f}% сигн." for j in range(3)] for i in range(4)]
            im=heat(ax,ap.values,["AAT","ISA","STMT"],[FEATURE[x] for x in fs],title=MODEL[model],annotations=ann)
        fig.colorbar(im,ax=axs,shrink=.75,label="AP")
        p.save(fig,direction,title,[C+"transfer_metrics.csv",C+"cohort_checks.csv"],
               "Верхняя строка каждой ячейки — AP, нижняя — процент сигналов при пороге исходного validation.",
               "Отдельные целевые когорты; сравнение между разными распространённостями не эквивалентно сравнению на одном test. Синтетические метки исторические.")

    k=p.table("calibration_ks");fig=setup("Калибровка фоновой активности симулятора","Средняя KS distance по трём seed; меньше — лучше. Сопоставление на замороженном real train.",(12,7))
    axs=fig.subplots(1,2,sharey=True)
    for ax,co,title in zip(axs,["proxy_controls","all_train"],["Proxy-контроли train","Весь real train"],strict=True):
        q=k[k.cohort==co].set_index("metric").reindex(list(METRIC))
        y=np.arange(len(q));ax.barh(y-.17,q.old,.32,color=GRAY,label="Старый");ax.barh(y+.17,q.new,.32,color=TEAL,label="Калиброванный")
        ax.set(yticks=y,yticklabels=[METRIC[x] for x in q.index],xlim=(0,1.04),xlabel="KS distance",title=title+f"\nСреднее: {q.old.mean():.3f} → {q.new.mean():.3f}")
        grid(ax);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=2)
    axs[0].invert_yaxis()
    p.save(fig,"simulation_calibration","Калибровка симулятора",[C+"calibration_ks.csv",C+"calibration_distributions.csv"],
           "12 характеристик, старый и новый режимы, отдельно два reference train-когорта; сохранены отсутствие улучшения и ухудшения.",
           "Калибровка по train, не независимое доказательство реализма и не проверка качества моделей.")

    b=p.table("intent_behavior"); bg=b[b.unit=="background"].iloc[0]; epi=b[b.unit=="episode"]
    cols=["authority_change","invoke_payment","multi_payment"]
    fig=setup("Наблюдаемое поведение не специфично для намерения","36 изолированных миров; 12 эпизодов каждого семейства, 1 152 фоновые транзакции.",(10,5.1))
    ax=fig.add_subplot()
    vals=[bg[x+"_sum"]/bg[x+"_count"] for x in cols]
    ev=[epi.loc[epi.family==fam,x+"_sum"].iloc[0]/12 for fam,x in zip(["AAT","ISA","STMT"],cols,strict=True)]
    y=np.arange(3)
    ax.barh(y-.18,ev,.32,color=BLUE,label="Эпизоды соответствующего шаблона")
    ax.barh(y+.18,vals,.32,color=TEAL,label="Фоновые транзакции")
    for i,v in enumerate(vals):ax.text(v+.015,i+.18,f"{v:.1%}",va="center")
    ax.set(yticks=y,yticklabels=["AAT: изменение полномочий","ISA: вызов и платёж","STMT: несколько платежей"],xlim=(0,1.14),xlabel="Доля объектов с наблюдаемым признаком")
    ax.invert_yaxis();grid(ax);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=2)
    p.save(fig,"observable_behavior","Неспецифичность наблюдаемого поведения",[C+"intent_behavior.csv",C+"intent_collisions.csv"],
           "Частоты наблюдаемого поведения в соответствующем шаблоне и фоновом потоке.",
           "Единицы наблюдения различны (эпизоды и транзакции); это описательные доли, не precision/recall и не сравнительная классификация.")
