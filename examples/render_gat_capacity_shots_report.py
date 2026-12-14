"""Presentation-only companion to the sealed capacity/shots experiment.

Reads saved CSV/JSON results; never imports the model or trains/evaluates a fit.
The original reports, selections, sources and completion receipt remain intact.
Run with the research Python environment and the experiment directory as argument.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd


COLORS = {"S0": "#858c98", "E_FOR": "#245ec4", "D_FOR10": "#b76b21"}
ROUTES = {"S0": "No shots", "E_FOR": "Edge shots", "D_FOR10": "Rolling shots"}
RECIPES = ["time_B/N", "time_C/E1", "time_B/CD_DW"]
RECIPE_NAMES = {"time_B/N": "N", "time_C/E1": "C/E1", "time_B/CD_DW": "CD_DW"}
SELECTED = "time_B/N/d32/E_FOR"
BASELINE = "time_B/N/d32/S0"
OUTER_LEADER = "time_C/E1/d32/E_FOR"
INK = "#17263c"
SEEDS = [17, 42, 73]
LINESTYLES = {17: "-", 42: "--", 73: ":"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def label(model):
    if not model.startswith("time_"):
        return {"selected": "Selected procedure", "fitting_goal_mean": "Constant goal rates",
                "pooled_logistic": "Pooled logistic", "league_logistic": "League logistic",
                "league_frequency": "League frequency"}.get(model, model)
    family, recipe, width, route = model.split("/")
    return f"{RECIPE_NAMES[family + '/' + recipe]} · {width[1:]} · {ROUTES[route].lower()}"


def comparison(first, second):
    return f"+1 {first} + -1 {second}"


def markdown_table(frame):
    rows = [list(frame.columns), ["---"] * len(frame.columns), *frame.astype(str).values.tolist()]
    return "\n".join("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |" for row in rows)


def styled_axis(ax, xgrid=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c7ced8")
    ax.tick_params(colors=INK, length=3)
    if xgrid:
        ax.grid(axis="x", color="#e5e9ef", linewidth=.7)
    ax.set_axisbelow(True)


def legend_routes(ax, at="lower right"):
    ax.legend(handles=[Line2D([0], [0], marker="o", color=COLORS[r], lw=0,
                            label=ROUTES[r], markersize=7) for r in COLORS],
              loc=at, frameon=False, fontsize=10)


class Report:
    def __init__(self, run):
        self.run = Path(run).resolve()
        self.output = self.run / "visual_report"
        self.charts = self.output / "charts"
        self.charts.mkdir(parents=True, exist_ok=True)
        self.inputs = {}
        self.figures = {}
        self.sections = []
        self.markdown = []
        self.protocol = self.read_json("PROTOCOL.json")
        self.selection = self.read_json("SELECTION.json")
        self.complete = self.read_json("COMPLETE.json")
        self.audit = self.read_json("00_preparation/final_audit.json")
        self.scores = self.read_csv("04_comparisons/scores_mean.csv")
        self.seed_scores = self.read_csv("04_comparisons/scores_by_seed.csv")
        self.contrasts = self.read_csv("04_comparisons/contrast_summary.csv")
        self.intervals = self.read_csv("04_comparisons/paired_intervals.csv")
        self.resources = self.read_csv("04_comparisons/resources.csv")
        self.curves = self.read_csv("04_comparisons/learning_curves.csv")
        self.paired_curves = self.read_csv("04_comparisons/paired_learning_curves.csv")
        self.leagues = self.read_csv("04_comparisons/paired_league_differences.csv")
        self.paired_seeds = self.read_csv("04_comparisons/paired_seed_differences.csv")
        self.goals = self.read_csv("04_comparisons/goal_scores_mean.csv")
        self.outer = self.scores.query("split=='outer' and fold=='combined' and view=='raw' and aggregation=='micro'").set_index("model")
        self.neural = self.outer.loc[[c for c in self.outer.index if c.startswith("time_")]].sort_values("log_loss")
        self.resource_means = self.resources.groupby("configuration").mean(numeric_only=True)
        self.facts = {}

    def read_json(self, name):
        self.inputs[name] = digest(self.run / name)
        return json.loads((self.run / name).read_text(encoding="utf-8"))

    def read_csv(self, name):
        self.inputs[name] = digest(self.run / name)
        return pd.read_csv(self.run / name)

    def save(self, fig, name, title, alt, source):
        fig.savefig(self.charts / f"{name}.svg", bbox_inches="tight", facecolor="white")
        fig.savefig(self.charts / f"{name}.png", bbox_inches="tight", facecolor="white", dpi=160)
        plt.close(fig)
        self.figures[name] = dict(title=title, alt=alt, source=source)
        return name

    def figure(self, name, caption="", classes=""):
        f = self.figures[name]
        svg=(self.charts / f"{name}.svg").read_bytes()
        uri = "data:image/svg+xml;base64," + base64.b64encode(svg).decode()
        viewbox=re.search(rb'viewBox="([^"]+)"',svg).group(1).decode().split()
        width,height=map(lambda v:round(float(v)),viewbox[2:])
        source = f["source"] if isinstance(f["source"], list) else [f["source"]]
        links = " · ".join(f'<a href="{html.escape(s)}">{html.escape(Path(s).name)}</a>' for s in source)
        return (f'<figure class="evidence {classes}" data-figure="{name}"><div class="plot-scroll" tabindex="0" aria-label="Scrollable chart: {html.escape(f["title"])}">'
                f'<img src="{uri}" width="{width}" height="{height}" alt="{html.escape(f["alt"])}"></div>'
                f'<figcaption>{caption}<span class="figure-links"><a download href="visual_report/charts/{name}.svg">SVG</a> · '
                f'<a download href="visual_report/charts/{name}.png">PNG</a> · Source: {links}</span></figcaption></figure>')

    def table(self, frame, columns=None, names=None, precision=6):
        d = frame.copy()
        if columns:
            d = d[columns]
        if names:
            d = d.rename(columns=names)
        return '<div class="table-scroll" tabindex="0">' + d.to_html(index=False, border=0, classes="data-table", float_format=lambda v: f"{v:.{precision}f}", escape=True) + '</div>'

    def section(self, identifier, number, title, lead, body, md_extra=""):
        self.sections.append(f'<section id="{identifier}"><p class="section-number">{number}</p><h2>{title}</h2><p class="lead">{lead}</p>{body}</section>')
        plain = re.sub("<[^>]+>", "", lead)
        self.markdown.append(f"## {number}. {title}\n\n{html.unescape(plain)}\n\n{md_extra}\n")

    def mdfig(self, name, caption=""):
        return f'![{self.figures[name]["alt"]}](visual_report/charts/{name}.png)\n\n{caption}\n'

    def verify_sources(self):
        assert self.audit["status"] == "passed"
        assert self.complete["represented"] == 108
        assert len(self.resources) == 108 and len(self.neural) == 18
        assert self.resources.reused.sum() == 6
        assert self.audit["playoff_targets"] == self.audit["playoff_history"] == 0
        assert set(self.selection["selected"].values()) == {SELECTED}
        assert self.neural["count"].eq(8473).all()
        # Reconcile presented scores against separately scored seeds, never an ensemble.
        raw = self.seed_scores.query("split=='outer' and fold=='combined' and view=='raw' and aggregation=='micro'")
        recomputed = raw.groupby("model")[["log_loss", "rps", "draw_log_loss"]].mean()
        np.testing.assert_allclose(recomputed.loc[self.neural.index], self.neural[["log_loss", "rps", "draw_log_loss"]], atol=1e-12, rtol=0)
        np.testing.assert_allclose(self.outer.log_loss, self.outer.draw_log_loss + self.outer.winner_contribution, atol=1e-12, rtol=0)
        for row in self.contrasts.itertuples():
            terms = re.findall(r"([+-]1) (time_[^ ]+)", row.contrast)
            expected = sum(int(sign) * self.outer.loc[model, row.metric] for sign, model in terms)
            assert abs(expected - row.difference) < 1e-12
            assert row.lower <= row.upper
        for name, sha in self.inputs.items():
            if name != "COMPLETE.json":
                assert self.complete["files"][name] == sha, name
        selected_effect = self.contrasts[self.contrasts.contrast.eq(comparison(SELECTED, BASELINE))].set_index("metric")
        for recipe in RECIPES:
            for width in (16,32):
                control=f"{recipe}/d{width}/S0"
                edge=f"{recipe}/d{width}/E_FOR"
                rolling=f"{recipe}/d{width}/D_FOR10"
                for metric in ("log_loss","rps"):
                    assert self.outer.loc[edge,metric] < self.outer.loc[rolling,metric] < self.outer.loc[control,metric]
                    interval=self.contrasts[(self.contrasts.contrast==comparison(edge,control))&(self.contrasts.metric==metric)].iloc[0]
                    assert interval.upper < 0
        assert selected_effect.loc['log_loss','combined_seeds_improved']==3
        assert selected_effect.loc['log_loss','fold_seed_pairs_improved']==6
        assert selected_effect.loc['log_loss','leagues_improved']==11
        self.facts = {
            "selected": SELECTED, "outer_leader": self.neural.log_loss.idxmin(),
            "selected_outer": self.outer.loc[SELECTED, ["log_loss", "rps", "draw_log_loss"]].to_dict(),
            "selected_vs_control": selected_effect[["difference", "lower", "upper", "combined_seeds_improved", "fold_seed_pairs_improved", "leagues_improved"]].to_dict("index"),
            "new_training_hours": self.resources.new_fit_seconds.sum() / 3600,
            "new_mean_updates": self.resources.loc[~self.resources.reused, "completed_updates"].mean(),
        }

    def architecture(self):
        fig, ax = plt.subplots(figsize=(12, 5.9))
        ax.set(xlim=(0, 12), ylim=(0, 6)); ax.axis("off")
        def box(x, y, w, h, title, subtitle, color=INK, fill="#f3f6fa"):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.05,rounding_size=.08", fc=fill, ec=color, lw=1.2))
            ax.text(x+w/2, y+h*.67, title, ha="center", va="center", color=color, fontsize=12, fontweight="bold")
            ax.text(x+w/2, y+h*.29, subtitle, ha="center", va="center", color=INK, fontsize=10.5, linespacing=1.5)
        def arrow(a, b, color=INK, style="-"):
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.5, linestyle=style))
        box(.15, 2.55, 2.35, 1.15, "Eligible history", "Past matches only\nTarget result excluded")
        box(3.1, 2.55, 2.4, 1.15, "Shared GAT", "2 layers · width 16 / 32\nExplicit time features")
        box(6.15, 2.55, 2.35, 1.15, "Fixture vector", "Home + away states\nAvailable fixture inputs")
        box(9.2, 3.1, 2.45, 1.0, "Outcome head", "Home / draw / away")
        box(9.2, 1.35, 2.45, 1.1, "Goal head · C only", "Home + away goal rates\nAuxiliary supervision")
        arrow((2.55, 3.12), (3.05, 3.12)); arrow((5.55, 3.12), (6.1, 3.12))
        arrow((8.55, 3.3), (9.15, 3.6)); arrow((8.55, 2.8), (9.15, 1.9), style="--")
        box(2.65, 4.65, 3.3, .95, "E_FOR · edge shots", "Total shots + off-target shots\nReceiver perspective, each layer", COLORS["E_FOR"], "#eef4ff")
        arrow((4.3, 4.58), (4.3, 3.78), COLORS["E_FOR"])
        box(5.55, .4, 3.45, 1.05, "D_FOR10 · rolling shots", "Last 10 same-league games\nMeans + observation fractions", COLORS["D_FOR10"], "#fff5e9")
        arrow((7.28, 1.52), (7.28, 2.47), COLORS["D_FOR10"])
        ax.text(.2, .85, "S0: no shot inputs\nEach fit uses one shot route.", fontsize=11, color="#526073", linespacing=1.6)
        ax.text(9.2, .35, "Goal rates do not feed\nthe outcome head.", fontsize=10.5, color="#526073", linespacing=1.5)
        self.save(fig, "architecture", "Where shots enter the model", "Historical edge shots enter both GAT layers. Rolling shot summaries enter the fixture representation. The optional goal head runs in parallel with the outcome head.", "PROTOCOL.json")

    def selection_plot(self):
        models = [SELECTED, OUTER_LEADER]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
        for ax, fold in zip(axes[:2], ["fold_1", "fold_2"]):
            values = [self.selection["scores"][fold][m] for m in models]
            for y, (model, value) in enumerate(zip(models, values)):
                ax.plot(value, y, marker="o" if y==0 else "^", color=COLORS["E_FOR"], ms=10)
                ax.annotate(f"{value:.6f}", (value, y), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=10)
            span=max(values)-min(values)
            ax.set(xlim=(min(values)-span*.8, max(values)+span*.8), ylim=(1.7, -.7), yticks=[0,1], yticklabels=["N32", "C/E1 · 32"], xlabel="Inner CE ↓")
            ax.set_title(f"Fold {fold[-1]} · selection", loc="left", fontsize=12, pad=16)
            ax.xaxis.set_major_locator(MaxNLocator(3)); ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f")); styled_axis(ax)
        ax=axes[2]
        values=[self.outer.loc[m,"log_loss"] for m in models]
        for y,value in enumerate(values):
            ax.plot(value,y,marker="o" if y==0 else "^",color=COLORS["E_FOR"],ms=10)
            ax.annotate(f"{value:.6f}",(value,y),xytext=(0,14),textcoords="offset points",ha="center",fontsize=10)
        span=max(values)-min(values)
        ax.set(xlim=(min(values)-span*.8,max(values)+span*.8),ylim=(1.7,-.7),yticks=[0,1],yticklabels=["N32", "C/E1 · 32"],xlabel="Combined outer CE ↓")
        ax.set_title("Later outer periods · evaluation",loc="left",fontsize=12,pad=16)
        ax.xaxis.set_major_locator(MaxNLocator(3)); ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"));styled_axis(ax)
        fig.tight_layout(w_pad=2.3)
        self.save(fig,"selection","Selection versus evaluation","N32 has lower inner CE in both folds. C/E1 width 32 has lower combined outer CE. Each panel uses its own labeled CE scale.",["SELECTION.json","04_comparisons/scores_mean.csv"])

    def scoreboard(self):
        for metric, name in [("log_loss","CE"),("rps","RPS"),("draw_log_loss","draw CE")]:
            fig,ax=plt.subplots(figsize=(10.5,7.1))
            rows=self.neural
            for y,(model,row) in enumerate(rows.iterrows()):
                route=model.rsplit("/",1)[1]; marker="o" if "/d16/" in model else "s"
                ax.scatter(row[metric],y,color=COLORS[route],marker=marker,s=62,zorder=3)
                if model==SELECTED: ax.scatter(row[metric],y,facecolors="none",edgecolors=INK,s=180,linewidths=1.5,zorder=4)
                ax.text(1.018,y,f"{row[metric]:.6f}",transform=ax.get_yaxis_transform(),va="center",fontsize=10.5)
            ax.set(yticks=range(len(rows)),yticklabels=[label(m) for m in rows.index],ylim=(len(rows)-.4,-.7),xlabel=f"Combined outer {name} · lower is better")
            lo,hi=rows[metric].min(),rows[metric].max(); ax.set_xlim(lo-(hi-lo)*.15,hi+(hi-lo)*.1)
            ax.xaxis.set_major_locator(MaxNLocator(5));ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"));styled_axis(ax)
            ax.set_title("All 18 configurations · ordered by outer CE",loc="left",pad=21,fontsize=14,fontweight="bold")
            fig.subplots_adjust(left=.29,right=.86,bottom=.11,top=.9)
            self.save(fig,f"scoreboard_{metric}",f"All configuration {name} scores",f"Outer {name} for all 18 cells, each seed scored separately. Ring marks the protocol-selected N32 with edge shots. Circle: width 16. Square: width 32.","04_comparisons/scores_mean.csv")

    def effects(self):
        for metric,name in [("log_loss","CE"),("rps","RPS"),("draw_log_loss","draw CE")]:
            fig,ax=plt.subplots(figsize=(10.5,5.1))
            groups=[(recipe,width) for recipe in RECIPES for width in (16,32)]
            for y,(recipe,width) in enumerate(groups):
                for route,offset in [("E_FOR",-.12),("D_FOR10",.12)]:
                    key=comparison(f"{recipe}/d{width}/{route}",f"{recipe}/d{width}/S0")
                    row=self.contrasts[(self.contrasts.contrast==key)&(self.contrasts.metric==metric)].iloc[0]
                    ax.errorbar(row.difference,y+offset,xerr=[[row.difference-row.lower],[row.upper-row.difference]],fmt="o" if route=="E_FOR" else "s",color=COLORS[route],capsize=3,ms=6,lw=1.5)
            ax.axvline(0,color=INK,lw=1)
            ax.set(yticks=range(6),yticklabels=[f"{RECIPE_NAMES[r]} · width {w}" for r,w in groups],ylim=(5.6,-.6),xlabel=f"Change in outer {name} versus the matching no-shots control\nNegative values favor shots")
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f" if metric=="log_loss" else "%.4f"));styled_axis(ax)
            ax.legend(handles=[Line2D([0],[0],marker="o" if r=="E_FOR" else "s",color=COLORS[r],label=ROUTES[r],lw=1.5) for r in ("E_FOR","D_FOR10")],loc="lower left",frameon=False,ncol=2,bbox_to_anchor=(0,1.01))
            fig.tight_layout()
            self.save(fig,f"effects_{metric}",f"Paired shot effects on {name}",f"Paired {name} changes and 95% four-week block bootstrap intervals for all six recipe-width pairs and both shot routes. Zero is the no-difference reference.","04_comparisons/contrast_summary.csv")

    def decomposition(self):
        base=self.outer.loc[BASELINE]; shot=self.outer.loc[SELECTED]
        draw=base.draw_log_loss-shot.draw_log_loss
        winner=base.winner_contribution-shot.winner_contribution
        total=base.log_loss-shot.log_loss
        assert abs(draw+winner-total)<1e-12
        self.facts["winner_share_of_ce_reduction"]=float(winner/total)
        fig,ax=plt.subplots(figsize=(10.5,2.4))
        ax.barh([0],[winner],color=COLORS["E_FOR"],height=.42,label="Conditional-winner contribution")
        ax.barh([0],[draw],left=[winner],color="#8baee8",height=.42,label="Draw / non-draw component")
        ax.text(winner/2,0,f"Winner contribution\n{winner:.6f}  ({winner/total:.0%})",ha="center",va="center",color="white",fontsize=11,fontweight="bold")
        ax.annotate(f"Draw component\n{draw:.6f}  ({draw/total:.0%})",(winner+draw/2,.24),xytext=(winner+draw/2,.56),ha="center",va="center",fontsize=10,arrowprops=dict(arrowstyle="-",color=INK))
        ax.set(xlim=(0,total*1.08),ylim=(-.5,.9),yticks=[],xlabel="Reduction in outer three-class CE · N32 edge shots versus N32 no shots")
        ax.set_xticks([0,.001,.002,.003]);ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"));styled_axis(ax);fig.tight_layout()
        self.save(fig,"ce_decomposition","Where the CE improvement comes from","About 86 percent of the selected model's CE reduction is in the non-draw weighted conditional-winner contribution; about 14 percent is in draw versus non-draw loss.","04_comparisons/scores_mean.csv")

    def consistency(self):
        key=comparison(SELECTED,BASELINE)
        league_names={v["competition_id"]:k.replace("_"," ") for k,v in self.protocol["catalog"].items()}
        df=self.leagues[(self.leagues.contrast==key)&(self.leagues.fold=="combined")&(self.leagues.view=="raw")].sort_values("log_loss")
        fig,axes=plt.subplots(1,2,figsize=(11.5,5.7),gridspec_kw={"width_ratios":[1.7,1]})
        ax=axes[0]
        for y,row in enumerate(df.itertuples()):
            ax.plot([0,row.log_loss],[y,y],color=COLORS["E_FOR"] if row.log_loss<0 else "#64748b",lw=2)
            ax.plot(row.log_loss,y,"o",color=COLORS["E_FOR"] if row.log_loss<0 else "#64748b",ms=6)
        ax.axvline(0,color=INK,lw=1);ax.set(yticks=range(len(df)),yticklabels=[league_names[int(v)] for v in df.competition_id],ylim=(len(df)-.4,-.7),xlabel="Outer CE change versus N32 no shots")
        ax.set_title("League variation · 11 of 13 improve",loc="left",fontsize=12,pad=16);styled_axis(ax)
        ax=axes[1]
        seeds=self.paired_seeds[(self.paired_seeds.contrast==key)&(self.paired_seeds.view=="raw")&(self.paired_seeds.aggregation=="micro")]
        markers={"fold_1":"o","fold_2":"^","combined":"s"}
        for fold,offset in [("fold_1",-.16),("fold_2",0),("combined",.16)]:
            values=seeds[seeds.fold==fold].set_index("seed").loc[SEEDS,"log_loss"]
            ax.scatter(values,np.arange(3)+offset,marker=markers[fold],s=55,label=fold.replace("_"," ").title(),color=COLORS["E_FOR"],facecolors="none" if fold!="combined" else COLORS["E_FOR"])
        ax.axvline(0,color=INK,lw=1);ax.set(yticks=range(3),yticklabels=[f"Seed {s}" for s in SEEDS],ylim=(2.65,-.7),xlabel="Outer CE change")
        ax.set_title("All 3 paired seeds improve",loc="left",fontsize=12,pad=16);ax.legend(frameon=False,loc="lower left",fontsize=10);styled_axis(ax)
        fig.tight_layout(w_pad=3)
        self.save(fig,"consistency","Seed and league consistency","Selected N32 edge shots reduce CE in 11 of 13 leagues, all three combined seeds and all six fold-seed pairs. These are point differences, not confidence intervals.",["04_comparisons/paired_league_differences.csv","04_comparisons/paired_seed_differences.csv"])

    def capacity(self):
        fig,axes=plt.subplots(1,3,figsize=(12,3.6),sharex=True)
        for ax,route in zip(axes,COLORS):
            for y,recipe in enumerate(RECIPES):
                key=comparison(f"{recipe}/d16/{route}",f"{recipe}/d32/{route}")
                row=self.contrasts[(self.contrasts.contrast==key)&(self.contrasts.metric=="log_loss")].iloc[0]
                ax.errorbar(row.difference,y,xerr=[[row.difference-row.lower],[row.upper-row.difference]],fmt="o",color=COLORS[route],capsize=4,ms=7)
            ax.axvline(0,color=INK,lw=1);ax.set(yticks=range(3),yticklabels=[RECIPE_NAMES[r] for r in RECIPES],ylim=(2.55,-.6),xlabel="CE: width 16 minus width 32")
            ax.set_title(ROUTES[route],loc="left",fontweight="bold",pad=16);ax.xaxis.set_major_locator(MaxNLocator(3));styled_axis(ax)
        fig.tight_layout(w_pad=2)
        self.save(fig,"capacity","Does width 16 help?","Width 16 minus width 32 outer CE with 95% paired four-week block intervals. Smaller is not consistently better; intervals depend on recipe and shot route.","04_comparisons/contrast_summary.csv")

    def compute(self):
        models=[f"time_B/N/d{w}/{r}" for w in (16,32) for r in COLORS]
        d=self.resource_means.loc[models]
        fig,axes=plt.subplots(1,3,figsize=(12,4.2),sharey=True)
        for ax,col,title,scale in zip(axes,["parameters","completed_updates","fit_seconds"],["Parameters","Completed updates","Training minutes / fit"],[1,1,1/60]):
            for y,model in enumerate(models):
                value=d.loc[model,col]*scale
                ax.barh(y,value,color=COLORS[model.rsplit("/",1)[1]],height=.56)
                ax.text(value,y,f" {value:,.0f}" if col=="parameters" else f" {value:.1f}",va="center",fontsize=10)
            ax.set(yticks=range(6),yticklabels=[label(m).replace("N · ","") for m in models],ylim=(5.6,-.6),xlim=(0,d[col].max()*scale*1.3))
            ax.set_title(title,loc="left",pad=16,fontweight="bold",fontsize=12);styled_axis(ax)
        fig.tight_layout(w_pad=2)
        self.save(fig,"compute","Size and measured training cost","For the N recipe, width 16 uses fewer parameters but more updates. Means across six fits; no-shots width 32 times are historical reused fits, not new cost or a controlled runtime benchmark.","04_comparisons/resources.csv")

    def learning(self):
        for recipe in RECIPES:
            for width in (16,32):
                for fold in ("fold_1","fold_2"):
                    for zoom in (False,True):
                        active=self.curves[(self.curves.configuration.str.startswith(f"{recipe}/d{width}/"))&(self.curves.fold==fold)]
                        columns=["train_loss","all13_inner_raw_hda_ce_micro"]
                        titles=["Training outcome CE","Inner-validation outcome CE"]
                        if recipe=="time_C/E1": columns += ["validation_goal_loss"];titles += ["Inner goal loss · auxiliary only"]
                        fig,axes=plt.subplots(1,len(columns),figsize=(12 if len(columns)==3 else 11,3.7),squeeze=False)
                        for ax,col,title in zip(axes[0],columns,titles):
                            for (cfg,seed),curve in active.groupby(["configuration","seed"]):
                                curve=curve.sort_values("step")
                                if zoom: curve=curve[curve.step>=20]
                                route=cfg.rsplit("/",1)[1]
                                ax.plot(curve.step,curve[col],color=COLORS[route],ls=LINESTYLES[seed],lw=1.3,alpha=.9)
                                best=int(self.resources[(self.resources.configuration==cfg)&(self.resources.fold==fold)&(self.resources.seed==seed)].iloc[0].selected_update)
                                point=curve[curve.step==best]
                                if len(point): ax.scatter([best],[point.iloc[0][col]],marker="o",s=19,facecolors="white",edgecolors=COLORS[route],zorder=5)
                            ax.set_title(title,loc="left",fontsize=11,pad=12);ax.set_xlabel("Full-population optimizer update");styled_axis(ax,False);ax.grid(axis="y",color="#e5e9ef",lw=.7)
                        fig.tight_layout(w_pad=2)
                        name=f"learning_{RECIPE_NAMES[recipe].replace('/','_')}_{width}_{fold}_{'late' if zoom else 'full'}"
                        self.save(fig,name,"Learning curves",f"{RECIPE_NAMES[recipe]}, width {width}, {fold}. Three shot routes and seeds 17, 42, 73; lines end at each actual stopping update. Open circles mark own outcome-selected checkpoints. {'View starts at update 20.' if zoom else 'All observed updates are shown.'}","04_comparisons/learning_curves.csv")
        key=comparison(SELECTED,BASELINE)
        fig,axes=plt.subplots(1,2,figsize=(11,3.8),sharey=True)
        for ax,fold in zip(axes,["fold_1","fold_2"]):
            for seed in SEEDS:
                d=self.paired_curves[(self.paired_curves.contrast==key)&(self.paired_curves.fold==fold)&(self.paired_curves.seed==seed)]
                ax.plot(d.step,d.inner_ce,ls=LINESTYLES[seed],color=COLORS["E_FOR"],label=f"Seed {seed}",lw=1.6)
            ax.axhline(0,color=INK,lw=1);ax.set_title(fold.replace("_"," ").title(),loc="left",pad=14);ax.set_xlabel("Updates observed in both paired runs");ax.legend(frameon=False,fontsize=10);styled_axis(ax,False)
        axes[0].set_ylabel("Inner CE: N32 edge shots minus no shots");fig.tight_layout()
        self.save(fig,"paired_learning","Paired learning curves","N32 edge-shot versus no-shot inner CE at the same observed update for each seed. Each line ends at the smaller observed update count of its paired runs. No extrapolation or chosen comparison epoch.","04_comparisons/paired_learning_curves.csv")

    def goals_plot(self):
        d=self.goals.query("split=='outer' and fold=='combined' and aggregation=='micro'").set_index("model")
        models=["fitting_goal_mean"]+[f"time_C/E1/d{w}/{r}" for w in (16,32) for r in COLORS]
        d=d.loc[models]
        fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
        for ax,side in zip(axes,["home","away"]):
            values=d[f"{side}_rmse"]
            for y,(m,v) in enumerate(values.items()):
                c=INK if m=="fitting_goal_mean" else COLORS[m.rsplit("/",1)[1]]
                ax.scatter(v,y,color=c,s=55,marker="D" if m=="fitting_goal_mean" else "o")
                ax.annotate(f"{v:.4f}",(v,y),xytext=(8,0),textcoords="offset points",va="center",fontsize=10)
            span=values.max()-values.min();ax.set(xlim=(values.min()-span*.2,values.max()+span*.5),yticks=range(7),yticklabels=[label(m) for m in models],ylim=(6.6,-.7),xlabel=f"{side.title()} goal RMSE")
            ax.set_title(side.title(),loc="left",fontweight="bold",pad=14);styled_axis(ax)
        fig.tight_layout(w_pad=3)
        self.save(fig,"goal_rmse","Goal RMSE: curiosity only","Home and away goal RMSE for trained C heads and fitting-only constant rates. RMSE is a descriptive side note and is excluded from evaluation, ranking and selection.","04_comparisons/goal_scores_mean.csv")

    def build_content(self):
        effect=self.facts["selected_vs_control"]; selected=self.outer.loc[SELECTED]
        comparisons=self.contrasts
        uncertainty="Points are paired differences; whiskers are 95% pointwise intervals from 20,000 four-week calendar-block resamples. They are conditional on the three fitted seeds, with no multiple-comparison correction. The 2- and 8-week sensitivity results remain in the detailed data."
        recipes=pd.DataFrame([
            ["N","Explicit time features; no phase or rank inputs","Off"],
            ["C/E1","Explicit time features + historical prematch rank on edges","On · weight 0.1"],
            ["CD_DW","Explicit time features + season countdown + rolling ranks in the fixture inputs","Off"],
        ],columns=["Recipe","What it adds","Auxiliary goal loss"])
        body=self.figure("architecture","Each fit uses S0, E_FOR, or D_FOR10. Both heads share the fixture representation; only C/E1 trains the parallel goal head.")
        body+=self.table(recipes)+ '<p class="note">Widths 16 and 32 are the team-state embedding dimensions. All models use the snapshot graph pass with explicit time features. CD_DW uses the already fixed rank windows: 10 games in fold 1 and 20 in fold 2. Rolling shots always use 10 eligible same-competition games, chosen before checking missing values.</p>'
        self.section("design","01","What was compared?","Three recipes × two embedding widths × three shot routes = <strong>18 configurations</strong>. Each has two chronological folds and three matched seeds: 108 records, including six reused controls.",body,self.mdfig("architecture")+markdown_table(recipes))

        timeline='''<div class="timeline" aria-label="Chronological evaluation design">
          <div class="timeline-row"><strong>Fold 1</strong><div class="period fit">Fit<br><b>2020/21–2021/22</b><small>9,095 fixtures</small></div><span class="arrow">→</span><div class="period inner">Choose<br><b>2022/23</b><small>4,548 fixtures</small></div><span class="arrow">→</span><div class="period outer">Evaluate<br><b>2023/24</b><small>4,288 fixtures</small></div></div>
          <div class="timeline-row"><strong>Fold 2</strong><div class="period fit">Fit<br><b>2020/21–2022/23</b><small>13,837 fixtures</small></div><span class="arrow">→</span><div class="period inner">Choose<br><b>2023/24</b><small>4,288 fixtures</small></div><span class="arrow">→</span><div class="period outer">Evaluate<br><b>2024/25</b><small>4,185 fixtures</small></div></div></div>'''
        body=timeline+self.figure("selection","N32 wins the inner criterion in both folds. C/E1 · 32 later achieves lower outer CE, RPS and draw CE. These are different populations; each panel uses its own labeled scale.")
        body+='<div class="interpretation"><strong>Two different labels:</strong> N32 + edge shots is the <b>protocol-selected model</b>. C/E1 · 32 + edge shots is the <b>observed outer leader</b>. Using outer scores to change the choice would make those periods part of selection.</div><p class="note">Early stopping and model selection used outcome CE only. RPS is a secondary score. Both folds selected N32 + edge shots before any new outer predictions. These development periods have been inspected repeatedly; fold 2 inner data also overlap fold 1 outer data.</p>'
        self.section("selection","02","Why N32 was selected","Selection and evaluation answer different questions. The model was chosen on each fold’s inner-validation CE; the later outer period measured the result of that choice.",body,self.mdfig("selection")+"N32 was selected on both inner folds. C/E1 is the retrospective outer leader. Outer results do not change the sealed choices.")

        metrics=[("log_loss","CE · primary"),("rps","RPS"),("draw_log_loss","Draw CE")]
        body='<div class="legend"><span class="dot grey"></span>No shots <span class="dot blue"></span>Edge shots <span class="dot amber"></span>Rolling shots <span>○ width 16 · □ width 32 · ring = selected</span></div>'
        body+=self.tabs("score",[(m,n,self.figure(f"scoreboard_{m}","All 18 cells are shown in the same CE-sorted order. Values are raw outer micro averages of separately scored seeds. These point scores are descriptive; uncertainty in differences appears next.")) for m,n in metrics])
        scoretable=self.neural.reset_index();scoretable["Configuration"]=scoretable.model.map(label)
        body+='<details><summary>Exact outcome scores for all models, including simple comparators</summary>'+self.table(self.outer.reset_index().assign(Configuration=lambda d:d.model.map(label)),["Configuration","log_loss","rps","draw_log_loss","brier","draw_brier","conditional_winner_log_loss"],{"log_loss":"CE","rps":"RPS","draw_log_loss":"Draw CE","brier":"3-class Brier","draw_brier":"Draw Brier","conditional_winner_log_loss":"Conditional winner CE"})+'</details>'
        self.section("scores","03","Edge shots occupy the top six places","Every edge-shot configuration has lower combined outer CE and RPS than its matched no-shots or rolling-shots version. The strongest observed outer scores belong to C/E1 at width 32; the selected N32 model is close behind.",body,self.mdfig("scoreboard_log_loss")+self.mdfig("scoreboard_rps"))

        body=self.tabs("effect",[(m,n,self.figure(f"effects_{m}",uncertainty)) for m,n in metrics])
        ce=effect["log_loss"];rps=effect["rps"]
        body+=f'<div class="takeaway-grid"><div><span class="mini-label">Selected N32 · CE change</span><strong>{ce["difference"]:+.6f}</strong><p>95% interval [{ce["lower"]:+.6f}, {ce["upper"]:+.6f}]</p></div><div><span class="mini-label">Selected N32 · RPS change</span><strong>{rps["difference"]:+.6f}</strong><p>95% interval [{rps["lower"]:+.6f}, {rps["upper"]:+.6f}]</p></div></div>'
        body+='<p>All six edge-shot CE intervals and all six edge-shot RPS intervals lie below zero. Rolling summaries also improve the point scores, but their intervals are less consistently separated from zero. A zero-crossing interval does not establish equivalence.</p>'
        self.section("effects","04","The shot improvement survives the paired uncertainty check","The comparison is always against the same recipe and width without shots. Negative values mean the added shot inputs reduced loss.",body,self.mdfig("effects_log_loss",uncertainty)+self.mdfig("effects_rps",uncertainty))

        draw=effect["draw_log_loss"]
        body=self.figure("ce_decomposition","Exact decomposition: three-class CE = draw/non-draw CE + non-draw frequency × conditional home/away CE. The chart decomposes the selected model’s reduction relative to its N32 no-shots control.")
        body+=f'<div class="interpretation"><strong>Draws remain uncertain.</strong> The selected model’s draw CE change is {draw["difference"]:+.6f}, with a 95% interval of [{draw["lower"]:+.6f}, {draw["upper"]:+.6f}]. The interval crosses zero. A three-class improvement does not establish a draw-prediction improvement.</div>'
        body+='<details><summary>See all draw-specific intervals</summary>'+self.figure("effects_draw_log_loss",uncertainty)+'</details>'
        self.section("draws","05","Most of the gain comes from picking the winner","About <strong>86% of the selected model’s CE reduction</strong> comes from the weighted conditional-winner component. The draw/non-draw component accounts for about 14% of the observed reduction.",body,self.mdfig("ce_decomposition")+self.mdfig("effects_draw_log_loss",uncertainty))

        body=self.figure("consistency","The selected N32 edge-shot model improves CE in all three combined seeds and all six fold/seed pairs. League-level changes are point estimates, without league-specific uncertainty intervals on this figure.")
        self.section("consistency","06","The selected model’s gain is broadly shared","The CE improvement occurs in <strong>11 of 13 leagues</strong> and all three matched seeds. It is not uniform across leagues, and three seeds do not establish the result for arbitrary future initializations.",body,self.mdfig("consistency"))

        body=self.figure("capacity","Negative values favor width 16; positive values favor width 32. Whiskers use the same paired four-week bootstrap as the shot comparisons.")
        body+=self.figure("compute","N recipe only, means across both folds and all three seeds. Runtime bars describe these runs and their different stopping times. N32 no-shots timing comes from the older reused controls; this is not a controlled hardware speed benchmark.")
        body+=f'<p>Width 16 saves parameters, but it does not consistently improve outer prediction. New fits consumed <b>{self.facts["new_training_hours"]:.1f} measured training hours</b>, averaging <b>{self.facts["new_mean_updates"]:.1f} updates</b>. All fits retained the same maximum of 200 updates, patience 15, and best-checkpoint restoration.</p>'
        body+='<details><summary>Compute and memory for every configuration</summary>'+self.table(self.resource_means.reset_index().assign(Configuration=lambda d:d.configuration.map(label)),["Configuration","parameters","selected_update","completed_updates","warm_update_seconds","fit_seconds","allocated_gib","rss_gib"],{"parameters":"Parameters","selected_update":"Selected update","completed_updates":"Completed updates","warm_update_seconds":"Warm update seconds","fit_seconds":"Fit seconds","allocated_gib":"CUDA allocated GiB","rss_gib":"Host RSS GiB"},3)+'</details>'
        self.section("capacity","07","A smaller embedding is a tradeoff, not a consistent improvement","The width comparisons are mixed. Without shots, every capacity interval crosses zero. With edge shots, C/E1 favors width 32; the N and CD_DW width differences remain small and uncertain.",body,self.mdfig("capacity")+self.mdfig("compute"))

        controls='''<div class="controls"><label>Recipe<select id="curve-recipe"><option value="N">N</option><option value="C_E1">C/E1</option><option value="CD_DW">CD_DW</option></select></label><label>Width<select id="curve-width"><option>32</option><option>16</option></select></label><label>Fold<select id="curve-fold"><option value="fold_1">1</option><option value="fold_2">2</option></select></label><label>View<select id="curve-view"><option value="full">All updates</option><option value="late">Zoom: update 20 onward</option></select></label></div>'''
        body=controls+'<p class="chart-key"><span class="dot grey"></span>No shots <span class="dot blue"></span>Edge shots <span class="dot amber"></span>Rolling shots<br>Seed 17: solid · 42: dashed · 73: dotted. Open circles: own selected checkpoints.</p>'
        for name in self.figures:
            if name.startswith("learning_"):
                hidden="" if name=="learning_N_32_fold_1_full" else " hidden"
                body+=f'<div data-curve="{name}"{hidden}>'+self.figure(name,"Each line ends at its actual stopping update. No stopped run is extrapolated. The zoom changes only the displayed range. C/E1 includes the separate auxiliary goal-loss curve.")+'</div>'
        body+='<h3>Compare the same observed update</h3><p>Below, each line is the paired inner CE difference at updates observed in both N32 runs. This helps distinguish learning speed from the own-checkpoint comparison used in the main results.</p>'+self.figure("paired_learning","Negative differences favor edge shots. The comparison ends separately for each pair when either run stops. No favorable comparison epoch was selected afterward.")
        self.section("learning","08","Look at the full learning trajectories","The curves show outcome training and validation loss separately, with each seed kept visible. Use the controls to inspect every recipe, width and fold.",body,self.mdfig("learning_N_32_fold_1_full")+self.mdfig("learning_N_32_fold_2_full")+self.mdfig("paired_learning"))

        body=self.figure("goal_rmse","Curiosity only. Goal RMSE is excluded from model evaluation, model ranking, checkpoint selection and configuration selection. Squared fixture errors are pooled across folds before the square root, then separately scored seeds are averaged.")
        goalview=self.goals.query("split=='outer' and fold=='combined' and aggregation=='micro'").assign(Configuration=lambda d:d.model.map(label))
        body+='<details><summary>Goal NLL, MAE, predicted means and RMSE</summary>'+self.table(goalview,["Configuration","full_marginal_poisson_nll","home_mae","away_mae","home_rmse","away_rmse","home_predicted_mean","away_predicted_mean","home_observed_mean","away_observed_mean"],precision=4)+'</details>'
        self.section("goals","09","Side note: goal RMSE (curiosity only)","Only C/E1 has a trained goal head. The comparator uses constant home and away rates estimated from fitting targets only. Better goal forecasts alone do not establish better outcome forecasts.",body,self.mdfig("goal_rmse"))

        body='''<div class="reading-notes"><p><b>What the result supports.</b> Shot information improved these outcome forecasts. Edge-shot inputs are the strongest route in this declared matrix. N32 + edge shots remains the reference chosen by the predeclared procedure.</p><p><b>What needs a fresh evaluation.</b> C/E1 + edge shots is the observed outer leader. A new chronological evaluation would be needed for stronger comparative claims. C/E1 differs from N in both auxiliary goal supervision and rank context, so this comparison does not isolate the goal head.</p><p><b>What the experiment does not isolate.</b> Edge versus decoder shots changes aggregation, horizon and competition scope. Useful edge shots alone do not prove the value of opponent-state propagation. A width-16 gain alone does not diagnose overfitting.</p><p><b>Data boundaries.</b> The same target IDs, labels and cutoffs were retained. No playoff appears in targets or history. Rank corrections affected 745 context rows; unsupported Scottish and curtailed rank scopes remain masked. Historical full-match availability uses the accepted retrospective proxy and reviewed result bounds; ingestion times are not release times.</p></div>'''
        body+='<details><summary>All 33 paired comparisons · exact estimates and intervals</summary>'
        for kind,frame in comparisons.groupby("kind",sort=False):
            body+=f'<h3>{html.escape(kind.replace("_"," "))}</h3>'+self.table(frame.drop(columns="kind"))
        body+='</details><details><summary>Metric definitions and aggregation</summary><p><b>CE:</b> negative log probability assigned to the observed home/draw/away class; the primary metric. <b>RPS:</b> normalized ranked probability score in home/draw/away order, one half the sum of squared errors of the first two cumulative probabilities. <b>Draw CE:</b> binary log loss of draw versus non-draw. Lower is better for all three.</p><p>Outer micro scores pool 4,288 and 4,185 fixtures. Each seed is scored separately before averaging; probabilities are never ensembled. Macro results pool folds within each league and then give all 13 leagues equal weight. The main figures show raw probabilities; inner-fitted calibration remains a separately reported diagnostic.</p><p>The marginal Poisson NLL includes both factorial constants and sums the two teams before averaging fixtures. It does not establish a joint goal distribution or independence of home and away goals.</p></details>'
        body+='<div class="source-list"><a href="REPORT.html">Original complete technical report</a><a href="04_comparisons/paired_intervals.csv">All intervals and block sensitivities · CSV</a><a href="04_comparisons/scores_by_seed.csv">Every fold, seed and league score · CSV</a><a href="00_preparation/final_audit.json">Passed experiment audit</a><a href="VISUAL_REPORT.md">Visual report · Markdown</a></div>'
        self.section("details","10","Interpretation and detailed evidence","The experiment is complete and stopped for review. These figures reorganize the saved evidence; all fits, scores, selection decisions and original artifacts are preserved.",body,"[Original technical report](REPORT.html) · [All paired intervals](04_comparisons/paired_intervals.csv) · [Scores by seed](04_comparisons/scores_by_seed.csv)\n\nThese repeatedly inspected development periods remain exploratory. Stronger claims require a separately declared chronological evaluation.")

    def tabs(self, group, items):
        buttons='<div class="tabs" role="tablist" aria-label="Choose metric">'+''.join(f'<button type="button" role="tab" id="tab-{group}-{key}" aria-controls="panel-{group}-{key}" aria-selected="{str(i==0).lower()}" data-group="{group}" data-key="{key}">{name}</button>' for i,(key,name,body) in enumerate(items))+'</div>'
        panels=''.join(f'<div role="tabpanel" id="panel-{group}-{key}" aria-labelledby="tab-{group}-{key}" data-panel-group="{group}" data-panel-key="{key}"'+('' if i==0 else ' hidden')+f'>{body}</div>' for i,(key,name,body) in enumerate(items))
        return buttons+panels

    def render(self):
        self.verify_sources()
        plt.rcParams.update({"font.family":"Arial","font.size":11,"axes.labelcolor":INK,"text.color":INK,"axes.titlecolor":INK,"svg.fonttype":"none","axes.formatter.useoffset":False})
        for method in [self.architecture,self.selection_plot,self.scoreboard,self.effects,self.decomposition,self.consistency,self.capacity,self.compute,self.learning,self.goals_plot]:
            method()
        self.build_content()
        ce=self.facts["selected_vs_control"]["log_loss"]
        rps=self.facts["selected_vs_control"]["rps"]
        head=f'''<header><p class="eyebrow">xDiyo / Research report / Capacity + shots</p><h1>Shot information helps.<br><span>Putting it on the edges works best here.</span></h1><p class="subtitle">A visual reading of the completed 108-record experiment, across 13 leagues and 8,473 outer-evaluation fixtures. Selection, uncertainty and the draw-specific limits are shown separately.</p><div class="hero-stats"><div><small>Selected configuration</small><strong>N32 + edge shots</strong><span>Chosen independently in both inner folds</span></div><div><small>Outer CE change vs matching control</small><strong>{ce["difference"]:+.6f}</strong><span>All 3 matched seeds improve</span></div><div><small>Outer RPS change vs matching control</small><strong>{rps["difference"]:+.6f}</strong><span>Secondary outcome score</span></div></div><div class="opening-findings"><p><b>01 · Shots help.</b> Both shot routes improve their matched control’s outer point scores. Edge inputs show the clearest paired evidence.</p><p><b>02 · Selection is a separate question.</b> N32 won inner validation. C/E1 at width 32 later led the outer scores.</p><p><b>03 · Draws are less certain.</b> Most of the CE reduction comes from the weighted winner component; draw intervals cross zero.</p></div><p class="status-line">Completed 1 November 2026 · 102 new CUDA fits + 6 reused controls · Final audit passed · No playoffs</p></header>'''
        nav='<nav aria-label="Report sections">'+''.join(f'<a href="#{key}">{text}</a>' for key,text in [("design","Design"),("selection","Selection"),("scores","Scores"),("effects","Uncertainty"),("draws","Draws"),("consistency","Consistency"),("capacity","Capacity"),("learning","Learning"),("goals","Goals"),("details","Details")])+'</nav>'
        document='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>xDiyo · Capacity and shots · Visual report</title><style>'+CSS+'</style></head><body><a class="skip" href="#design">Skip to report</a><main>'+head+nav+''.join(self.sections)+'<footer>xDiyo · Capacity and shots-for study · All charts use saved experiment outputs. <a href="visual_report/receipt.json">Figure sources and presentation checks</a></footer></main><script>'+JS+'</script></body></html>'
        (self.run/'VISUAL_REPORT.html').write_text(document,encoding='utf-8')
        (self.run/'VISUAL_REPORT.md').write_text('# Capacity and shots: a visual report\n\nShot information helps outcome forecasting in this experiment. N32 + edge shots is the protocol-selected reference; C/E1 at width 32 is the observed outer leader.\n\n[Interactive HTML reading version](VISUAL_REPORT.html)\n\n'+ '\n'.join(self.markdown),encoding='utf-8')
        # Ensure the presentation build did not mutate any input or sealed original report.
        for name,sha in self.inputs.items(): assert digest(self.run/name)==sha,name
        for name in ['REPORT.html','REPORT.md','summary.html','summary.md','FREEZE.json','REPORTING_FREEZE.json']:
            assert digest(self.run/name)==self.complete['files'][name],name
        receipt=dict(status='built_and_data_checked',source_script_sha256=digest(__file__),base_completion_sha256=self.inputs['COMPLETE.json'],inputs=self.inputs,figure_count=len(self.figures),figures=self.figures,facts=self.facts,checks={'all_18_scores_reconciled_to_separately_scored_seeds':True,'all_99_primary_contrast_points_reconciled':True,'exact_ce_decomposition':True,'input_and_original_report_hashes_unchanged':True},outputs={p.relative_to(self.run).as_posix():digest(p) for p in [self.run/'VISUAL_REPORT.html',self.run/'VISUAL_REPORT.md',*sorted(self.charts.glob('*'))]})
        (self.output/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
        print(json.dumps({'report':str(self.run/'VISUAL_REPORT.html'),'figures':len(self.figures),'checks':receipt['checks']}))


CSS = r'''
:root{--ink:#17263c;--muted:#58677b;--blue:#245ec4;--paper:#fff;--line:#dce3ec;--light:#f3f6fa;--orange:#b76b21}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:80px}body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.65 "Segoe UI",Arial,sans-serif}main{max-width:1192px;padding:0 48px;margin:auto}a{color:var(--blue);text-decoration-thickness:1px;text-underline-offset:3px}a:hover{text-decoration-thickness:2px}.skip{position:absolute;top:-100px}.skip:focus{top:8px;background:white;padding:8px;z-index:5}header{padding:65px 0 28px}.eyebrow,.mini-label,.section-number{font-size:12px;letter-spacing:.14em;text-transform:uppercase;font-weight:700;color:var(--blue)}h1{font-size:clamp(36px,4.3vw,57px);letter-spacing:-.035em;line-height:1.1;max-width:1040px;margin:22px 0}h1 span{color:#55647a}h2{font-size:32px;letter-spacing:-.025em;line-height:1.2;margin:0 0 16px}h3{font-size:22px;line-height:1.35;margin:32px 0 14px}.subtitle{font-size:20px;max-width:870px;color:var(--muted);line-height:1.55}.hero-stats{display:grid;grid-template-columns:1.15fr 1fr 1fr;gap:28px;margin:36px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:24px 0}.hero-stats small,.hero-stats span{display:block;font-size:13px;color:var(--muted)}.hero-stats strong{display:block;font-size:27px;letter-spacing:-.03em;margin:5px 0}.opening-findings{display:grid;grid-template-columns:repeat(3,1fr);gap:30px}.opening-findings p{font-size:15px;margin:0}.opening-findings b{display:block;margin-bottom:5px}.status-line{font-size:12px;color:var(--muted);margin-top:28px}nav{position:sticky;top:0;z-index:5;background:#ffffffed;backdrop-filter:blur(8px);border-block:1px solid var(--line);padding:12px 0;display:flex;gap:19px;overflow-x:auto;white-space:nowrap;font-size:13px}nav a{text-decoration:none;color:var(--ink)}section{padding:52px 0 48px;border-bottom:1px solid var(--line);scroll-margin-top:25px}.section-number{margin:0 0 10px}.lead{max-width:910px;font-size:19px;color:#43536a;margin-bottom:28px}.note,figcaption{font-size:13px;color:var(--muted);line-height:1.6}.evidence{margin:22px 0 28px}.plot-scroll{overflow-x:auto;overflow-y:hidden;max-width:100%;padding:5px 0}.plot-scroll img{display:block;width:100%;height:auto;min-width:720px}.figure-links{display:block;margin-top:8px;font-size:11px}.interpretation{border-left:3px solid var(--blue);padding:14px 22px;background:#f3f7ff;margin:24px 0;line-height:1.65}.table-scroll{overflow:auto;margin:15px 0;max-width:100%}.data-table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.5}.data-table th{text-align:left;font-weight:600;background:var(--light);padding:11px 13px;white-space:normal}.data-table td{padding:10px 13px;border-bottom:1px solid var(--line);vertical-align:top;font-variant-numeric:tabular-nums}.data-table tr:nth-child(even) td{background:#fafbfd}details{margin:20px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:14px 0}summary{font-weight:600;cursor:pointer;color:var(--blue);padding:5px 0}details>p{font-size:15px}details details{border:0}.legend,.chart-key{font-size:13px;color:var(--muted);display:flex;align-items:center;gap:10px;flex-wrap:wrap}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;flex-shrink:0}.blue{background:var(--blue)}.grey{background:#858c98}.amber{background:var(--orange)}.tabs{display:flex;gap:8px;margin:18px 0 4px}.tabs button{font:600 14px "Segoe UI",Arial,sans-serif;border:1px solid var(--line);padding:9px 17px;background:white;border-radius:5px;cursor:pointer;color:var(--ink)}.tabs button[aria-selected=true]{background:var(--ink);color:white;border-color:var(--ink)}[hidden]{display:none!important}.takeaway-grid{display:grid;grid-template-columns:1fr 1fr;gap:30px;margin:22px 0}.takeaway-grid>div{border-top:2px solid var(--blue);padding-top:16px}.takeaway-grid strong{display:block;font-size:33px;font-variant-numeric:tabular-nums}.takeaway-grid p{font-size:13px;color:var(--muted);margin:0}.timeline{margin:24px 0}.timeline-row{display:grid;grid-template-columns:60px 1.5fr 25px 1fr 25px 1fr;gap:10px;align-items:center;margin:10px 0;font-size:13px}.timeline-row>strong{font-size:12px}.period{padding:14px 18px;border-radius:5px}.period b,.period small{display:block}.period small{color:var(--muted);font-size:11px}.fit{background:#eef1f5}.inner{background:#eaf1ff;border-bottom:3px solid var(--blue)}.outer{background:#fff3e2;border-bottom:3px solid var(--orange)}.arrow{font-size:24px;text-align:center;color:#7b8797}.controls{display:flex;flex-wrap:wrap;gap:20px;margin-bottom:20px}.controls label{font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:6px}.controls select{font:15px "Segoe UI",Arial,sans-serif;color:var(--ink);border:1px solid #b8c3d2;background:white;border-radius:5px;padding:9px 30px 9px 12px}.chart-key{display:block;line-height:2}.chart-key .dot{margin-inline:10px 3px}.reading-notes{display:grid;grid-template-columns:1fr 1fr;column-gap:36px;font-size:15px}.source-list{display:flex;flex-wrap:wrap;gap:12px 28px;font-size:13px;margin-top:26px}footer{padding:34px 0 50px;font-size:12px;color:var(--muted)}button:focus-visible,select:focus-visible,summary:focus-visible,a:focus-visible,.plot-scroll:focus-visible{outline:3px solid #b76b21;outline-offset:4px}
@media(max-width:760px){main{padding:0 20px}header{padding-top:35px}.subtitle{font-size:17px}.hero-stats{grid-template-columns:1fr;gap:20px}.hero-stats strong{font-size:26px}.opening-findings,.reading-notes{grid-template-columns:1fr;gap:15px}.hero-stats{margin:25px 0;padding:20px 0}.status-line{font-size:11px}h2{font-size:27px}.lead{font-size:17px}section{padding:36px 0}.timeline{overflow-x:auto}.timeline-row{min-width:670px}.takeaway-grid{grid-template-columns:1fr;gap:18px}nav{gap:18px}.plot-scroll:after{content:"Swipe horizontally to read the full figure →";display:block;font-size:11px;color:var(--muted);position:sticky;left:0;padding:8px 0}.controls{gap:13px}.controls select{font-size:14px}.interpretation{padding:12px 16px;font-size:15px}}
@media print{nav,.controls,.tabs,.figure-links,.source-list{display:none}main{padding:0;max-width:100%}header{padding-top:0}section{break-before:auto;padding:24px 0}h2,h3{break-after:avoid}.evidence{break-inside:avoid}.plot-scroll{overflow:visible}.plot-scroll img{min-width:0}details>summary{color:black}.plot-scroll:after{display:none}}
'''

JS = r'''
document.querySelectorAll('[role="tab"]').forEach(button=>{
  button.addEventListener('click',()=>{
    const {group,key}=button.dataset;
    document.querySelectorAll(`[role="tab"][data-group="${group}"]`).forEach(b=>b.setAttribute('aria-selected',String(b===button)));
    document.querySelectorAll(`[data-panel-group="${group}"]`).forEach(p=>p.hidden=p.dataset.panelKey!==key);
  });
  button.addEventListener('keydown',event=>{
    if(!['ArrowLeft','ArrowRight'].includes(event.key))return;
    event.preventDefault();const peers=[...document.querySelectorAll(`[role="tab"][data-group="${button.dataset.group}"]`)];
    const next=peers[(peers.indexOf(button)+(event.key==='ArrowRight'?1:-1)+peers.length)%peers.length];next.focus();next.click();
  });
});
function setCurve(){
  const key='learning_'+document.getElementById('curve-recipe').value+'_'+document.getElementById('curve-width').value+'_'+document.getElementById('curve-fold').value+'_'+document.getElementById('curve-view').value;
  document.querySelectorAll('[data-curve]').forEach(el=>el.hidden=el.dataset.curve!==key);
}
document.querySelectorAll('.controls select').forEach(el=>el.addEventListener('change',setCurve));
function saveFigure(blob,name){
  const url=URL.createObjectURL(blob), link=document.createElement('a');
  link.href=url;link.download=name;document.body.appendChild(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),10000);
}
document.querySelectorAll('figure a[download]').forEach(link=>link.addEventListener('click',event=>{
  event.preventDefault();
  const name=link.getAttribute('href').split('/').pop(), image=link.closest('figure').querySelector('img');
  if(name.endsWith('.svg')){
    const binary=atob(image.src.split(',')[1]);
    saveFigure(new Blob([Uint8Array.from(binary,c=>c.charCodeAt(0))],{type:'image/svg+xml'}),name);
  }else{
    const canvas=document.createElement('canvas');canvas.width=1800;canvas.height=Math.round(1800*image.naturalHeight/image.naturalWidth);
    const ctx=canvas.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0,canvas.width,canvas.height);
    canvas.toBlob(blob=>saveFigure(blob,name),'image/png');
  }
}));
'''


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    Report(args.run).render()
