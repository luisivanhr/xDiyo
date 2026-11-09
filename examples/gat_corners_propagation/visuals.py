"""Portable SVG/PNG research figures and readable offline HTML companions."""
from pathlib import Path
import base64,html,re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import core
from .contrasts import declared

COLORS={'REF':'#64748b','COR_FA':'#007f76','PRIOR':'#c36029'}
LABELS={'log_loss':'H/D/A cross-entropy','rps':'Normalized RPS','draw_log_loss':'Draw / not-draw CE'}
plt.rcParams.update({'font.family':'Arial','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.titleweight':'bold','figure.facecolor':'#ffffff','axes.facecolor':'#ffffff','svg.fonttype':'none'})

def short(name):
    return name.replace('time_','').replace('/d32/E_FOR/',' · ')

def save(root,name,fig):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);fig.tight_layout()
    for suffix in ('svg','png'):fig.savefig(root/f'{name}.{suffix}',dpi=160,bbox_inches='tight')
    plt.close(fig)

def publish(folder,name,text):
    from markdown_it import MarkdownIt
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    (folder/f'{name}.md').write_text(text,encoding='utf-8')
    content=MarkdownIt('commonmark',{'html':True}).enable('table').render(text)
    def embed(match):
        path=(folder/match[1]).resolve()
        if not path.is_file():raise ValueError(f'Missing report figure: {path}')
        mime='image/svg+xml' if path.suffix=='.svg' else 'image/png'
        return 'src="data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode()+'"'
    content=re.sub(r'src="([^":]+\.(?:svg|png))"',embed,content)
    content=re.sub(r'<table>(.*?)</table>',r'<div class="table-scroll"><table>\1</table></div>',content,flags=re.S)
    title=next((line[2:] for line in text.splitlines() if line.startswith('# ')),name)
    page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{font:17px/1.6 Arial,sans-serif;color:#203248;background:#f5f7fa;margin:0}main{max-width:1160px;margin:auto;padding:40px 32px;background:white}h1{font-size:38px;line-height:1.15;max-width:900px}h2{font-size:26px;margin-top:48px;border-top:1px solid #dbe3ea;padding-top:26px}h3{font-size:20px}p,li{max-width:950px}a{color:#006d77}img{display:block;width:100%;height:auto;margin:24px 0}table{border-collapse:collapse;font-size:14px;white-space:nowrap;width:100%}th,td{text-align:right;padding:9px 12px;border-bottom:1px solid #dbe3ea}th:first-child,td:first-child{text-align:left}th{background:#edf4f6}.table-scroll{overflow:auto;margin:20px 0}details{border:1px solid #dbe3ea;border-radius:6px;margin:18px 0;padding:14px}summary{font-weight:bold;cursor:pointer}blockquote{border-left:4px solid #007f76;margin:24px 0;padding:8px 22px;background:#eff8f6}code{font-size:.87em;overflow-wrap:anywhere}footer{border-top:1px solid #ddd;margin-top:48px;padding:16px;color:#536477;font-size:13px}@media(max-width:650px){main{padding:22px 16px}h1{font-size:29px}h2{font-size:23px}body{font-size:16px}}@media print{body{background:white}main{padding:0}details{break-inside:avoid}img{break-inside:avoid}}</style>
<title>'''+html.escape(title)+'</title></head><body><main>'+content+'<footer>xDiyo · final corners and sender-propagation study · validation-selected checkpoints · exploratory chronological evidence</footer></main></body></html>'
    (folder/f'{name}.html').write_text(page,encoding='utf-8')

def diagram(root):
    fig,ax=plt.subplots(figsize=(11.5,5.5));ax.set_axis_off()
    boxes=[(.01,.68,.25,.24,'Same historical fixtures\nGoals + own shots\nTime + recipe context','#edf4f6'),
        (.36,.68,.25,.24,'Two graph layers\nWidth 32 · two heads\nUpdated receivers','#edf4f6'),
        (.73,.68,.25,.24,'Fixture representation\nH/D/A head\nC/E1: parallel goal head','#edf4f6'),
        (.01,.14,.29,.32,'REF\nParent E_FOR inputs\nUpdated K and V sender\n18 archived references','#e9eef4'),
        (.355,.14,.29,.32,'COR_FA\n+ corners for / against\n+ separate missing masks\n18 new fits','#e3f4ef'),
        (.70,.14,.29,.32,'PRIOR\nREF inputs retained\nK and V read trainable h0\n18 new fits','#fff0e4')]
    from matplotlib.patches import FancyBboxPatch
    for x,y,w,h,text,color in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008',fc=color,ec='#bacbd5',transform=ax.transAxes))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',transform=ax.transAxes,fontsize=11)
    for a,b in [((.275,.80),(.35,.80)),((.62,.80),(.72,.80))]:ax.annotate('',xy=b,xytext=a,xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=2,color='#62748b'))
    ax.text(.5,.04,'PRIOR retains direct history and opponent context. No corners × PRIOR arm is included.',ha='center',transform=ax.transAxes,fontsize=10)
    save(root,'design',fig)

def coverage(root,frame):
    selected=frame[(frame.fold=='all')&(frame.split=='allowed_history')]
    aggregate=selected.groupby(['league','field'])[['observed','rows']].sum();leagues=sorted(selected.league.unique())
    fig,ax=plt.subplots(figsize=(10,6));y=np.arange(len(leagues))
    for offset,field,color,label in [(-.18,'corners_for','#007f76','Corners for'),(.18,'corners_against','#79b7ad','Corners against')]:
        values=[100*aggregate.loc[(league,field),'observed']/aggregate.loc[(league,field),'rows'] for league in leagues]
        ax.barh(y+offset,values,height=.32,color=color,label=label)
    ax.set_yticks(y,leagues);ax.set_xlim(0,103);ax.set_xlabel('Observed in allowed regular-season history (%)');ax.legend(loc='lower right');ax.invert_yaxis()
    ax.set_title('Corner coverage: missing values retain their fixtures and edges')
    save(root,'corner_coverage',fig)

def outcome_figures(root,means,intervals,leagues,resources):
    raw=means.query("split=='outer' and fold=='combined' and view=='raw' and aggregation=='micro'").set_index('model')
    cells=[f'{r}/d32/E_FOR/{c}' for r in core.RECIPES for c in core.CONDITIONS]
    fig,axes=plt.subplots(1,3,figsize=(13,5.5))
    for ax,metric in zip(axes,LABELS):
        for i,name in enumerate(cells):
            value=raw.loc[name,metric];ax.scatter(value,i,color=COLORS[name.split('/')[-1]],s=55)
            ax.annotate(f'{value:.6f}',(value,i),xytext=(6,0),textcoords='offset points',va='center',fontsize=9)
        ax.set_yticks(range(9),[short(c) for c in cells] if ax is axes[0] else []);ax.invert_yaxis()
        lo,hi=raw.loc[cells,metric].min(),raw.loc[cells,metric].max();span=max(hi-lo,1e-5);ax.set_xlim(lo-span*.3,hi+span*.9)
        ax.set_title(LABELS[metric]);ax.grid(axis='x',alpha=.2);ax.tick_params(axis='x',labelrotation=25)
        ax.ticklabel_format(axis='x',style='plain',useOffset=False)
    fig.suptitle('Outer scores · average of three separately scored seeds · lower is better',fontsize=13)
    save(root,'outer_scores',fig)
    primary=intervals.query("fold=='combined' and view=='raw' and block_weeks==4 and aggregation=='micro'")
    for kind in ('corners_added','updated_sender_added'):
        pairs=[c for c in declared() if c['kind']==kind];fig,axes=plt.subplots(1,3,figsize=(12,3.3))
        for ax,metric in zip(axes,LABELS):
            for i,pair in enumerate(pairs):
                row=primary[(primary.contrast==pair['label'])&(primary.metric==metric)].iloc[0]
                ax.plot([row.lower,row.upper],[i,i],color='#7794a4',lw=3);ax.scatter(row.difference,i,color='#007f76',s=55,zorder=3)
                ax.annotate(f'{row.difference:+.6f}',(row.difference,i),xytext=(0,12),textcoords='offset points',ha='center',fontsize=9)
            ax.axvline(0,color='#9e4c3a',lw=1,ls='--');ax.set_yticks(range(3),[short(p['recipe']) for p in pairs] if ax is axes[0] else [])
            ax.set_ylim(2.6,-.6);ax.set_title(LABELS[metric]);ax.grid(axis='x',alpha=.2);ax.tick_params(axis='x',labelrotation=25)
            ax.ticklabel_format(axis='x',style='plain',useOffset=False)
        fig.suptitle(('COR_FA − REF: negative favors adding corners' if kind=='corners_added' else 'REF − PRIOR: negative favors updated sender propagation')+'\nPointwise 95% paired four-week block intervals',fontsize=12)
        save(root,kind,fig)
    pairs=declared();league_ids=sorted(leagues.competition_id.unique())
    grid=np.array([[leagues[(leagues.contrast==p['label'])&(leagues.fold=='combined')&(leagues.view=='raw')&(leagues.competition_id==k)].log_loss.iloc[0] for k in league_ids] for p in pairs])
    fig,ax=plt.subplots(figsize=(12,4.2));bound=max(float(np.abs(grid).max()),1e-8)
    im=ax.imshow(grid,cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto')
    ax.set_xticks(range(13),league_ids);ax.set_xlabel('Competition ID (all 13 leagues)')
    ax.set_yticks(range(6),[short(p['recipe'])+' · '+('corners' if p['kind']=='corners_added' else 'updated sender') for p in pairs])
    for (i,j),value in np.ndenumerate(grid):ax.text(j,i,f'{value:+.3f}',ha='center',va='center',fontsize=8,color='white' if abs(value)>bound*.6 else '#203248')
    ax.set_title('League consistency · paired raw H/D/A CE · blue favors the addition');fig.colorbar(im,ax=ax,shrink=.7)
    save(root,'league_consistency',fig)
    fig,ax=plt.subplots(figsize=(11,4))
    for i,pair in enumerate(pairs):
        diff={metric:sum(sign*raw.loc[name,metric] for name,sign in pair['terms'].items()) for metric in ('draw_log_loss','winner_contribution','log_loss')}
        ax.bar(i-.18,diff['draw_log_loss'],width=.32,color='#007f76',label='Draw CE' if i==0 else None)
        ax.bar(i+.18,diff['winner_contribution'],width=.32,color='#c36029',label='Winner contribution' if i==0 else None)
        ax.scatter(i,diff['log_loss'],marker='D',color='#203248',label='Total H/D/A CE' if i==0 else None,zorder=3)
    ax.axhline(0,color='#888',lw=.8);ax.set_xticks(range(6),[short(p['recipe'])+'\n'+p['kind'].replace('_added','').replace('_',' ') for p in pairs],fontsize=9)
    ax.set_title('Where the CE change comes from');ax.set_ylabel('Paired loss difference');ax.legend(ncol=3,fontsize=9)
    save(root,'ce_decomposition',fig)
    grouped=resources.groupby('configuration')[['parameters','warm_update_seconds','allocated_gib','completed_updates']].mean()
    fig,axes=plt.subplots(1,3,figsize=(13,5))
    for ax,field,label in zip(axes,['warm_update_seconds','allocated_gib','completed_updates'],['Seconds / warm update','Peak CUDA allocated (GiB)','Completed updates']):
        ax.barh(range(9),grouped.loc[cells,field],color=[COLORS[c.split('/')[-1]] for c in cells])
        ax.set_yticks(range(9),[short(c) for c in cells] if ax is axes[0] else []);ax.invert_yaxis();ax.set_title(label);ax.grid(axis='x',alpha=.2)
    fig.suptitle('Computational cost · means across two folds and three seeds; REF uses archived timing',fontsize=12)
    save(root,'resources',fig)

def learning(root,curves,paired):
    styles={17:'-',42:'--',73:':'}
    for recipe in core.RECIPES:
        for fold in core.FOLDS:
            fig,axes=plt.subplots(2,2,figsize=(11,7.5))
            columns=['train_loss',core.MONITOR,'train_goal_loss' if recipe.startswith('time_C') else 'train_regularization','validation_goal_loss' if recipe.startswith('time_C') else 'validation_regularization']
            titles=['Fitting outcome CE','Inner outcome CE','Fitting goal loss' if recipe.startswith('time_C') else 'Fitting prior penalty','Inner goal loss' if recipe.startswith('time_C') else 'Inner prior penalty']
            for job,curve in curves:
                if (job['recipe'],job['fold'])!=(recipe,fold):continue
                for ax,column,title in zip(axes.flat,columns,titles):
                    ax.plot(curve.step,curve[column],color=COLORS[job['condition']],linestyle=styles[job['seed']],label=f'{job["condition"]} · seed {job["seed"]}',lw=1.3)
                    ax.set_title(title);ax.set_xlabel('Full-population optimizer update');ax.grid(alpha=.15)
            axes[0,0].legend(fontsize=8,ncol=3);fig.suptitle(f'{short(recipe)} · {fold} · each observed seed trajectory',fontsize=14)
            save(root,f'learning_{recipe.replace("/","_")}_{fold}',fig)
    for i,pair in enumerate(declared()):
        fig,axes=plt.subplots(1,2,figsize=(11,3.7))
        for fold,ax in zip(core.FOLDS,axes):
            for seed in core.SEEDS:
                frame=paired[(paired.contrast==pair['label'])&(paired.fold==fold)&(paired.seed==seed)]
                ax.plot(frame.step,frame.inner_ce,label=f'Seed {seed}',ls=styles[seed])
            ax.axhline(0,color='#888',lw=.8);ax.set_title(fold);ax.set_xlabel('Common observed update');ax.set_ylabel('Paired inner CE difference');ax.legend(fontsize=8)
        fig.suptitle(pair['label']+' · stopped runs are not extrapolated',fontsize=12)
        save(root,f'paired_learning_{i+1}',fig)

def inner_chart(folder,means):
    fig,axes=plt.subplots(1,2,figsize=(11,3.7))
    for fold,ax in zip(core.FOLDS,axes):
        values=means[means.fold==fold].sort_values('configuration')
        ax.barh(range(len(values)),values.inner_ce,color='#007f76');ax.set_yticks(range(len(values)),[short(s) for s in values.configuration],fontsize=9)
        ax.set_title(fold+' · own selected inner CE');ax.set_xlabel('Cross-entropy');ax.invert_yaxis()
    save(folder,'inner_scores',fig)
