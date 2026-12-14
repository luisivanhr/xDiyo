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

COLORS={'R_NONE':'#64748b','R_EDGE':'#007f76','R_LAST':'#b55d21','R_EWMA5':'#7351a0'}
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
<title>'''+html.escape(title)+'</title></head><body><main>'+content+'<footer>xDiyo · speed and own-residual feedback study · validation-selected checkpoints · exploratory chronological evidence</footer></main></body></html>'
    (folder/f'{name}.html').write_text(page,encoding='utf-8')


def diagram(root):
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(12,5.8));ax.axis('off')
    boxes=[(.02,.68,.25,.25,'Original round issuance\nEligible historical graph\nNo target result','#edf4f6'),
        (.37,.68,.26,.25,'Two-layer corners GAT\nRaw H / D / A forecast\nStore once, then detach','#e2f3ee'),
        (.73,.68,.25,.25,'Later eligible result\nWin / draw residuals\nSeparate team perspectives','#fff0e4'),
        (.02,.12,.28,.31,'R_EDGE · +768 weights\nHistorical match residuals\nAttention + message values\nBoth graph layers','#e2f3ee'),
        (.36,.12,.28,.31,'R_LAST · +384 weights\nLatest eligible residual\nOrdered by match kickoff\nOutcome decoder only','#fff0e4'),
        (.70,.12,.28,.31,'R_EWMA5 · +384 weights\nZero-initialized EWMA\nFive-match half-life\nOutcome decoder only','#f0eafa')]
    for x,y,w,h,label,color in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.009',fc=color,ec='#b8c7d4',transform=ax.transAxes))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',transform=ax.transAxes,fontsize=11)
    for left,right in [((.28,.8),(.36,.8)),((.64,.8),(.72,.8))]:
        ax.annotate('',xy=right,xytext=left,xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=2,color='#596b80'))
    ax.plot([.85,.85,.16],[.66,.54,.54],color='#596b80',lw=1.5,transform=ax.transAxes)
    for x in (.16,.50,.84):ax.annotate('',xy=(x,.44),xytext=(x,.54),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=1.5,color='#596b80'))
    ax.text(.44,.57,'Eligible feedback for a later forecast',ha='center',transform=ax.transAxes,fontsize=11)
    ax.text(.5,.02,'R_NONE reuses the exact corners controls. Every parameter update requires a fresh chronological filtering pass.',ha='center',transform=ax.transAxes,fontsize=10)
    save(root,'design',fig)


def speed(root,samples):
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5))
    for ax,task in zip(axes,('complete_update','inference')):
        data=samples.loc[samples.task.eq(task)&~samples.cold]
        for x,arm in enumerate(('reference','candidate')):
            values=data.loc[data.arm.eq(arm),'seconds'];ax.scatter(np.full(len(values),x)+np.linspace(-.08,.08,len(values)),values,s=30,alpha=.65)
            ax.plot([x-.18,x+.18],[values.median()]*2,color='#233448',lw=3);ax.text(x,values.max(),f'  median {values.median():.3f}s',ha='center',va='bottom',fontsize=10)
        ax.set_xticks([0,1],['Original corners','Verified candidate']);ax.set_ylabel('Wall-clock seconds');ax.set_ylim(bottom=0)
        ax.set_title('Warm full-population update' if task=='complete_update' else 'Warm inner inference pass')
    fig.suptitle('Same C/E1 model and data · interleaved trials · synchronized timing',fontsize=13)
    save(root,'engineering_speed',fig)


def inner(root,resources):
    means=resources.groupby(['configuration','fold']).raw_inner_ce.mean().unstack().reindex(core.CELL_TIES)
    fig,ax=plt.subplots(figsize=(8,7));data=means.to_numpy();im=ax.imshow(data,aspect='auto',cmap='viridis_r')
    ax.set_yticks(range(len(means)),[short(x) for x in means.index]);ax.set_xticks(range(len(means.columns)),means.columns)
    for row in range(data.shape[0]):
        for col in range(data.shape[1]):
            if np.isfinite(data[row,col]):ax.text(col,row,f'{data[row,col]:.6f}',ha='center',va='center',color='white' if data[row,col]>np.nanmedian(data) else '#162c40',fontsize=10)
    ax.set_title('Inner CE at each selected checkpoint\nMean of separately scored seeds; missing cells remain blank');fig.colorbar(im,ax=ax,label='H/D/A CE; lower is better')
    save(root,'inner_selection',fig)


def outcomes(root,means,intervals,league_pairs,seed_pairs):
    data=means.query("split=='outer' and fold=='combined' and aggregation=='micro'").set_index('model')
    names=[*core.CELL_TIES,'selected']
    fig,axes=plt.subplots(1,2,figsize=(12,7),sharey=True)
    for ax,metric in zip(axes,('log_loss','rps')):
        for i,name in enumerate(names):
            color=COLORS[name.rsplit('/',1)[-1]] if name!='selected' else '#1b1c22';ax.scatter(data.loc[name,metric],i,color=color,s=55,marker='D' if name=='selected' else 'o')
            ax.annotate(f'{data.loc[name,metric]:.6f}',(data.loc[name,metric],i),xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
        ax.set_yticks(range(len(names)),[short(x) for x in names]);ax.set_title(LABELS[metric]);ax.set_xlabel('Pooled outer score; lower is better');ax.margins(x=.3)
    axes[0].invert_yaxis();fig.suptitle('Fixed models and the fold-dependent selected procedure',fontsize=14);save(root,'pooled_outcomes',fig)
    for kind,filename in [('primary','primary_contrasts'),('summary','ewma_vs_last'),('placement','edge_vs_decoder')]:
        pairs=[p for p in declared() if p['kind']==kind];fig,axes=plt.subplots(1,3,figsize=(14,max(4,1+len(pairs)*.48)),sharey=True)
        for ax,metric in zip(axes,('log_loss','rps','draw_log_loss')):
            subset=intervals.query("fold=='combined' and block_weeks==4 and aggregation=='micro'");subset=subset[subset.metric.eq(metric)].set_index('contrast')
            for i,pair in enumerate(pairs):
                row=subset.loc[pair['label']];ax.plot([row.lower,row.upper],[i,i],color='#597082',lw=2);ax.scatter(row.difference,i,color='#007f76',s=36,zorder=3)
            ax.axvline(0,color='#293c51',ls='--',lw=1);ax.set_yticks(range(len(pairs)),[p['label'].replace('time_','') for p in pairs]);ax.set_title(LABELS[metric]);ax.set_xlabel('Difference; negative favors first arm')
        axes[0].invert_yaxis();fig.suptitle('Paired four-week calendar blocks · pointwise 95% intervals',fontsize=13);save(root,filename,fig)
    labels=[p['label'] for p in declared() if p['kind']=='primary'];heat=league_pairs[league_pairs.fold.eq('combined')].pivot(index='contrast',columns='competition_id',values='log_loss').reindex(labels)
    fig,ax=plt.subplots(figsize=(12,6));limit=np.max(np.abs(heat.to_numpy()));im=ax.imshow(heat,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
    ax.set_xticks(range(len(heat.columns)),heat.columns);ax.set_yticks(range(len(heat)),[x.replace('time_','') for x in heat.index]);ax.set_xlabel('Competition ID');ax.set_title('Outcome CE differences by league · negative favors residual arm');fig.colorbar(im,ax=ax,label='CE difference');save(root,'league_differences',fig)
    values=seed_pairs.query("fold=='combined' and aggregation=='micro'").groupby('contrast')[['draw_log_loss','winner_contribution']].mean().reindex(labels)
    fig,ax=plt.subplots(figsize=(11,6));y=np.arange(len(values));ax.barh(y-.16,values.draw_log_loss,height=.3,label='Draw / not-draw component',color='#007f76');ax.barh(y+.16,values.winner_contribution,height=.3,label='Weighted winner component',color='#a45c2c')
    ax.axvline(0,color='#64748b',lw=1);ax.set_yticks(y,[x.replace('time_','') for x in labels]);ax.invert_yaxis();ax.set_xlabel('Contribution to the H/D/A CE difference');ax.set_title('A three-way improvement need not improve draw prediction');ax.legend();save(root,'ce_decomposition',fig)


def learning(root,curves,paired):
    for metric,column,label in [('inner',core.MONITOR,'Inner H/D/A CE'),('fit','post_update_train_ce','Post-update fitting CE')]:
        fig,axes=plt.subplots(3,2,figsize=(12,10))
        for row,recipe in enumerate(core.RECIPES):
            for col,fold in enumerate(core.FOLDS):
                ax=axes[row,col]
                for condition in core.CONDITIONS:
                    chosen=[(j,c) for j,c in curves if j['recipe']==recipe and j['fold']==fold and j['residual_condition']==condition]
                    if len(chosen)!=3:continue
                    values=[c.set_index('step')[('train_loss' if j['reused'] else column) if metric=='fit' else column] for j,c in chosen]
                    common=values[0].index
                    for v in values[1:]:common=common.intersection(v.index)
                    matrix=np.array([v.loc[common] for v in values]);mean=matrix.mean(0)
                    ax.plot(common,mean,label=condition,color=COLORS[condition]);ax.fill_between(common,matrix.min(0),matrix.max(0),color=COLORS[condition],alpha=.10)
                ax.set_title(f'{recipe.replace("time_","")} · {fold}');ax.set_xlabel('Complete training-population updates');ax.set_ylabel(label)
        axes[0,0].legend(fontsize=9);fig.suptitle('Curves stop where any matched seed stops; shading shows seed range',fontsize=13);save(root,f'{metric}_learning_curves',fig)
    fig,axes=plt.subplots(3,3,figsize=(14,10))
    for ax,pair in zip(axes.flat,[p for p in declared() if p['kind']=='primary']):
        for fold,style in zip(core.FOLDS,('-','--')):
            part=paired[paired.contrast.eq(pair['label'])&paired.fold.eq(fold)];counts=part.groupby('step').seed.nunique();steps=counts.index[counts.eq(3)]
            values=part[part.step.isin(steps)].groupby('step').inner_ce.mean();ax.plot(values.index,values,label=fold,ls=style)
        ax.axhline(0,color='#64748b',lw=1);ax.set_title(pair['label'].replace('time_',''),fontsize=10);ax.set_xlabel('Common observed updates');ax.set_ylabel('Inner CE difference')
    axes[0,0].legend(fontsize=9);save(root,'paired_learning_curves',fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,fold in zip(axes,core.FOLDS):
        for condition in core.CONDITIONS:
            chosen=[(j,c) for j,c in curves if j['recipe']=='time_C/E1' and j['fold']==fold and j['residual_condition']==condition]
            if len(chosen)!=3:continue
            series=[c.set_index('step')['train_goal_loss' if j['reused'] else 'post_update_train_goal_loss'] for j,c in chosen];common=series[0].index
            for v in series[1:]:common=common.intersection(v.index)
            ax.plot(common,np.mean([v.loc[common] for v in series],axis=0),color=COLORS[condition],label=condition)
        ax.set_title(f'C/E1 · {fold}');ax.set_xlabel('Observed updates');ax.set_ylabel('Post-update marginal goal loss, without constants')
    axes[0].legend(fontsize=9);save(root,'goal_learning_curves',fig)


def costs(root,resources,coverage,distributions,latencies,projections):
    new=resources[~resources.reused];fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for ax,recipe in zip(axes,core.RECIPES):
        part=new[new.recipe.eq(recipe)];mean=part.groupby('residual_condition')[['gradient_pass_seconds','required_post_update_filter_seconds','inner_scoring_seconds','warm_update_seconds']].mean().reindex(core.CONDITIONS[1:])
        total=mean.pop('warm_update_seconds');mean['other_update_work']=total-mean.sum(1)
        if (mean.other_update_work<-.01).any():raise ValueError('Runtime components exceed the complete update')
        mean.plot.bar(stacked=True,ax=ax,color=['#007f76','#a59ab7','#d9a16f','#c7d0d9'],rot=0,legend=False);ax.set_title(recipe.replace('time_',''));ax.set_ylabel('Seconds per warm complete update')
    axes[0].legend(['Gradient pass + warmup','Required post-update prefix','Inner scoring','Other update work'],fontsize=8);save(root,'recurrent_cost',fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    cold=new.groupby('configuration').reload_and_cold_prefix_seconds.mean();cold.index=[short(x) for x in cold.index];cold.plot.barh(ax=axes[0],color='#007f76');axes[0].set_xlabel('Seconds');axes[0].set_title('Cold load plus historical filtering')
    lat=latencies[latencies.phase.eq('outer')&latencies.component.eq('initialized_state_forecast_seconds')].groupby('configuration')['median'].mean()*1000
    lat.index=[short(x) for x in lat.index];lat.plot.barh(ax=axes[1],color='#a45c2c');axes[1].set_xlabel('Milliseconds per original issuance group');axes[1].set_title('Forecast latency with prefix state initialized');save(root,'inference_cost',fig)
    columns=['home_win_residual','home_draw_residual','away_win_residual','away_draw_residual'];fig,axes=plt.subplots(1,3,figsize=(13,5),sharey=True)
    for ax,condition in zip(axes,core.CONDITIONS[1:]):
        part=distributions[distributions.residual_condition.eq(condition)&distributions.coordinate.isin(columns)].groupby('coordinate')[['q01','q25','q50','q75','q99']].mean().reindex(columns)
        for i,(_,r) in enumerate(part.iterrows()):ax.plot([r.q01,r.q99],[i,i],color=COLORS[condition]);ax.plot([r.q25,r.q75],[i,i],lw=7,color=COLORS[condition]);ax.scatter(r.q50,i,color='#202a3b',s=20,zorder=4)
        ax.set_yticks(range(4),['Home win','Home draw','Away win','Away draw']);ax.axvline(0,color='#aaa',ls='--');ax.set_xlim(-1,1);ax.set_title(condition);ax.set_xlabel('Residual; mean run-level quantiles')
    fig.suptitle('Issued forecast errors · 1–99% range, interquartile range and median');save(root,'residual_distributions',fig)
