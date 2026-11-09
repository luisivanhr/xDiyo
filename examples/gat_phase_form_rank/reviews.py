"""Targeted, reviewed feature-source corrections; never publish to graph data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from compare_gat_temporal import digest, write_json
from .population import regular_mask, assert_regular

# New IDs are local research supplement IDs, not invented provider/vendor IDs.
# Existing reviewed Footiqo supplements use 10**12; this review reserves 2*10**12.
SUPPLEMENT_BASE = 2_000_000_000_000


def declared_reviews():
    def record(stem, event, home, away, round_, kickoff, score, day, sources, *,
               played=None, note='', new=False):
        zone = 'Europe/Berlin' if stem.startswith('Bundesliga') else 'Europe/Paris'
        bound = (pd.Timestamp(day).tz_localize(zone) + pd.DateOffset(days=1)).tz_convert('UTC')
        return dict(season=stem, event_id=event, home_id=home, away_id=away, round=round_,
            kickoff=kickoff, standings_score=score, played_score=played, ruling_day=day,
            result_available_at=bound.isoformat(), standings_result_available_at=bound.isoformat(),
            availability_policy='Conservative start of following local day; not exact publication time.',
            sources=sources, note=note, supplemental=new,
            identity_namespace='local_research_review_2e12' if new else 'existing_provider_event')
    rows = [
        record('Bundesliga_24_25',12499586,2547,2542,14,'2024-12-14T14:30:00Z',[0,2],'2025-01-09',[
            'https://www.dfb.de/news/dfb-sportgericht-wertet-bundesligaspiel-in-berlin-fuer-bochum'],played=[1,1]),
        record('La_Liga_2_20_21',8967110,24322,2815,4,'2020-10-03T14:00:00Z',[0,3],'2020-10-14',[
            'https://rfef.es/sites/default/files/sanciones/resolucion_ad_alcorcon-real_zaragoza.pdf'],played=[0,0]),
        record('Ligue_2_23_24',11391556,1652,5061,36,'2024-05-03T18:00:00Z',[0,1],'2024-05-22',[
            'https://www.lfp.fr/article/commission-de-discipline-les-decisions-du-22-mai-2024',
            'https://www.lfp.fr/assets/23_24_Reglement_Integral_24_01_2024_1b201bf975.pdf',
            'https://www.lequipe.fr/Football/match-direct/ligue-2/2023-2024/troyes-valenciennes-live/595408'],
            played=[1,1],note='Penalty loss: article 518 bis preserves Valenciennes goal and cancels Troyes goal. Some feeds report 0-3; the LFP rule and 0-1 match record govern this review. Final season totals corroborate 42/50 for Troyes and 26/54 for Valenciennes. No included same-season query follows this release.'),
        record('Pro_League_19_20',8276420,2895,2890,9,'2019-09-28T18:30:00Z',[3,3],'2019-12-04',[
            'https://www.krcgenk.be/nl/nieuws/3785/stvv-krc-genk-uitslag-blijft-3-3-geen-puntenaftrek',
            'https://www.voetbalkrant.com/nieuws/2019-12-04/uitslag-blijft-behouden-in-gestaakte-stvv---genk'],played=[3,3]),
        record('Serie_A_20_21',8970316,2701,2702,1,'2020-09-19T18:45:00Z',[3,0],'2020-09-22',[
            'https://www.asroma.com/en/news/59181/roma-to-appeal-against-decision-on-verona-result'],played=[0,0]),
        record('Serie_B_20_21',8993618,2710,24516,6,'2020-10-31T15:00:00Z',[3,0],'2020-11-19',[
            'https://www.ilgiornaledisalerno.it/wp-content/uploads/2020/11/Cu74-Salernitana-Reggiana.pdf'],
            note='Primary Lega B bulletin 74, mirrored by the newspaper; unplayed fixture.'),
        record('Serie_B_24_25',12527664,2717,2737,3,'2024-08-27T18:30:00Z',[0,3],'2024-09-25',[
            'https://www.figc.it/it/federazione/news/serie-b-accolto-il-reclamo-del-pisa-il-cittadella-sanzionato-con-la-sconfitta-per-0-3-wwinvz98',
            'https://www.figc.it/media/250341/sez-i-decisione-n-0009-csa-del-2-ottobre-2024.pdf'],played=[1,1]),
        record('Ligue_2_20_21',SUPPLEMENT_BASE+1,1665,5061,17,'2020-12-22T19:00:00Z',[0,3],'2021-01-06',[
            'https://www.sofoot.com/breves/la-lfp-donne-match-perdu-sur-tapis-vert-pour-niort-contre-valenciennes-france',
            'https://www.lequipe.fr/Football/Actualites/La-lfp-donne-match-perdu-aux-chamois-apres-la-deprogrammation-de-niort-valenciennes/1212247',
            'https://www.eurosport.fr/football/ligue-2/2020-2021/live-niort-valenciennes-fc_mtc1191951/live.shtml'],
            new=True,note='Unplayed COVID-related fixture; LFP public announcement reproduced in contemporary reporting.'),
        record('Ligue_2_21_22',SUPPLEMENT_BASE+2,1675,210099,35,'2022-04-22T19:00:00Z',[0,3],'2022-05-04',[
            'https://www.lfp.fr/article/commission-de-discipline-les-decisions-du-4-mai-2022',
            'https://www.asnl.net/upload/images/download/fdm2021/quevilly.pdf',
            'https://www.lequipe.fr/Football/Actualites/Nancy-perdant-sur-tapis-vert-du-match-arrete-contre-quevilly-rouen/1331334'],played=[0,3],new=True),
        record('Ligue_2_22_23',SUPPLEMENT_BASE+3,1645,6925,38,'2023-06-02T18:45:00Z',[0,3],'2023-06-12',[
            'https://www.lfp.fr/article/commission-de-discipline-les-decisions-du-12-juin-2023',
            'https://www.lequipe.fr/Football/match-direct/ligue-2/2022-2023/bordeaux-rodez-live/539462',
            'https://www.girondins33.com/girondins/saison-2022-2023/classement'],played=[0,1],new=True,
            note='Approved 0-3 match record agrees with final season score totals (Bordeaux 51/30, Rodez 41/44); existing 37-game sums are 51/27 and 38/44. No included same-season query follows this release.'),
        record('Pro_League_21_22',SUPPLEMENT_BASE+4,2918,5044,22,'2022-01-15T15:15:00Z',[5,0],'2022-03-08',[
            'https://www.bas-cbas.be/cms/resources/arbitrale-uitspraak-08.03.2022-web.pdf',
            'https://www.voetbalkrant.com/belgie/oh-leuven/kalender/2021-2022'],new=True,
            note='Final BAS decision reverses rescheduling; unplayed fixture. Do not backdate the final award to January.'),
        record('Pro_League_21_22',SUPPLEMENT_BASE+5,4860,169260,34,'2022-04-10T16:30:00Z',[5,0],'2022-04-16',[
            'https://royal-belgian-football-association.prezly.com/decision-intermediaire-du-conseil-disciplinaire-pour-le-football-professionnel--union-saint-gilloise-beerschot',
            'https://www.nieuwsblad.be/sport/voetbal/het-is-beslist-leider-union-krijgt-er-drie-punten-bij-beerschot-slikt-forfaitnederlaag-na-ongeregeldheden-door-fans/56646120.html',
            'https://www.eurosport.fr/football/pro-league/2021-2022/live-royale-union-saint-gilloise-k.-beerschot-v.a_mtc1269347/live.shtml'],played=[0,0],new=True),
        record('Pro_League_22_23',SUPPLEMENT_BASE+6,2898,5044,17,'2022-11-12T19:45:00Z',[0,5],'2023-04-11',[
            'https://www.bas-cbas.be/cms/resources/sentence-arbitrale-11.04.2023-web.pdf',
            'https://www.rtv.be/kv-mechelen-wint-met-0-5-forfait-van-charleroi',
            'https://www.fussballdaten.de/belgien/2023/17/charleroi-mechelen/aufstellung/'],played=[1,0],new=True,
            note='Final BAS award follows the March replay decision; final score is unavailable to earlier cutoffs.'),
        record('Pro_League_22_23',SUPPLEMENT_BASE+7,2901,2900,14,'2022-10-23T16:30:00Z',[5,0],'2022-12-22',[
            'https://www.rsca.be/fr/sanctions',
            'https://www.voetbalbelgie.be/artikel/zware-straf-voor-anderlecht-na-rellen-in-standard',
            'https://standard.be/fr/news/standard-de-liege-rsc-anderlecht-infos-pratiques'],played=[3,1],new=True),
        record('Pro_League_24_25',SUPPLEMENT_BASE+8,2889,169260,9,'2024-09-29T11:30:00Z',[5,0],'2024-09-30',[
            'https://www.proleague.be/nieuws/antwerpse-derby-eindigt-op-5-0-beerschot-krijgt-50000-euro-boete-en-statistieken-blijven-behouden',
            'https://nos.nl/artikel/2539112-boete-en-5-0-nederlaag-voor-beerschot-van-trainer-kuijt-na-gestaakt-duel',
            'https://beerschot.be/nl/live-verslag.php?id=28'],played=[4,0],new=True),
    ]
    assert len(rows)==15 and len({r['event_id'] for r in rows})==15
    return rows


def repair_history(history, review):
    """Preserve ordinary/source scores; append sparse reviewed standings fields."""
    result = history.copy(deep=True); result.attrs = {}
    for c in ('standings_goals_for','standings_goals_against'):
        if c not in result: result[c] = np.nan
    for c in ('result_available_at','standings_result_available_at'):
        if c not in result: result[c] = pd.Series(pd.NaT, index=result.index, dtype='datetime64[ns, UTC]')
    for c in ('result_review_json','play_status'):
        if c not in result: result[c] = pd.Series(None, index=result.index, dtype=object)
    event = review['event_id']; present = result.event_id.eq(event)
    if review['supplemental']:
        if present.any(): raise ValueError('Research supplemental ID collision.')
        home, away = review['home_id'], review['away_id']
        existing = result[(result.team_id.eq(home)&result.opponent_id.eq(away)&result.side.eq('home'))]
        if len(existing): raise ValueError('Missing regular fixture is already present.')
        rows=[]
        for i, (team,opponent,side) in enumerate(((home,away,'home'),(away,home,'away'))):
            row={c:None for c in result}
            for c in ('competition_id','season_id','season_year','tournament_id','source_league','source_season'):
                values=result[c].drop_duplicates()
                if len(values)!=1: raise ValueError(f'Ambiguous regular-season {c}')
                row[c]=values.iloc[0]
            row.update(event_id=event,team_id=team,opponent_id=opponent,side=side,
                round=review['round'],stage_json=json.dumps({'round':review['round']}),
                kickoff_at=pd.Timestamp(review['kickoff']),status='finished',status_code=100,is_awarded=True)
            for role, tid in [('team',team),('opponent',opponent)]:
                donors=result.loc[result.team_id.eq(tid)]
                if not len(donors): raise ValueError('Supplemental team absent from native roster.')
                for suffix in ('name','got_promoted','got_demoted','season_entry'):
                    values=donors['team_'+suffix].drop_duplicates()
                    if len(values)!=1: raise ValueError('Conflicting native team metadata.')
                    row[role+'_'+suffix]=values.iloc[0]
            score=review['played_score']
            if score is not None:
                row.update(goals_for=score[i],goals_against=score[1-i],
                    result='D' if score[i]==score[1-i] else 'W' if score[i]>score[1-i] else 'L')
            rows.append(row)
        result=pd.concat([result,pd.DataFrame(rows)],ignore_index=True)
        present=result.event_id.eq(event)
    pair=result.loc[present]
    if len(pair)!=2 or set(pair.side)!={'home','away'}: raise ValueError('Review needs exactly one paired fixture.')
    h=pair.loc[pair.side.eq('home')].iloc[0]
    if (h.team_id,h.opponent_id,h['round'],h.kickoff_at)!=(review['home_id'],review['away_id'],review['round'],pd.Timestamp(review['kickoff'])):
        raise ValueError('Review identity/orientation/time mismatch.')
    for i,side in enumerate(('home','away')):
        selected=present&result.side.eq(side)
        result.loc[selected,'standings_goals_for']=review['standings_score'][i]
        result.loc[selected,'standings_goals_against']=review['standings_score'][1-i]
    for c in ('result_available_at','standings_result_available_at'):
        result[c]=pd.to_datetime(result[c],utc=True)
        result.loc[present,c]=pd.Timestamp(review[c])
    result.loc[present,'result_review_json']=json.dumps(review,sort_keys=True)
    result.loc[present,'play_status']='reviewed_awarded_result'
    assert_regular(result)
    return result


def prepare_sources(run):
    run=Path(run); original=run/'shared/native_sources'; target=run/'shared/regular_native_sources'
    target.mkdir(parents=True,exist_ok=True)
    reviews=declared_reviews(); receipt=[]; histories=[]; memberships=[]
    for path in sorted(original.glob('*_history.parquet')):
        if path.name=='complete_history.parquet': continue
        stem=path.name.removesuffix('_history.parquet')
        before=pd.read_parquet(path); data=before.loc[regular_mask(before)].reset_index(drop=True)
        old=data.copy(deep=True)
        for review in reviews:
            if review['season']==stem: data=repair_history(data,review)
        # Original observed fields cannot change under a standings repair.
        pd.testing.assert_frame_equal(data.iloc[:len(old)][old.columns],old,check_dtype=False)
        assert_regular(data)
        data.to_parquet(target/path.name,index=False)
        roster=pd.read_parquet(original/f'{stem}_memberships.parquet')
        roster.to_parquet(target/f'{stem}_memberships.parquet',index=False)
        histories.append(data); memberships.append(roster)
        receipt.append(dict(season=stem,source_sha256=digest(path),regular_source_sha256=digest(target/path.name),
            before_rows=len(before),regular_rows=len(old),repaired_rows=len(data)))
    pd.concat(histories,ignore_index=True).to_parquet(target/'complete_history.parquet',index=False)
    pd.concat(memberships,ignore_index=True).to_parquet(target/'complete_memberships.parquet',index=False)
    write_json(run/'shared/checks/targeted_source_reviews.json',reviews)
    write_json(run/'shared/checks/regular_source_repairs.json',receipt)
    return receipt
