"""Independent raw corners-for/against values and availability masks."""
import numpy as np
import pandas as pd
from gat_capacity_shots_for.features import SHOTS,KEYS,make_context

CORNERS=('team::ALL::Match overview::cornerKicks::value','opponent::ALL::Match overview::cornerKicks::value')
KINDS=('corners_for','corners_against')

def available_values(history,cutoff):
    values=history[list(CORNERS)].to_numpy(dtype=float,na_value=np.nan).copy()
    # Reject invalid raw records even when a later release would mask them.
    if np.isinf(values).any() or (values<0).any() or (np.isfinite(values)&(values%1!=0)).any():
        raise ValueError('Corners must be nonnegative integer counts or missing')
    for j,column in enumerate(CORNERS):
        bound='available_at::'+column
        if bound in history:
            release=pd.to_datetime(history[bound],utc=True)
            values[~(release.notna()&release.le(cutoff)).to_numpy(),j]=np.nan
    return values

def reciprocal_check(history):
    """A physical team's count/release must agree from either perspective."""
    identity=[*KEYS,'team_id'];reverse=[*KEYS,'opponent_id']
    if history.duplicated(identity).any():raise ValueError('Duplicate directed fixture')
    other=history.set_index(identity).reindex(pd.MultiIndex.from_frame(history[reverse]))
    if other['side'].isna().any():raise ValueError('Missing reciprocal historical row')
    for own,opponent in [(CORNERS[0],CORNERS[1]),('available_at::'+CORNERS[0],'available_at::'+CORNERS[1])]:
        if own not in history and opponent not in history:continue
        if own not in history or opponent not in history:raise ValueError('Asymmetric release schema')
        a=history[own].reset_index(drop=True);b=other[opponent].reset_index(drop=True)
        if not (a.eq(b)|(a.isna()&b.isna())).all():raise ValueError('Reciprocal corner value/missingness/release mismatch')
