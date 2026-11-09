"""Semantic input-column mapping from untrained same-width controls."""
import torch
from .features import SHOTS,FIXTURE_COLUMNS

def mapped_initial(canonical,source,target,*,allow_phase=False):
    if source.config.embedding_dim!=target.config.embedding_dim:
        raise ValueError('Never project or truncate across widths.')
    result={name:value.clone() for name,value in canonical.items()}
    def mapping(old,new,allowed):
        if len(set(old))!=len(old) or len(set(new))!=len(new):raise ValueError('Duplicate semantic coordinate.')
        if not set(old)<=set(new):raise ValueError('A common coordinate was removed.')
        for column in set(new)-set(old):
            if column not in allowed and not (allow_phase and column.startswith('phase::')):
                raise ValueError(f'Undeclared new coordinate: {column}')
        return [(new.index(column),i) for i,column in enumerate(old)]
    edge_allowed={f'{name}__{suffix}' for name in SHOTS for suffix in ('standardized','missing')}
    emap=mapping(source.edge_encoded_columns,target.edge_encoded_columns,edge_allowed)
    for name,value in canonical.items():
        if name.startswith('layers.') and name.endswith(('.e.weight','.u.weight')):
            after=value.new_zeros((value.shape[0],target.edge_dim))
            for dest,src in emap:after[:,dest]=value[:,src]
            result[name]=after
    fixture_allowed={f'{name}__{suffix}' for name in FIXTURE_COLUMNS for suffix in ('standardized','missing')}
    fmap=mapping(source.fixture_encoded_columns,target.fixture_encoded_columns,fixture_allowed)
    offset=4*source.config.embedding_dim
    for name in ('head.0.weight','goal_head.weight'):
        value=canonical[name];after=value.new_zeros((value.shape[0],offset+target.fixture_dim));after[:,:offset]=value[:,:offset]
        for dest,src in fmap:after[:,offset+dest]=value[:,offset+src]
        result[name]=after
    return result
