"""Zero only new corners inputs; copy common columns by semantic identity."""
from .features import CORNERS

def mapped_initial(canonical,source,target):
    if source.config.embedding_dim!=target.config.embedding_dim:raise ValueError('Width changed')
    old=list(source.edge_encoded_columns);new=list(target.edge_encoded_columns)
    if len(old)!=len(set(old)) or len(new)!=len(set(new)):raise ValueError('Duplicate coordinate')
    allowed={f'{field}__{suffix}' for field in CORNERS for suffix in ('standardized','missing')}
    if not set(old)<=set(new) or not (set(new)-set(old))<=allowed:raise ValueError('Undeclared coordinate change')
    if source.fixture_encoded_columns!=target.fixture_encoded_columns:raise ValueError('Fixture decoder changed')
    result={k:v.clone() for k,v in canonical.items()}
    for name,value in canonical.items():
        if name.startswith('layers.') and name.endswith(('.e.weight','.u.weight')):
            after=value.new_zeros((value.shape[0],target.edge_dim))
            for i,column in enumerate(old):after[:,new.index(column)]=value[:,i]
            result[name]=after
    return result
