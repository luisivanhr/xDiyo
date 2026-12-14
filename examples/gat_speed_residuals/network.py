"""Specialized accepted architecture, plus strictly additive residual routes."""
import torch
from torch import nn
from xdiyo_analytics.graphs.network import TemporalNetwork,grouped_softmax

class LeanNetwork(TemporalNetwork):
    """Same consumed computations; omit unused zero and unrequested rate logs."""
    def encode(self,data,*,return_attention=False,return_auxiliary=False,_validated_targets=False):
        h=self.prior(data['league'],data['entry'])
        attention=[]
        for layer in self.layers:
            value=layer(h,data['x'],data['receiver'],data['sender'],data['log_weight'],data['gate'],return_attention=return_attention)
            if return_attention:h,alpha=value;attention.append(alpha)
            else:h=value
        if return_attention:return h,attention
        return (h,h.sum()*0) if return_auxiliary else h

    def forward(self,data,home,away,fixture,*,return_auxiliary=False,return_statistics=False,return_goals=False,return_goal_details=False,_validated_targets=False):
        result=self.encode(data,return_auxiliary=return_auxiliary,_validated_targets=_validated_targets)
        h,auxiliary=result if return_auxiliary else (result,None)
        a,b=h[home],h[away];inputs=torch.cat((a,b,a-b,a*b,fixture),dim=1)
        rates=None;details=None
        if return_goals or return_goal_details:
            goal_inputs=inputs.detach() if self.goal_config.detach_encoder else inputs
            rates=torch.nn.functional.softplus(self.goal_head(goal_inputs))+self.goal_config.rate_floor
            if return_goal_details:details=dict(rates=rates,log_rates=rates.log())
        if getattr(self,'residual_condition','R_NONE') in ('R_LAST','R_EWMA5'):
            logits=self.head[2](self.head[1](self.head[0](inputs)+self.residual_decoder(data['decoder_residual'])))
        else:logits=self.head(inputs)
        if return_goal_details:return logits,details
        if return_goals:return logits,rates
        if return_statistics:return logits,auxiliary,None
        return (logits,auxiliary) if return_auxiliary else logits

class ResidualNetwork(LeanNetwork):
    def encode(self,data,*,return_attention=False,return_auxiliary=False,_validated_targets=False):
        if self.residual_condition!='R_EDGE':return super().encode(data,return_attention=return_attention,return_auxiliary=return_auxiliary)
        h=self.prior(data['league'],data['entry']);x=data['x'];q=data['edge_residual'];receiver=data['receiver'];sender=data['sender'];attention=[]
        for layer,extra in zip(self.layers,self.residual_edges):
            if not len(receiver):
                if return_attention:attention.append(h.new_empty((0,layer.heads)))
                continue
            shape=(-1,layer.heads,layer.d)
            scores=(torch.nn.functional.leaky_relu((layer.q(h[receiver])+layer.k(h[sender])+(layer.e(x)+extra['e'](q))).reshape(shape),negative_slope=.2)*layer.attention).sum(-1)
            alpha=grouped_softmax(scores,receiver,data['log_weight'],len(h))
            values=torch.tanh((layer.v(h[sender])+(layer.u(x)+extra['u'](q))).reshape(shape))
            messages=h.new_zeros((len(h),layer.heads,layer.d));messages.index_add_(0,receiver,alpha[:,:,None]*values)
            h=h+data['gate'][:,None]*layer.output(messages.flatten(1))
            if return_attention:attention.append(alpha)
        if return_attention:return h,attention
        return (h,h.sum()*0) if return_auxiliary else h

def install_residual(model,condition):
    if condition not in ('R_NONE','R_EDGE','R_LAST','R_EWMA5'):raise ValueError('Unknown residual condition')
    if condition=='R_NONE':return model
    model.__class__=ResidualNetwork;model.residual_condition=condition
    device=next(model.parameters()).device
    # Constructor RNG consumption is isolated; original parameter registration/order is unchanged.
    with torch.random.fork_rng(devices=[]):
        if condition=='R_EDGE':
            model.residual_edges=nn.ModuleList([nn.ModuleDict({name:nn.Linear(3,layer.d*layer.heads,bias=False) for name in ('e','u')}) for layer in model.layers]).to(device)
            modules=model.residual_edges
        else:model.residual_decoder=nn.Linear(6,model.head[0].out_features,bias=False).to(device);modules=model.residual_decoder
        for p in modules.parameters():nn.init.zeros_(p)
    return model
