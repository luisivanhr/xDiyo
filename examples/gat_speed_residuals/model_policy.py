"""Apply only the unused-computation speed policy accepted by the timing gate."""
from .network import ResidualNetwork

class ScientificNetwork(ResidualNetwork):
    def encode(self,data,*,return_attention=False,return_auxiliary=False,_validated_targets=False):
        if self.omit_unused or return_attention or return_auxiliary:
            return super().encode(data,return_attention=return_attention,return_auxiliary=return_auxiliary,_validated_targets=_validated_targets)
        encoded,unused=super().encode(data,return_auxiliary=True,_validated_targets=_validated_targets)
        return encoded

    def forward(self,data,home,away,fixture,*,return_auxiliary=False,return_statistics=False,return_goals=False,return_goal_details=False,_validated_targets=False):
        if self.omit_unused or return_goal_details:
            return super().forward(data,home,away,fixture,return_auxiliary=return_auxiliary,return_statistics=return_statistics,
                return_goals=return_goals,return_goal_details=return_goal_details,_validated_targets=_validated_targets)
        # Preserve the old unused rate/log calculations when that candidate was rejected.
        logits,details=super().forward(data,home,away,fixture,return_goal_details=True)
        if return_goals:return logits,details['rates']
        if return_auxiliary or return_statistics:raise ValueError('Unrelated auxiliary branches are inactive in this study')
        return logits
