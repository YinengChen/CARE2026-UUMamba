import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedCELoss(nn.Module):
    def __init__(self, base_probs, tau=0.25, sign="minus"):
        super().__init__()
        self.tau = tau
        self.sign = sign
        self.register_buffer(
            "base_probs",
            torch.as_tensor(base_probs, dtype=torch.float32)
        )

    def forward(self, logits, target):
        if isinstance(logits, (list, tuple)):
            logits = logits[0]

        if target.ndim == logits.ndim:
            target = target[:, 0]

        target = target.long()

        bp = torch.clamp(self.base_probs, min=1e-12)
        adjust = self.tau * bp.log()
        adjust = adjust.to(device=logits.device, dtype=logits.dtype)

        shape = [1, -1] + [1] * (logits.ndim - 2)
        adjust = adjust.view(*shape)

        if self.sign == "plus":
            logits = logits + adjust
        elif self.sign == "minus":
            logits = logits - adjust
        else:
            raise ValueError("sign must be 'plus' or 'minus'")

        return F.cross_entropy(logits, target)


class OriginalPlusLACELoss(nn.Module):
    def __init__(self, original_loss, base_probs, tau=0.25, sign="minus", la_weight=0.3):
        super().__init__()
        self.original_loss = original_loss
        self.la_ce = LogitAdjustedCELoss(
            base_probs=base_probs,
            tau=tau,
            sign=sign
        )
        self.la_weight = la_weight
        print("tau: {}, sign: {}, la_weight: {}".format(tau, sign, la_weight))

        # important: expose awl so your configure_optimizers still works
        if hasattr(original_loss, "awl"):
            self.awl = original_loss.awl

    def forward(self, net_output, target):
        return self.original_loss(net_output, target) + self.la_weight * self.la_ce(net_output, target)