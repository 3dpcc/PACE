import random

import torch
import torch.nn as nn

from model.nn import NodeEmbedding, SelfAttentionBlock, Predictor


class Network(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg

        self.node_emb = NodeEmbedding(self.cfg)
        self.occu_emb = nn.Embedding(self.cfg["ntoken"], self.cfg["ninp"], padding_idx=self.cfg["ntoken"] - 1)

        self.attn_block = SelfAttentionBlock(self.cfg["ninp"], self.cfg["nhead"], self.cfg["nlayer"])

        self.pred = Predictor(self.cfg)

    def load_pretrained(self, path):
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = state_dict.get("state_dict", state_dict)

        cleaned_dict = {}
        for key, value in state_dict.items():
            clean_key = key.replace("_orig_mod.", "")
            clean_key = clean_key.replace("network.", "")
            cleaned_dict[clean_key] = value

        return self.load_state_dict(cleaned_dict, strict=True)

    def forward(self, src, tgt):
        feats = self.get_attn_cache(src)

        # Randomly select training strategy
        choices = ["fp", "ar", "2s", "4s"]
        choice = random.choice(choices)

        if choice == "fp":
            output = self.pred(feats)
        elif choice == "ar":
            occu_emb = self.occu_emb(tgt.long())
            output = self._pred_shift(feats, occu_emb)
        elif choice.endswith("s") and choice[:-1].isdigit():
            k = int(choice[:-1])
            occu_emb = self.occu_emb(tgt.long())
            output = self.pred_ms_enc(feats, occu_emb, k)
        else:
            raise ValueError(f"Unknown choice: {choice}")

        return output

    def get_attn_cache(self, ctx):
        return self.attn_block(self.node_emb(ctx), mask=None)

    def _pred_shift(self, feats, occu_emb):
        occu_emb = torch.roll(occu_emb, shifts=1, dims=1)
        occu_emb[:, 0].zero_()
        return self.pred(feats + occu_emb)

    def pred_ar(self, feats, tgts, infer_params):
        if tgts is not None:
            feats = feats + self.occu_emb(tgts.long())
        return self.pred.step(feats, infer_params)

    @torch._dynamo.disable
    def pred_ms_enc(self, feats, occu_emb, k):
        b, l, _ = feats.size()
        phase = torch.arange(l, device=feats.device).remainder(k)

        outs = [
            self._pred_shift(feats, occu_emb * (phase < r).reshape(1, l, 1))
            for r in range(min(k, l))
        ]

        output = torch.zeros([b, l, self.cfg["nout"]], dtype=outs[0].dtype, device=outs[0].device)
        for r, out_r in enumerate(outs):
            if self.training:
                output[:, r::k] = out_r[:, r::k]
            else:
                output[:, r::k] = torch.nn.functional.softmax(out_r[:, r::k], dim=-1)

        return output

    def pred_ms_dec(self, feats, tgts):
        return self._pred_shift(feats, self.occu_emb(tgts.long()))
