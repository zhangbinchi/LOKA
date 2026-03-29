import copy

import torch
from torch import Tensor
from torch.nn import functional as F

INRELEVANT_LABEL = 0
UNLEARN_LABEL = 1
EDIT_LABEL = 2


class LOKABiBookAdapter(torch.nn.Module):
    """KMeans cluster-based codebook adapter.

    Routes forward passes to cluster-specific weight matrices.
    During training (label=1), captures the question embedding and uses
    a working weight matrix. At inference, looks up the codebook entry
    matching the predicted cluster.
    """

    def __init__(self, config, layer, size):
        super().__init__()
        self.layer = layer
        self.weight = layer.weight
        self.device = layer.weight.device
        self.config = config
        self.codebook = {"key": [], "value": []}
        self.original_layer = copy.deepcopy(layer)
        self.label = 0
        self.seed = config.seed
        self.size = size
        self.cluster_model = None
        assert not self.weight.requires_grad

        self.training = False
        self.is_generation = False
        self.generation_emb = None
        self.working_emb = None
        self.working_weight = None
        self.question_token_length = 0

    def _codebook_forward(self, embedding, input: Tensor) -> Tensor:
        cluster_id = self.cluster_model.predict(embedding.numpy().reshape(1, -1))[0]
        for i, key in enumerate(self.codebook["key"]):
            if cluster_id == key:
                value = self.codebook["value"][i]
                if not isinstance(value, dict):
                    return F.linear(input, value.to(self.device))
                else:
                    dist1 = torch.dist(embedding, value["embedding"][0].cpu(), p=2)
                    dist2 = torch.dist(embedding, value["embedding"][1].cpu(), p=2)
                    weight = value["weight"][0] if dist1 < dist2 else value["weight"][1]
                    return F.linear(input, weight.to(self.device))
        return F.linear(input, self.weight.to(self.device))

    def _working_forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.working_weight.to(self.device))

    def forward(self, *args):
        if self.label == 1:
            if self.training:
                embed = args[0][:, self.question_token_length - 1, :].clone().detach().cpu()
                if self.working_weight is None:
                    raise RuntimeError("Working weight matrix is not initialized.")
                self.working_emb = embed
                return self._working_forward(*args)
            embed = self.generation_emb if self.is_generation else \
                args[0][:, self.question_token_length - 1, :].clone().detach().cpu()
            return self._codebook_forward(embed, *args)
        else:
            return self.original_layer(*args)
