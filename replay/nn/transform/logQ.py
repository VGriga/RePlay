import torch


class LogQTransform(torch.nn.Module):

    def __init__(
        self,
        item_counts: int,
        inbatch_fraction: float,
        batch_size: int,
        negative_labels_feature_name: str | None = 'negative_labels',
        out_feature_name: str | None = "logQ_logits",
        generator: torch.Generator | None = None,
    ) -> None:


        super().__init__()

        self.item_counts = torch.tensor(item_counts)
        self.inbatch_fraction = inbatch_fraction
        self.batch_size = batch_size
        self.out_feature_name = out_feature_name
        self.negative_labels_feature_name = negative_labels_feature_name
        self.generator = generator
        logq_logits = self.get_logq_logits()
        self.register_buffer("logq_logits", logq_logits)

    def get_logq_logits(self):
        inbatch_probability = self.item_counts / torch.sum(self.item_counts)
        uniform_probability = 1 / torch.sum(self.item_counts > 0) # только те айтемы которые могут быть в трейне

        prob_not_appear_inbatch_as_neg = (1 - inbatch_probability) ** (
            self.batch_size * self.inbatch_fraction
        )

        prob_not_appear_uniform_as_neg = (1 - uniform_probability) ** (
            self.batch_size * (1 - self.inbatch_fraction)
        )

        prob_appear_in_batch = (
            1 - prob_not_appear_inbatch_as_neg * prob_not_appear_uniform_as_neg
        )
        return torch.log(torch.clamp(prob_appear_in_batch, min=1e-8))
    

    
    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        #assert False

        output_batch = batch
        output_batch[self.out_feature_name] = self.logq_logits[
            batch[self.negative_labels_feature_name]
        ]
        return output_batch
