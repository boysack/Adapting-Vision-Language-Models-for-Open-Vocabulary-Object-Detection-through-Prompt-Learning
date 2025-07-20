import torch


def build_outputs_from_targets(targets, postprocessor, device, image_device):
    outputs = {}
    bs = len(targets)
    
    # Set number of queries to the maximum number of labels in the batch
    max_num_labels = max(len(t["labels"]) for t in targets)
    outputs['pred_logits'] = torch.full((bs, max_num_labels, 256), -float('inf')).to(device)
    outputs['pred_boxes'] = torch.zeros(bs, max_num_labels, 4).to(device)

    orig_target_sizes = torch.stack(
        [t["orig_size"] for t in targets], dim=0).to(image_device)

    # Fill outputs results with the content in targets

    # outputs: dict with keys ['pred_logits', 'pred_boxes']
    # outputs['pred_logits']: [bs, 900, 256]
    # outputs['pred_boxes']: [bs, 900, 4]
    # targets: list of dicts, each with keys ['image_id', 'boxes', 'orig_size', 'labels', 'size']

    # For each item in the batch, set pred_logits so that for each target label,
    # the corresponding logit is 1.0, all others 0.0, and if label >= 16, set to -inf

    device = outputs['pred_logits'].device
    num_queries = outputs['pred_logits'].shape[1]
    num_classes = outputs['pred_logits'].shape[2]

    # Zero out logits
    outputs['pred_logits'].fill_(0.0)

    for i, target in enumerate(targets):
        labels = target['labels']
        boxes = target['boxes']
        n = len(labels)
        # For each label, set the corresponding logit
        for j, label in enumerate(labels):
            if j >= num_queries:
                break  # avoid overflow
            if label >= 16:
                outputs['pred_logits'][i, j, :] = float('-inf')
            else:
                outputs['pred_logits'][i, j, postprocessor.positive_map[label]!=0] = float('inf')
                outputs['pred_logits'][i, j, postprocessor.positive_map[label]==0] = float('-inf')

        outputs['pred_boxes'][i, :n, :] = boxes

    # Optionally, you may want to mask out the rest of the queries (beyond len(labels)) to -inf
    # for i, target in enumerate(targets):
    #     n = len(target['labels'])
    #     if n < num_queries:
    #         outputs['pred_logits'][i, n:, :] = float('-inf')

    return outputs, orig_target_sizes