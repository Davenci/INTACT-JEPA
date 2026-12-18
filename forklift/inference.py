"""Use native Direct rollout and express its relative poses in the initial frame."""

import torch


@torch.inference_mode()
def predict_trajectory(model, inputs: dict, statistics: dict):
    plan = model.get_action(inputs, horizon=8)
    mean = plan.new_tensor(statistics["mean"])
    std = plan.new_tensor(statistics["std"])
    actions = plan * std + mean
    if actions.shape[1:] != (8, 7):
        raise ValueError(f"Expected [batch,8,7], received {tuple(actions.shape)}")
    xy = actions.new_zeros((actions.size(0), 2))
    yaw = actions.new_zeros(actions.size(0))
    points = []
    for action in actions.unbind(dim=1):
        dx, dy = action[:, 0], action[:, 1]
        xy = xy + torch.stack((yaw.cos() * dx - yaw.sin() * dy,
                               yaw.sin() * dx + yaw.cos() * dy), dim=-1)
        yaw = yaw + torch.atan2(action[:, 2], action[:, 3])
        points.append(torch.cat((xy.clone(), yaw.sin()[:, None],
                                 yaw.cos()[:, None], action[:, 4:]), dim=-1))
    return torch.stack(points, dim=1)
