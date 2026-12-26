"""A small convolutional network trained from scratch on 64 x 64 patches."""
import numpy as np
import torch
from torch import nn

# The regression head predicts a centred and scaled log10 flux.
FLUX_CENTRE, FLUX_SCALE = -6.5, 2.0


class SmallCNN(nn.Module):
    """Four convolution blocks, global average pooling, two outputs.

    The first convolution uses a stride of two, which halves the image at
    once and keeps training affordable on one CPU core. Output 0 is the logit
    of an M class or larger flare, output 1 the scaled log10 peak flux. About
    61,000 parameters with four input channels.
    """

    def __init__(self, in_channels=4, widths=(16, 32, 64, 64), dropout=0.3):
        super().__init__()
        layers = [nn.Conv2d(in_channels, widths[0], 3, stride=2, padding=1), nn.BatchNorm2d(widths[0]), nn.ReLU()]
        for previous, w in zip(widths[:-1], widths[1:]):
            layers += [nn.MaxPool2d(2), nn.Conv2d(previous, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU()]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(widths[-1], 2))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))


def to_tensor(x_uint8, magnetogram_channel=0):
    """Scale 0..255 images to about -1..1 (magnetogram) and 0..1 (others)."""
    x = torch.as_tensor(np.asarray(x_uint8), dtype=torch.float32) / 255.0
    x[:, magnetogram_channel] = (x[:, magnetogram_channel] - 0.5) * 2.0
    return x


def augment(x, generator, magnetogram_channel=0):
    """Random mirror in each direction and a random swap of magnetic polarity.

    None of the three changes whether a region is likely to flare.
    """
    n = x.shape[0]
    flip_h = torch.rand(n, generator=generator) < 0.5
    flip_v = torch.rand(n, generator=generator) < 0.5
    swap = torch.rand(n, generator=generator) < 0.5
    x = torch.where(flip_h[:, None, None, None], x.flip(3), x)
    x = torch.where(flip_v[:, None, None, None], x.flip(2), x)
    sign = torch.ones(n, x.shape[1], 1, 1)
    sign[swap, magnetogram_channel] = -1.0
    return x * sign


def loss_function(out, y, log_flux, pos_weight):
    classify = nn.functional.binary_cross_entropy_with_logits(out[:, 0], y, pos_weight=pos_weight)
    regress = nn.functional.l1_loss(out[:, 1], (log_flux - FLUX_CENTRE) / FLUX_SCALE)
    return classify + 0.5 * regress


def fit(x_fit, y_fit, f_fit, x_val, y_val, f_val, seed, max_epochs=20, patience=4, batch=64, lr=3e-3):
    """Train with class weighting and stop when the validation loss stalls.

    Returns the model with the weights of its best validation epoch and the
    list of validation losses.
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = SmallCNN(in_channels=x_fit.shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    pos_weight = ((1 - y_fit.mean()) / y_fit.mean()).clone()
    best, best_state, history, stale = float("inf"), None, [], 0
    for _ in range(max_epochs):
        model.train()
        order = torch.randperm(len(x_fit), generator=generator)
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            optimiser.zero_grad()
            out = model(augment(x_fit[idx], generator))
            loss_function(out, y_fit[idx], f_fit[idx], pos_weight).backward()
            optimiser.step()
        val = float(loss_function(predict(model, x_val), y_val, f_val, pos_weight))
        history.append(val)
        if val < best - 1e-4:
            best, stale = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(model, x, batch=512):
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


def split_outputs(out):
    """Return (logit, log10 flux) as numpy arrays."""
    out = out.numpy()
    return out[:, 0], out[:, 1] * FLUX_SCALE + FLUX_CENTRE
