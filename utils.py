from torchvision.utils import make_grid
import matplotlib.pyplot as plt
from PIL import Image
import io
import torch

def save_img(y_true, y_pred, state=None):

    n = 2 + isinstance(state, torch.Tensor)
    l = [y_true, y_pred, state]
    title = ["True velocity map", "Predict velocity map", "State velocity map"]

    f, ax = plt.subplots(n, figsize=(16, 8))

    for i in range(n):
        mins = l[i].amin(dim=(2, 3), keepdim=True)
        maxs = l[i].amax(dim=(2, 3), keepdim=True)
        norm = (l[i] - mins) / (maxs - mins + 1e-8)
        img = make_grid(norm, padding=1)
        img = img[0].cpu().numpy()

        ax[i].imshow(img, cmap="viridis")
        ax[i].set_title(title[i])
        ax[i].axis("off")

        
    buf = io.BytesIO()
    f.savefig(buf, format='png')
    plt.close()

    buf.seek(0)
    img = Image.open(buf)
    return img

