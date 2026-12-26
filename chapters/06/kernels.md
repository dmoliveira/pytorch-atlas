# Where does a bright region begin?

A camera watches sheets of material moving across a belt. The light intensity varies as the room brightens during the day. The edge of a sheet still produces a local contrast. A detector built from differences can respond to that contrast while ignoring a constant added to every pixel.

Place a small grid of coefficients, the kernel, over a patch of pixels. Multiply corresponding entries and sum the products. Move the same grid one position to the right and repeat. Reusing the coefficients at every position is weight sharing. One learned pattern can therefore detect a similar feature in many locations without a new set of parameters for every pixel.

PyTorch’s `conv2d` uses the cross-correlation convention, so you can read the kernel in the order it appears on the screen. A mathematical convolution would flip it along both spatial axes first. With an asymmetric edge detector that choice can reverse the sign of the response. Always test on a known transition before naming the positive and negative directions.

## Slide a difference operator across a row

Consider a row of six intensity values `[2, 2, 2, 7, 7, 7]`. Slide `[−1, 0, 1]` with stride one, keeping only positions where the kernel fits. The central pixel receives weight zero. The response is the right neighbor minus the left neighbor.

| Start column | Three pixels | Arithmetic | Response |
| --- | --- | --- | --- |
| 0 | 2, 2, 2 | −2 + 2 | 0 |
| 1 | 2, 2, 7 | −2 + 7 | 5 |
| 2 | 2, 7, 7 | −2 + 7 | 5 |
| 3 | 7, 7, 7 | −7 + 7 | 0 |

Two neighboring positions respond because two windows straddle the same transition. A wide response can therefore come from one sharp edge. Reversing the sequence would produce two negative responses. Taking the absolute value preserves edge strength and loses the direction of the brightness change.

Adding a constant `c` contributes `c × (−1 + 0 + 1) = 0` to each complete window. In contrast, multiplying the intensities by two doubles every response. Robustness to a shift in brightness does not guarantee robustness to a change in gain.

### Quick check

Repeat the row on three consecutive image rows and also repeat the filter vertically three times. What response do you get for the window starting at column 1?

> The three horizontal differences contribute to the same output pixel.

**15**. Each row contributes five. Dividing the entire filter by three would average those differences instead of summing them.

## Decode the four dimensions of the lab

The image shape is `[batch, channel, height, width]`. Setting columns 2 onward to one creates a vertical boundary. The repeated kernel starts as a three-by-three matrix. The two leading singleton axes specify one output filter and one input channel. With stride one and no padding a five-by-five input admits three vertical starts and three horizontal starts.

In the first horizontal window each row sees `[0, 0, 1]`. The next sees `[0, 1, 1]`. Both produce one per row, then three after summation. The final window lies entirely inside the bright region and returns zero. This kernel measures change along the horizontal coordinate and therefore lights up a vertical edge.

## Make a border appear out of nowhere

Apply the same kernel to a perfectly uniform square. Compare two ways of supplying pixels outside the observed region. Predict whether a constant image can trigger a response.

```python
import torch
from torch.nn.functional import conv2d, pad

image = torch.ones(1, 1, 4, 4)
kernel = torch.tensor([-1., 0., 1.]).repeat(3, 1)[None, None]
zero = conv2d(image, kernel, padding=1)
extended = conv2d(pad(image, (1, 1, 1, 1), mode="replicate"), kernel)
print(zero[0, 0, 1].tolist(), extended.abs().max().item())
assert zero[0, 0, 1].tolist() == [3., 0., 0., -3.]
assert extended.count_nonzero().item() == 0
```

Zero padding invents a dark exterior. Replication continues the nearest pixel across the border. Only the first convention creates a transition here. In real scenes neither assumption is guaranteed to describe the unseen region. Check border responses separately if a decision depends on the edges of the frame.

## Track the sampling grid through two layers

Two valid three-by-three filters operate in sequence on an eleven-by-eleven image. The first uses stride two and the second uses stride one. Find the final spatial size and the width of the original input region influencing one final pixel. Assume unit dilation.

> Count legal starting positions at each stage. Then map three adjacent first-layer locations back to their original start columns.

### Worked solution

The first layer can start at 0, 2, 4, 6 or 8, giving five positions on each axis. The second leaves three positions on each axis. Its first output uses first-layer columns 0, 1 and 2, whose original windows cover columns 0 through 2, 2 through 4 and 4 through 6. The union is seven columns wide. Repeating vertically yields a seven-by-seven receptive field and a three-by-three output.
